"""Unit tests for split-batch evaluation rounds: parity, atomicity, recovery."""

from pathlib import Path
import tempfile
import threading
import unittest

from suburban_regen_replay.coordinator import CorridorReplayCoordinator
from suburban_regen_replay.http_api import dispatch_request
from suburban_regen_replay.rail_ckpt_wal.contracts import (
    IdempotencyConflictError,
    VersionFenceError,
)
from suburban_regen_replay.regen_replay_bench.service import generate_synthetic_corridor_pulses

_CUTOFF = 1700001000


def _pulses(n: int, seed: int = 31) -> list:
    return generate_synthetic_corridor_pulses(n, 4, seed=seed, base_offset=250000.0, cutoff_ts=_CUTOFF)


def _chunks(items: list, size: int) -> list:
    return [items[i : i + size] for i in range(0, len(items), size)]


class TestEvalRoundSettle(unittest.TestCase):
    """Verify split-batch rounds post exactly like the whole batch, atomically."""

    def test_split_round_matches_whole_batch_exactly(self) -> None:
        pulses = _pulses(48)
        ref = CorridorReplayCoordinator(":memory:")
        try:
            ref.ensure_corridor("corr", feature_dim=4)
            whole = ref.process_corridor_batch("corr", pulses, "shard_all", "k-all", 1, 1, _CUTOFF, micro_batch_size=6)
        finally:
            ref.close()

        coord = CorridorReplayCoordinator(":memory:")
        try:
            coord.ensure_corridor("corr", feature_dim=4)
            batches = _chunks(pulses, 10)
            result = None
            for idx in (2, 0, 4, 1, 3):  # out-of-order substation arrival
                result = coord.submit_eval_batch(
                    "corr", "round_1", f"batch_{idx}", batches[idx], f"idem-{idx}",
                    rule_epoch=1, cutoff_ts=_CUTOFF, expected_batches=5, micro_batch_size=6,
                )
            assert result is not None
            self.assertTrue(result["finalized"])
            self.assertEqual(result["round_status"], "FINALIZED")
            self.assertEqual(result["weights"], whole["weights"])
            self.assertEqual(result["bias"], whole["bias"])
            self.assertEqual(result["net_energy_kwh"], whole["net_energy_kwh"])
            self.assertEqual(result["active_count"], whole["active_kept"])
            self.assertEqual(result["lock_rev"], whole["lock_rev"])
        finally:
            coord.close()

    def test_interrupted_round_hides_partial_results(self) -> None:
        pulses = _pulses(30, seed=91)
        batches = _chunks(pulses, 10)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "rounds.sqlite3")
            coord = CorridorReplayCoordinator(db_path=db_file)
            coord.ensure_corridor("corr", feature_dim=4)
            coord.submit_eval_batch("corr", "r1", "b0", batches[0], "k0", 1, _CUTOFF, 3)
            coord.submit_eval_batch("corr", "r1", "b1", batches[1], "k1", 1, _CUTOFF, 3)
            before = coord.get_corridor_state("corr")
            self.assertEqual(before["lock_rev"], 1)
            self.assertEqual(before["net_energy_kwh"], 0.0)
            self.assertEqual(before["ledger_entries"], 0)
            coord.close()

            # Recovery: ledger still reflects only the last complete result.
            reopened = CorridorReplayCoordinator(db_path=db_file)
            try:
                after = reopened.get_corridor_state("corr")
                self.assertEqual(after["lock_rev"], 1)
                self.assertEqual(after["net_energy_kwh"], 0.0)
                self.assertEqual(after["ledger_entries"], 0)
                status = reopened.get_eval_round_status("corr", "r1")
                self.assertEqual(status["status"], "OPEN")
                self.assertEqual(status["staged_batches"], 2)

                resumed = reopened.submit_eval_batch("corr", "r1", "b2", batches[2], "k2", 1, _CUTOFF, 3)
                self.assertTrue(resumed["finalized"])
            finally:
                reopened.close()

        ref = CorridorReplayCoordinator(":memory:")
        try:
            ref.ensure_corridor("corr", feature_dim=4)
            whole = ref.process_corridor_batch("corr", pulses, "s", "k", 1, 1, _CUTOFF)
            self.assertEqual(resumed["weights"], whole["weights"])
            self.assertEqual(resumed["net_energy_kwh"], whole["net_energy_kwh"])
        finally:
            ref.close()

    def test_concurrent_retries_never_double_post(self) -> None:
        pulses = _pulses(30, seed=91)
        batches = _chunks(pulses, 10)
        coord = CorridorReplayCoordinator(":memory:")
        try:
            coord.ensure_corridor("corr", feature_dim=4)
            errors: list[Exception] = []

            def worker(tag: int) -> None:
                try:
                    for _ in range(3):  # same-round concurrent retries
                        coord.submit_eval_batch(
                            "corr", "rc", f"b{tag}", batches[tag], f"kc-{tag}", 1, _CUTOFF, 3
                        )
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(tag,)) for tag in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            final = coord.get_corridor_state("corr")
            self.assertEqual(final["lock_rev"], 2)
            self.assertEqual(final["ledger_entries"], 1)

            ref = CorridorReplayCoordinator(":memory:")
            try:
                ref.ensure_corridor("corr", feature_dim=4)
                whole = ref.process_corridor_batch("corr", pulses, "s", "k", 1, 1, _CUTOFF)
                self.assertEqual(final["weights"], whole["weights"])
                self.assertAlmostEqual(final["net_energy_kwh"], whole["net_energy_kwh"], places=9)
            finally:
                ref.close()
        finally:
            coord.close()

    def test_idempotency_conflict_rejected(self) -> None:
        coord = CorridorReplayCoordinator(":memory:")
        try:
            coord.ensure_corridor("corr", feature_dim=4)
            pulses = _pulses(10, seed=7)
            coord.submit_eval_batch("corr", "r1", "b0", pulses, "same-key", 1, _CUTOFF, 2)
            with self.assertRaises(IdempotencyConflictError):
                coord.submit_eval_batch("corr", "r1", "b0", _pulses(10, seed=8), "same-key", 1, _CUTOFF, 2)
        finally:
            coord.close()

    def test_finalize_incomplete_round_rejected(self) -> None:
        coord = CorridorReplayCoordinator(":memory:")
        try:
            coord.ensure_corridor("corr", feature_dim=4)
            pulses = _pulses(10, seed=7)
            coord.submit_eval_batch("corr", "r1", "b0", pulses, "k0", 1, _CUTOFF, 2)
            with self.assertRaises(VersionFenceError):
                coord.store.finalize_eval_round(
                    corridor_id="corr", round_id="r1", expected_lock_rev=1, rule_epoch=1,
                    next_weights=(0.0, 0.0, 0.0, 0.0), next_bias=0.0, next_step=0,
                    active_delta=0, energy_delta_dec="0", shard_payload={}, sections=(),
                )
            status = coord.get_eval_round_status("corr", "r1")
            self.assertEqual(status["status"], "OPEN")
        finally:
            coord.close()

    def test_recover_pending_rounds_finalizes_only_sealed(self) -> None:
        pulses = _pulses(30, seed=91)
        batches = _chunks(pulses, 10)
        coord = CorridorReplayCoordinator(":memory:")
        try:
            coord.ensure_corridor("corr", feature_dim=4)
            # Sealed but never finalized (crash between seal and commit).
            coord.store.stage_round_batch("corr", "r2", "b0", "r2-k0", 1, _CUTOFF, 2, [p.to_dict() for p in batches[0]])
            coord.store.stage_round_batch("corr", "r2", "b1", "r2-k1", 1, _CUTOFF, 2, [p.to_dict() for p in batches[1]])
            # Still open round stays staged and invisible to the ledger.
            coord.submit_eval_batch("corr", "r3", "b0", batches[2], "r3-k0", 1, _CUTOFF, 2)

            report = coord.recover_pending_rounds()
            self.assertEqual([r["round_id"] for r in report["recovered_rounds"]], ["r2"])
            self.assertEqual([r["round_id"] for r in report["open_rounds"]], ["r3"])
            self.assertEqual(coord.get_eval_round_status("corr", "r2")["status"], "FINALIZED")
            self.assertEqual(coord.get_eval_round_status("corr", "r3")["status"], "OPEN")
            state = coord.get_corridor_state("corr")
            self.assertEqual(state["ledger_entries"], 1)
        finally:
            coord.close()

    def test_late_batch_after_finalize_fenced(self) -> None:
        pulses = _pulses(20, seed=5)
        batches = _chunks(pulses, 10)
        coord = CorridorReplayCoordinator(":memory:")
        try:
            coord.ensure_corridor("corr", feature_dim=4)
            coord.submit_eval_batch("corr", "r1", "b0", batches[0], "k0", 1, _CUTOFF, 2)
            coord.submit_eval_batch("corr", "r1", "b1", batches[1], "k1", 1, _CUTOFF, 2)
            with self.assertRaises(VersionFenceError):
                coord.submit_eval_batch("corr", "r1", "b2", batches[0], "k2", 1, _CUTOFF, 2)
            # Retry of an already-staged batch dedups instead of failing.
            retry = coord.submit_eval_batch("corr", "r1", "b0", batches[0], "k0", 1, _CUTOFF, 2)
            self.assertTrue(retry["deduplicated"])
            self.assertEqual(retry["round_status"], "FINALIZED")
        finally:
            coord.close()

    def test_http_round_lifecycle_endpoints(self) -> None:
        coord = CorridorReplayCoordinator(":memory:")
        try:
            pulses = [p.to_dict() for p in _pulses(20, seed=5)]
            batches = _chunks(pulses, 10)
            st1, b1 = dispatch_request(
                coord, "POST", "/api/v1/corridors/corr/rounds/r1/batches",
                body={
                    "batch_id": "b0", "idempotency_key": "h0", "rule_epoch": 1,
                    "cutoff_ts": _CUTOFF, "expected_batches": 2, "pulses": batches[0],
                },
            )
            self.assertEqual(st1, 200)
            self.assertFalse(b1["finalized"])
            self.assertEqual(b1["round_status"], "OPEN")

            st_get, b_get = dispatch_request(coord, "GET", "/api/v1/corridors/corr/rounds/r1")
            self.assertEqual(st_get, 200)
            self.assertEqual(b_get["staged_batches"], 1)

            st2, b2 = dispatch_request(
                coord, "POST", "/api/v1/corridors/corr/rounds/r1/batches",
                body={
                    "batch_id": "b1", "idempotency_key": "h1", "rule_epoch": 1,
                    "cutoff_ts": _CUTOFF, "expected_batches": 2, "pulses": batches[1],
                },
            )
            self.assertEqual(st2, 200)
            self.assertTrue(b2["finalized"])
            self.assertEqual(b2["round_status"], "FINALIZED")

            # Idempotent re-finalize via the finalize endpoint.
            st3, b3 = dispatch_request(coord, "POST", "/api/v1/corridors/corr/rounds/r1/finalize", body={})
            self.assertEqual(st3, 200)
            self.assertTrue(b3["finalize_deduplicated"])

            st4, b4 = dispatch_request(coord, "POST", "/api/v1/recovery/rounds", body={})
            self.assertEqual(st4, 200)
            self.assertEqual(b4["recovered_rounds"], [])
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
