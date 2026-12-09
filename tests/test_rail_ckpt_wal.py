"""Unit tests for rail_ckpt_wal SQLite WAL persistence, locking, and rollback."""

from pathlib import Path
import tempfile
import unittest

from suburban_regen_replay.catenary_step_accum.contracts import StepScheduleConfig
from suburban_regen_replay.catenary_step_accum.service import (
    accumulate_micro_slice,
    init_absorber_state,
)
from suburban_regen_replay.coast_slot_mask.contracts import ScaledPulseVector
from suburban_regen_replay.rail_ckpt_wal.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    TractionRuleSnapshot,
    VersionFenceError,
)
from suburban_regen_replay.rail_ckpt_wal.service import RailCheckpointStore


class TestRailCkptWal(unittest.TestCase):
    """Verify WAL persistence, BEGIN IMMEDIATE lock, retraction, and rollback."""

    def test_wal_mode_enabled_on_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "corridor.sqlite3"
            store = RailCheckpointStore(db_path=db_file)
            try:
                self.assertEqual(store.journal_mode, "wal")
                ckpt = store.initialize_corridor(
                    TractionRuleSnapshot(corridor_id="line_a", rule_epoch=1),
                    feature_dim=3,
                )
                self.assertEqual(ckpt.lock_rev, 1)
            finally:
                store.close()

            reopened = RailCheckpointStore(db_path=db_file)
            try:
                ckpt2 = reopened.get_checkpoint("line_a")
                self.assertEqual(ckpt2.active_epoch, 1)
                self.assertEqual(ckpt2.feature_dim, 3)
            finally:
                reopened.close()

    def test_optimistic_lock_and_idempotent_commit(self) -> None:
        store = RailCheckpointStore(":memory:")
        try:
            ckpt = store.initialize_corridor(
                TractionRuleSnapshot(corridor_id="line_a", rule_epoch=1), feature_dim=2
            )
            with self.assertRaises(OptimisticLockError):
                store.commit_shard_step(
                    corridor_id="line_a",
                    shard_id="s1",
                    idempotency_key="k1",
                    expected_lock_rev=99,
                    rule_epoch=1,
                    next_weights=(0.1, 0.2),
                    next_bias=0.3,
                    next_step=1,
                    active_delta=4,
                    energy_delta_dec="25.5",
                    shard_payload={"shard_id": "s1"},
                )

            rec1 = store.commit_shard_step(
                corridor_id="line_a",
                shard_id="s1",
                idempotency_key="k1",
                expected_lock_rev=ckpt.lock_rev,
                rule_epoch=1,
                next_weights=(0.1, 0.2),
                next_bias=0.3,
                next_step=1,
                active_delta=4,
                energy_delta_dec="25.5",
                shard_payload={"shard_id": "s1"},
            )
            self.assertFalse(rec1.deduplicated)

            rec_dup = store.commit_shard_step(
                corridor_id="line_a",
                shard_id="s1",
                idempotency_key="k1",
                expected_lock_rev=ckpt.lock_rev,
                rule_epoch=1,
                next_weights=(0.1, 0.2),
                next_bias=0.3,
                next_step=1,
                active_delta=4,
                energy_delta_dec="25.5",
                shard_payload={"shard_id": "s1"},
            )
            self.assertTrue(rec_dup.deduplicated)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_shard_step(
                    corridor_id="line_a",
                    shard_id="s1",
                    idempotency_key="k1",
                    expected_lock_rev=rec1.lock_rev,
                    rule_epoch=1,
                    next_weights=(0.9, 0.9),
                    next_bias=0.3,
                    next_step=1,
                    active_delta=4,
                    energy_delta_dec="99.0",
                    shard_payload={"shard_id": "s1", "changed": True},
                )
        finally:
            store.close()

    def test_version_fence_blocks_stale_epoch_commit(self) -> None:
        store = RailCheckpointStore(":memory:")
        try:
            ckpt = store.initialize_corridor(
                TractionRuleSnapshot(corridor_id="line_a", rule_epoch=1), feature_dim=2
            )
            ckpt2 = store.publish_rule_version(
                TractionRuleSnapshot(corridor_id="line_a", rule_epoch=2, lr=0.08),
                expected_lock_rev=ckpt.lock_rev,
            )
            with self.assertRaises(VersionFenceError):
                store.commit_shard_step(
                    corridor_id="line_a",
                    shard_id="late_ep1",
                    idempotency_key="k-stale",
                    expected_lock_rev=ckpt2.lock_rev,
                    rule_epoch=1,
                    next_weights=(0.1, 0.1),
                    next_bias=0.0,
                    next_step=1,
                    active_delta=2,
                    energy_delta_dec="10.0",
                    shard_payload={"shard_id": "late_ep1"},
                )
        finally:
            store.close()

    def test_late_shard_retraction_and_wal_recovery(self) -> None:
        store = RailCheckpointStore(":memory:")
        try:
            c0 = store.initialize_corridor(
                TractionRuleSnapshot(corridor_id="line_a", rule_epoch=1), feature_dim=2
            )
            r1 = store.commit_shard_step(
                "line_a", "s1", "k1", c0.lock_rev, 1, (0.2, 0.1), 0.5, 1, 3, "15.25", {"id": "s1"}
            )
            r2 = store.commit_shard_step(
                "line_a", "s2", "k2", r1.lock_rev, 1, (0.4, 0.3), 0.7, 2, 2, "10.75", {"id": "s2"}
            )
            retracted = store.retract_late_shard("line_a", "s2", expected_lock_rev=r2.lock_rev)
            self.assertEqual(retracted.status, "RETRACTED")
            ckpt_after = store.get_checkpoint("line_a")
            self.assertEqual(ckpt_after.active_count, 3)
            self.assertEqual(ckpt_after.net_energy_dec, "15.25")
        finally:
            store.close()

    def test_rollback_isolates_stale_accumulators(self) -> None:
        store = RailCheckpointStore(":memory:")
        try:
            c0 = store.initialize_corridor(
                TractionRuleSnapshot(corridor_id="line_a", rule_epoch=1), feature_dim=2
            )
            r1 = store.commit_shard_step(
                "line_a", "s1", "k1", c0.lock_rev, 1, (0.25, 0.5), 1.0, 1, 5, "30.0", {"id": "s1"}
            )
            c2 = store.publish_rule_version(
                TractionRuleSnapshot(corridor_id="line_a", rule_epoch=2), expected_lock_rev=r1.lock_rev
            )
            r2 = store.commit_shard_step(
                "line_a", "s2", "k2", c2.lock_rev, 2, (9.9, 9.9), 5.0, 2, 4, "80.0", {"id": "s2"}
            )
            dirty_state = accumulate_micro_slice(
                init_absorber_state(StepScheduleConfig(rule_epoch=2, feature_dim=2)),
                [
                    ScaledPulseVector(
                        pulse_key=(100, "s", "sec", "r", 1),
                        substation_id="s",
                        section_id="sec",
                        interval_ts=100,
                        rule_epoch=2,
                        features=(1.0, 2.0),
                        target_absorb_kwh=10.0,
                        trust_weight=1.0,
                        surge_score=0.1,
                        is_active=True,
                    )
                ],
            )
            rolled = store.rollback_rule_version(
                "line_a", target_epoch=1, expected_lock_rev=r2.lock_rev
            )
            self.assertEqual(rolled.active_epoch, 1)
            self.assertEqual(rolled.weights, (0.25, 0.5))
            self.assertEqual(rolled.net_energy_dec, "30.0")

            isolated = store.list_ledger_records("line_a", status="ISOLATED_ROLLBACK")
            self.assertEqual(len(isolated), 1)
            synced = store.sync_model_state_from_checkpoint("line_a", dirty_state)
            self.assertEqual(synced.rule_epoch, 1)
            self.assertEqual(synced.accum_shard.active_count, 0)
        finally:
            store.close()

    def test_publish_rule_requires_monotonic_epoch(self) -> None:
        store = RailCheckpointStore(":memory:")
        try:
            c0 = store.initialize_corridor(
                TractionRuleSnapshot(corridor_id="line_a", rule_epoch=2), feature_dim=2
            )
            with self.assertRaises(VersionFenceError):
                store.publish_rule_version(
                    TractionRuleSnapshot(corridor_id="line_a", rule_epoch=2),
                    expected_lock_rev=c0.lock_rev,
                )
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
