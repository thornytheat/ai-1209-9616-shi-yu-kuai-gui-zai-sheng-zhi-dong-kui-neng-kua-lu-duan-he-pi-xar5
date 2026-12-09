"""Unit tests for traction_line_feed telemetry intake and slot masking."""

import math
import random
import unittest

from suburban_regen_replay.traction_line_feed.contracts import BrakingPulse
from suburban_regen_replay.traction_line_feed.service import (
    ingest_and_slice_corridor,
    parse_pulse_payloads,
    partition_by_section,
)


def _make_pulse(
    slot_seq: int,
    interval_ts: int = 1700000100,
    section_id: str = "sec_a",
    coast_flag: bool = False,
    feed_status: str = "ACTIVE",
    catenary_kv: float = 25.2,
    regen_amps: float = 240.0,
    feats: tuple[float, ...] = (1.0, 2.0, 3.0),
) -> BrakingPulse:
    return BrakingPulse(
        substation_id="sub_01",
        section_id=section_id,
        train_run_id="run_101",
        slot_seq=slot_seq,
        interval_ts=interval_ts,
        catenary_kv=catenary_kv,
        regen_amps=regen_amps,
        dwell_sec=12.0 if not coast_flag else 0.0,
        coast_flag=coast_flag,
        absorber_feats=feats,
        target_absorb_kwh=18.5 if not coast_flag else 0.0,
        feed_status=feed_status,
    )


class TestTractionLineFeed(unittest.TestCase):
    """Verify causal fencing, slot classification, padding, and canonical order."""

    def test_canonical_ordering_invariance(self) -> None:
        pulses = [_make_pulse(slot_seq=i, interval_ts=1700000000 + i) for i in range(10)]
        shuffled = list(pulses)
        random.Random(99).shuffle(shuffled)

        env_a, _ = ingest_and_slice_corridor(pulses, "corr_1", 1, 1700000500, batch_size=3)
        env_b, _ = ingest_and_slice_corridor(shuffled, "corr_1", 1, 1700000500, batch_size=3)

        keys_a = [p.canonical_key() for env in env_a for p in env.pulses]
        keys_b = [p.canonical_key() for env in env_b for p in env.pulses]
        self.assertEqual(keys_a, keys_b)

    def test_future_window_leakage_fence(self) -> None:
        pulses = [
            _make_pulse(slot_seq=1, interval_ts=1000),
            _make_pulse(slot_seq=2, interval_ts=1050),
            _make_pulse(slot_seq=3, interval_ts=1200),
            _make_pulse(slot_seq=4, interval_ts=1500),
        ]
        envelopes, audit = ingest_and_slice_corridor(
            pulses, "corr_1", rule_epoch=1, cutoff_ts=1050, batch_size=2
        )
        self.assertEqual(audit.future_fenced, 2)
        self.assertEqual(audit.active_kept, 2)
        kept_ts = [p.interval_ts for env in envelopes for p in env.pulses]
        self.assertEqual(kept_ts, [1000, 1050])

    def test_padding_and_coasting_slot_isolation(self) -> None:
        pulses = [
            _make_pulse(slot_seq=1),
            _make_pulse(slot_seq=2, coast_flag=True, feed_status="COAST"),
            _make_pulse(slot_seq=3, feed_status="PAD"),
            _make_pulse(slot_seq=4, catenary_kv=-999.0),
            _make_pulse(slot_seq=5, regen_amps=math.nan),
        ]
        envelopes, audit = ingest_and_slice_corridor(
            pulses, "corr_1", rule_epoch=1, cutoff_ts=1700000500, batch_size=5
        )
        self.assertEqual(audit.active_kept, 1)
        self.assertEqual(audit.coast_masked, 1)
        self.assertEqual(audit.pad_masked, 1)
        self.assertEqual(audit.sentinel_masked, 2)
        masked = [p for p in envelopes[0].pulses if p.feed_status != "ACTIVE"]
        for item in masked:
            self.assertEqual(item.absorber_feats, (0.0, 0.0, 0.0))
            self.assertEqual(item.target_absorb_kwh, 0.0)

    def test_pad_last_slice_deterministic_slots(self) -> None:
        pulses = [_make_pulse(slot_seq=i) for i in range(5)]
        envelopes, audit = ingest_and_slice_corridor(
            pulses,
            "corr_1",
            rule_epoch=1,
            cutoff_ts=1700000500,
            batch_size=4,
            pad_last_slice=True,
        )
        self.assertEqual(len(envelopes), 2)
        self.assertEqual(len(envelopes[1].pulses), 4)
        self.assertEqual(envelopes[1].padding_count, 3)
        self.assertEqual(envelopes[1].active_count, 1)
        self.assertEqual(audit.active_kept, 5)

    def test_partition_by_section_canonical_groups(self) -> None:
        pulses = [
            _make_pulse(slot_seq=2, section_id="sec_b", interval_ts=1020),
            _make_pulse(slot_seq=1, section_id="sec_a", interval_ts=1010),
            _make_pulse(slot_seq=0, section_id="sec_b", interval_ts=1005),
        ]
        grouped, audit = partition_by_section(
            pulses, "corr_1", rule_epoch=1, cutoff_ts=1100
        )
        self.assertEqual(list(grouped.keys()), ["sec_a", "sec_b"])
        self.assertEqual([p.slot_seq for p in grouped["sec_b"]], [0, 2])
        self.assertEqual(audit.active_kept, 3)

    def test_invalid_batch_size_and_payload_decode(self) -> None:
        with self.assertRaises(ValueError):
            ingest_and_slice_corridor([], "corr_1", 1, 1000, batch_size=0)
        decoded = parse_pulse_payloads([_make_pulse(slot_seq=7).to_dict()])
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].slot_seq, 7)


if __name__ == "__main__":
    unittest.main()
