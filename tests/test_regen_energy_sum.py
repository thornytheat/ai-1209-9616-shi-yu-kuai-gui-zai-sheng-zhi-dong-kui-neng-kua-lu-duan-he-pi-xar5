"""Unit tests for regen_energy_sum exact reduction and shard retraction."""

import unittest

from suburban_regen_replay.coast_slot_mask.contracts import ScaledPulseVector
from suburban_regen_replay.regen_energy_sum.contracts import SectionEnergyShard
from suburban_regen_replay.regen_energy_sum.service import (
    SectionEnergyReducer,
    compare_reduction_shards,
    reduce_section_shards,
)


def _scaled(
    idx: int,
    section_id: str,
    energy: float,
    weight: float = 0.8,
    active: bool = True,
) -> ScaledPulseVector:
    return ScaledPulseVector(
        pulse_key=(1700000000 + idx, "sub_01", section_id, "run_01", idx),
        substation_id="sub_01",
        section_id=section_id,
        interval_ts=1700000000 + idx,
        rule_epoch=1,
        features=(0.5 * idx, -0.25 * idx),
        target_absorb_kwh=energy,
        trust_weight=weight if active else 0.0,
        surge_score=0.4,
        is_active=active,
    )


class TestRegenEnergySum(unittest.TestCase):
    """Verify exact decimal accumulation, tree merge invariance, and retraction."""

    def test_order_and_shard_partition_equivalence(self) -> None:
        items = [
            _scaled(i, f"sec_{i % 3}", energy=10.125 + (i * 0.03125), weight=0.75)
            for i in range(18)
        ]
        r_seq = SectionEnergyReducer(rule_epoch=1, feature_dim=2)
        for item in items:
            r_seq.add_scaled_pulse(item, grad_vec=(0.1 * item.target_absorb_kwh, -0.2), bias_grad=0.3)
        snap_seq = r_seq.snapshot("seq")

        shards = []
        for sec_idx in range(3):
            sec_id = f"sec_{sec_idx}"
            sub_red = SectionEnergyReducer(rule_epoch=1, feature_dim=2)
            for item in reversed([x for x in items if x.section_id == sec_id]):
                sub_red.add_scaled_pulse(
                    item, grad_vec=(0.1 * item.target_absorb_kwh, -0.2), bias_grad=0.3
                )
            shards.append(sub_red.snapshot(f"shard_{sec_id}", section_id=sec_id))

        snap_tree = reduce_section_shards(list(reversed(shards)), rule_epoch=1, feature_dim=2)
        parity = compare_reduction_shards(snap_seq, snap_tree, tol=0.0)
        self.assertTrue(parity.exact_match)

    def test_large_offset_cancellation_recovery(self) -> None:
        r = SectionEnergyReducer(rule_epoch=1, feature_dim=2)
        r.add_scaled_pulse(_scaled(0, "sec_a", energy=1e15))
        r.add_scaled_pulse(_scaled(1, "sec_a", energy=1.375))
        r.add_scaled_pulse(_scaled(2, "sec_a", energy=-1e15))
        snap = r.snapshot("cancel")
        self.assertEqual(snap.net_energy_kwh, 1.375)

    def test_masked_pulse_zero_contribution(self) -> None:
        r = SectionEnergyReducer(rule_epoch=1, feature_dim=2)
        r.add_scaled_pulse(_scaled(0, "sec_a", energy=12.5), grad_vec=(1.0, 2.0), bias_grad=0.5)
        r.add_scaled_pulse(
            _scaled(1, "sec_a", energy=999.0, active=False),
            grad_vec=(100.0, 200.0),
            bias_grad=50.0,
        )
        snap = r.snapshot("masked")
        self.assertEqual(snap.active_count, 1)
        self.assertEqual(snap.masked_count, 1)
        self.assertEqual(snap.net_energy_kwh, 12.5)
        self.assertEqual(snap.grad_sums, (1.0, 2.0))

    def test_retract_shard_exact_subtraction(self) -> None:
        r_full = SectionEnergyReducer(rule_epoch=1, feature_dim=2)
        r_keep = SectionEnergyReducer(rule_epoch=1, feature_dim=2)
        r_drop = SectionEnergyReducer(rule_epoch=1, feature_dim=2)
        for i in range(6):
            p = _scaled(i, "sec_a", energy=100.0 + i * 0.125)
            r_full.add_scaled_pulse(p, grad_vec=(0.5, 0.25))
            if i < 4:
                r_keep.add_scaled_pulse(p, grad_vec=(0.5, 0.25))
            else:
                r_drop.add_scaled_pulse(p, grad_vec=(0.5, 0.25))

        drop_shard = r_drop.snapshot("late_shard", "sec_a")
        r_full.retract_shard(drop_shard)
        parity = compare_reduction_shards(r_full.snapshot("after"), r_keep.snapshot("keep"), tol=0.0)
        self.assertTrue(parity.exact_match)

    def test_shard_serialization_roundtrip(self) -> None:
        r = SectionEnergyReducer(rule_epoch=1, feature_dim=2)
        r.add_scaled_pulse(_scaled(0, "sec_a", energy=42.25), grad_vec=(1.5, -2.5), bias_grad=0.75)
        snap = r.snapshot("ser_1", "sec_a")
        restored = SectionEnergyShard.from_dict(snap.to_dict())
        self.assertEqual(snap, restored)

    def test_epoch_mismatch_raises_on_merge_or_retract(self) -> None:
        r_ep2 = SectionEnergyReducer(rule_epoch=2, feature_dim=2)
        s_ep1 = SectionEnergyReducer(rule_epoch=1, feature_dim=2).snapshot("old")
        with self.assertRaises(ValueError):
            r_ep2.merge_shard(s_ep1)
        with self.assertRaises(ValueError):
            r_ep2.retract_shard(s_ep1)


if __name__ == "__main__":
    unittest.main()
