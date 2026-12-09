"""Unit tests for regen_replay_bench topology parity and tracemalloc probes."""

import unittest

from suburban_regen_replay.catenary_step_accum.contracts import StepScheduleConfig
from suburban_regen_replay.coast_slot_mask.contracts import TractionScaleRule
from suburban_regen_replay.regen_replay_bench.service import (
    generate_synthetic_corridor_pulses,
    run_streaming_bench,
    verify_replay_parity,
)
from suburban_regen_replay.surge_rail_gate.contracts import SurgeGatePolicy


class TestRegenReplayBench(unittest.TestCase):
    """Verify 6-topology parity and bounded O(1) accumulator memory footprint."""

    def test_single_micro_full_shuffle_exact_parity(self) -> None:
        cutoff = 1700001000
        pulses = generate_synthetic_corridor_pulses(
            num_items=28, feature_dim=4, seed=13, cutoff_ts=cutoff
        )
        report = verify_replay_parity(
            pulses=pulses,
            corridor_id="corr_parity",
            scale_rule=TractionScaleRule(rule_epoch=1),
            step_config=StepScheduleConfig(rule_epoch=1, feature_dim=4),
            gate_policy=SurgeGatePolicy(rule_epoch=1, cutoff_ts=cutoff),
            micro_batch_size=5,
            seed=7,
        )
        self.assertTrue(report.exact_parity)
        self.assertEqual(len(report.topologies), 6)
        self.assertLessEqual(report.max_weight_diff, 1e-11)

    def test_padded_vs_unpadded_zero_contribution(self) -> None:
        cutoff = 1700001000
        pulses = generate_synthetic_corridor_pulses(
            num_items=11, feature_dim=4, seed=21, cutoff_ts=cutoff
        )
        report = verify_replay_parity(
            pulses=pulses,
            corridor_id="corr_pad",
            scale_rule=TractionScaleRule(rule_epoch=1),
            step_config=StepScheduleConfig(rule_epoch=1, feature_dim=4),
            gate_policy=SurgeGatePolicy(rule_epoch=1, cutoff_ts=cutoff),
            micro_batch_size=6,
        )
        by_mode = {snap.mode_name: snap for snap in report.topologies}
        self.assertEqual(by_mode["micro_batch"].weights, by_mode["padded"].weights)
        self.assertEqual(by_mode["micro_batch"].bias, by_mode["padded"].bias)
        self.assertEqual(by_mode["micro_batch"].net_energy_kwh, by_mode["padded"].net_energy_kwh)

    def test_large_offset_multi_topology_parity(self) -> None:
        cutoff = 1700001000
        pulses = generate_synthetic_corridor_pulses(
            num_items=20, feature_dim=4, seed=55, base_offset=1e9, cutoff_ts=cutoff
        )
        report = verify_replay_parity(
            pulses=pulses,
            corridor_id="corr_offset",
            scale_rule=TractionScaleRule(rule_epoch=1),
            step_config=StepScheduleConfig(rule_epoch=1, feature_dim=4),
            gate_policy=SurgeGatePolicy(rule_epoch=1, cutoff_ts=cutoff),
            micro_batch_size=3,
        )
        self.assertTrue(report.exact_parity)

    def test_linear_memory_footprint_probe(self) -> None:
        report = run_streaming_bench(items_count=320, feature_dim=4, batch_size=16, seed=42)
        self.assertTrue(report.linear_bounded)
        self.assertLessEqual(report.memory_growth_ratio, 2.5)
        self.assertGreater(report.throughput_items_per_sec, 0.0)

    def test_fourfold_trains_peak_memory_within_twofold(self) -> None:
        # Batch size stays fixed while train count grows 4x; peak traced
        # memory of the streaming reducer must remain within 2x.
        report = run_streaming_bench(items_count=512, feature_dim=4, batch_size=16, seed=42)
        self.assertEqual(report.items_count, report.batch_size * 32)
        self.assertTrue(report.linear_bounded)
        self.assertLessEqual(report.memory_growth_ratio, 2.0)

    def test_synthetic_generator_determinism(self) -> None:
        a = generate_synthetic_corridor_pulses(num_items=10, feature_dim=4, seed=9)
        b = generate_synthetic_corridor_pulses(num_items=10, feature_dim=4, seed=9)
        self.assertEqual(a, b)

    def test_empty_corridor_parity_graceful(self) -> None:
        report = verify_replay_parity(
            pulses=[],
            corridor_id="corr_empty",
            scale_rule=TractionScaleRule(rule_epoch=1),
            step_config=StepScheduleConfig(rule_epoch=1, feature_dim=4),
            gate_policy=SurgeGatePolicy(rule_epoch=1, cutoff_ts=1700001000),
        )
        self.assertTrue(report.exact_parity)
        self.assertEqual(report.topologies[0].active_count, 0)


if __name__ == "__main__":
    unittest.main()
