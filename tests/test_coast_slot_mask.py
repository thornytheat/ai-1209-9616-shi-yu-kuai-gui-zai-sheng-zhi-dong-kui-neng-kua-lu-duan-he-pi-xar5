"""Unit tests for coast_slot_mask shifted moments, masking, and surge safety."""

import math
import unittest

from suburban_regen_replay.coast_slot_mask.contracts import TractionScaleRule
from suburban_regen_replay.coast_slot_mask.service import (
    fit_catenary_moments,
    merge_catenary_moments,
    normalize_surge_distribution,
    scale_pulse_batch,
    stabilized_sigmoid,
)
from suburban_regen_replay.traction_line_feed.contracts import BrakingPulse


def _pulse(
    slot_seq: int,
    feats: tuple[float, ...],
    coast: bool = False,
    status: str = "ACTIVE",
    kv: float = 25.0,
    amps: float = 200.0,
) -> BrakingPulse:
    return BrakingPulse(
        substation_id="sub_01",
        section_id="sec_01",
        train_run_id="run_01",
        slot_seq=slot_seq,
        interval_ts=1700000000 + slot_seq,
        catenary_kv=kv,
        regen_amps=amps,
        dwell_sec=0.0 if coast else 10.0,
        coast_flag=coast,
        absorber_feats=feats,
        target_absorb_kwh=0.0 if coast else 15.0,
        feed_status=status,
    )


class TestCoastSlotMask(unittest.TestCase):
    """Verify shifted variance stability, zero-var guards, and surge bounds."""

    def test_large_offset_variance_stability(self) -> None:
        offset = 1e10
        deltas = [1.0, 2.0, 3.0, 4.0]
        pulses = [_pulse(i, (offset + d, offset + 2.0 * d)) for i, d in enumerate(deltas)]
        rule = TractionScaleRule(rule_epoch=1)
        moments = fit_catenary_moments(pulses, rule=rule, feature_dim=2)
        self.assertAlmostEqual(moments.mean_vec[0], offset + 2.5, places=6)
        self.assertAlmostEqual(moments.var_vec[0], 1.25, places=9)
        self.assertAlmostEqual(moments.var_vec[1], 5.0, places=9)

    def test_zero_variance_and_empty_bucket_guard(self) -> None:
        rule = TractionScaleRule(rule_epoch=1)
        flat_pulses = [_pulse(i, (25.0, 100.0)) for i in range(4)]
        flat_moments = fit_catenary_moments(flat_pulses, rule=rule, feature_dim=2)
        self.assertEqual(flat_moments.std_vec, (1.0, 1.0))
        self.assertEqual(flat_moments.zero_var_dims, (0, 1))
        scaled_flat = scale_pulse_batch(flat_pulses, flat_moments, rule)
        for item in scaled_flat:
            self.assertEqual(item.features, (0.0, 0.0))

        all_coast = [_pulse(i, (10.0, 20.0), coast=True, status="COAST") for i in range(3)]
        empty_moments = fit_catenary_moments(all_coast, rule=rule, feature_dim=2)
        self.assertEqual(empty_moments.active_count, 0)
        self.assertEqual(empty_moments.std_vec, (1.0, 1.0))

    def test_coasting_and_padding_excluded_from_moments(self) -> None:
        rule = TractionScaleRule(rule_epoch=1)
        active = [_pulse(0, (2.0, 4.0)), _pulse(1, (6.0, 8.0))]
        with_masked = active + [
            _pulse(2, (9999.0, -9999.0), coast=True, status="COAST"),
            _pulse(3, (5000.0, 5000.0), coast=True, status="PAD"),
        ]
        m_clean = fit_catenary_moments(active, rule=rule, feature_dim=2)
        m_mixed = fit_catenary_moments(with_masked, rule=rule, feature_dim=2)
        self.assertEqual(m_clean.mean_vec, m_mixed.mean_vec)
        self.assertEqual(m_clean.var_vec, m_mixed.var_vec)
        scaled = scale_pulse_batch(with_masked, m_mixed, rule)
        self.assertEqual(scaled[2].trust_weight, 0.0)
        self.assertEqual(scaled[3].features, (0.0, 0.0))

    def test_extreme_turbulence_confidence_no_overflow_or_underflow(self) -> None:
        weights_hi = normalize_surge_distribution([1e9, 1e9 - 1.0, -1e9])
        self.assertTrue(all(math.isfinite(w) for w in weights_hi))
        self.assertAlmostEqual(sum(weights_hi), 1.0, places=12)

        weights_lo = normalize_surge_distribution([-1e9, -1e9 - 1.0, -1e9 - 2.0])
        self.assertTrue(all(math.isfinite(w) for w in weights_lo))
        self.assertAlmostEqual(sum(weights_lo), 1.0, places=12)
        self.assertEqual(stabilized_sigmoid(1e9), 1.0)
        self.assertEqual(stabilized_sigmoid(-1e9), 0.0)

    def test_parallel_moment_merge_matches_global(self) -> None:
        rule = TractionScaleRule(rule_epoch=1)
        pulses = [_pulse(i, (1000.0 + i * 1.5, 50.0 - i * 0.5)) for i in range(8)]
        m_global = fit_catenary_moments(pulses, rule=rule, feature_dim=2)
        m_left = fit_catenary_moments(pulses[:3], rule=rule, feature_dim=2)
        m_right = fit_catenary_moments(pulses[3:], rule=rule, feature_dim=2)
        m_merged = merge_catenary_moments(m_left, m_right)
        self.assertAlmostEqual(m_global.mean_vec[0], m_merged.mean_vec[0], places=10)
        self.assertAlmostEqual(m_global.var_vec[0], m_merged.var_vec[0], places=10)

    def test_epoch_mismatch_rejected(self) -> None:
        pulses = [_pulse(0, (1.0, 2.0)), _pulse(1, (3.0, 4.0))]
        m1 = fit_catenary_moments(pulses, rule=TractionScaleRule(rule_epoch=1), feature_dim=2)
        with self.assertRaises(ValueError):
            scale_pulse_batch(pulses, moments=m1, rule=TractionScaleRule(rule_epoch=2))


if __name__ == "__main__":
    unittest.main()
