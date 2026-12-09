"""Unit tests for surge_rail_gate outlier gating, causal cutoff, and epoch fence."""

import math
import unittest

from suburban_regen_replay.coast_slot_mask.contracts import ScaledPulseVector
from suburban_regen_replay.surge_rail_gate.contracts import SurgeGatePolicy
from suburban_regen_replay.surge_rail_gate.service import (
    apply_surge_attenuation,
    evaluate_surge_gate,
)
from suburban_regen_replay.traction_line_feed.contracts import BrakingPulse


def _pair(
    idx: int,
    section_id: str = "sec_a",
    ts: int = 1700000100,
    kv: float = 25.2,
    surge: float = 0.5,
    epoch: int = 1,
    active: bool = True,
) -> tuple[BrakingPulse, ScaledPulseVector]:
    raw = BrakingPulse(
        substation_id="sub_01",
        section_id=section_id,
        train_run_id="run_01",
        slot_seq=idx,
        interval_ts=ts,
        catenary_kv=kv,
        regen_amps=200.0 if active else 0.0,
        dwell_sec=10.0 if active else 0.0,
        coast_flag=not active,
        absorber_feats=(0.1, 0.2),
        target_absorb_kwh=14.0 if active else 0.0,
        feed_status="ACTIVE" if active else "COAST",
    )
    scaled = ScaledPulseVector(
        pulse_key=raw.canonical_key(),
        substation_id="sub_01",
        section_id=section_id,
        interval_ts=ts,
        rule_epoch=epoch,
        features=(0.1, -0.1) if active else (0.0, 0.0),
        target_absorb_kwh=raw.target_absorb_kwh,
        trust_weight=0.8 if active else 0.0,
        surge_score=surge if active else 0.0,
        is_active=active,
    )
    return raw, scaled


class TestSurgeRailGate(unittest.TestCase):
    """Verify stale rule fencing, causal cutoff, and arc spike attenuation."""

    def test_stale_calibration_version_fence(self) -> None:
        raw, scaled = _pair(0, epoch=1)
        policy = SurgeGatePolicy(rule_epoch=2, cutoff_ts=1700000500)
        verdict = evaluate_surge_gate([raw], [scaled], policy=policy, incoming_epoch=1)
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.quarantined)
        self.assertIn("stale_rule_epoch", verdict.reason)

    def test_future_shard_timestamp_gated(self) -> None:
        raw, scaled = _pair(0, ts=1700000900)
        policy = SurgeGatePolicy(rule_epoch=1, cutoff_ts=1700000500)
        verdict = evaluate_surge_gate([raw], [scaled], policy=policy, incoming_epoch=1)
        self.assertFalse(verdict.accepted)
        self.assertEqual(verdict.future_violation_count, 1)

    def test_pantograph_outlier_attenuation_deterministic(self) -> None:
        r0, s0 = _pair(0, section_id="sec_a", kv=25.1, surge=0.4)
        r1, s1 = _pair(1, section_id="sec_b", kv=34.0, surge=25.0)
        policy = SurgeGatePolicy(rule_epoch=1, cutoff_ts=1700000500, outlier_attenuation=0.25)
        verdict = evaluate_surge_gate([r0, r1], [s0, s1], policy=policy, incoming_epoch=1)
        self.assertTrue(verdict.accepted)
        self.assertEqual(verdict.outlier_count, 1)
        attenuated = apply_surge_attenuation([s0, s1], policy=policy, verdict=verdict)
        self.assertEqual(attenuated[0].trust_weight, 0.8)
        self.assertAlmostEqual(attenuated[1].trust_weight, 0.2, places=9)

    def test_extreme_turbulence_weight_overflow_underflow(self) -> None:
        r0, s0 = _pair(0, section_id="sec_a", surge=1e8)
        r1, s1 = _pair(1, section_id="sec_b", surge=-1e8)
        policy = SurgeGatePolicy(rule_epoch=1, cutoff_ts=1700000500)
        verdict = evaluate_surge_gate([r0, r1], [s0, s1], policy=policy, incoming_epoch=1)
        self.assertTrue(verdict.accepted)
        weights = [w for _, w in verdict.normalized_section_weights]
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)

    def test_all_masked_slots_pass_safely(self) -> None:
        r0, s0 = _pair(0, active=False)
        policy = SurgeGatePolicy(rule_epoch=1, cutoff_ts=1700000500)
        verdict = evaluate_surge_gate([r0], [s0], policy=policy, incoming_epoch=1)
        self.assertTrue(verdict.accepted)
        self.assertEqual(verdict.reason, "all_slots_masked")

    def test_quarantined_verdict_zeroes_all_pulses(self) -> None:
        r0, s0 = _pair(0, epoch=1)
        policy = SurgeGatePolicy(rule_epoch=2, cutoff_ts=1700000500)
        verdict = evaluate_surge_gate([r0], [s0], policy=policy, incoming_epoch=1)
        gated = apply_surge_attenuation([s0], policy=policy, verdict=verdict)
        self.assertFalse(gated[0].is_active)
        self.assertEqual(gated[0].trust_weight, 0.0)


if __name__ == "__main__":
    unittest.main()
