"""Unit tests for catenary_step_accum gradient accumulation and epoch isolation."""

import math
import unittest

from suburban_regen_replay.catenary_step_accum.contracts import StepScheduleConfig
from suburban_regen_replay.catenary_step_accum.service import (
    accumulate_micro_slice,
    apply_accumulated_step,
    clip_gradients,
    init_absorber_state,
    reset_state_for_epoch,
)
from suburban_regen_replay.coast_slot_mask.contracts import ScaledPulseVector


def _scaled_vec(
    idx: int,
    feats: tuple[float, ...],
    target: float,
    epoch: int = 1,
    active: bool = True,
) -> ScaledPulseVector:
    return ScaledPulseVector(
        pulse_key=(1700000000 + idx, "sub_01", "sec_01", "run_01", idx),
        substation_id="sub_01",
        section_id="sec_01",
        interval_ts=1700000000 + idx,
        rule_epoch=epoch,
        features=feats,
        target_absorb_kwh=target,
        trust_weight=0.9 if active else 0.0,
        surge_score=0.5,
        is_active=active,
    )


class TestCatenaryStepAccum(unittest.TestCase):
    """Verify micro-batch equivalence, overflow-safe clipping, and epoch resets."""

    def test_micro_batch_vs_full_batch_gradient_equivalence(self) -> None:
        cfg = StepScheduleConfig(rule_epoch=1, feature_dim=3, lr=0.05)
        pulses = [_scaled_vec(i, (0.2 * i, -0.1 * i, 0.5), 10.0 + i) for i in range(6)]

        s_full = accumulate_micro_slice(init_absorber_state(cfg), pulses, slice_id="full")
        _, r_full = apply_accumulated_step(s_full, cfg)

        s_micro = init_absorber_state(cfg)
        for idx in range(0, len(pulses), 2):
            s_micro = accumulate_micro_slice(s_micro, pulses[idx : idx + 2], slice_id=f"m_{idx}")
        _, r_micro = apply_accumulated_step(s_micro, cfg)

        self.assertEqual(r_full.weights, r_micro.weights)
        self.assertEqual(r_full.bias, r_micro.bias)
        self.assertEqual(r_full.loss_mse, r_micro.loss_mse)

    def test_extreme_gradient_norm_clipping_no_overflow(self) -> None:
        clipped_g, clipped_b, pre_norm, post_norm, clipped = clip_gradients(
            grad_vec=(1e160, -2e160), bias_grad=5e159, clip_norm=4.0
        )
        self.assertTrue(clipped)
        self.assertTrue(math.isfinite(pre_norm))
        self.assertAlmostEqual(post_norm, 4.0, places=9)
        self.assertTrue(all(math.isfinite(val) for val in clipped_g))
        self.assertTrue(math.isfinite(clipped_b))

    def test_all_masked_accum_skips_weight_mutation(self) -> None:
        cfg = StepScheduleConfig(rule_epoch=1, feature_dim=2)
        state = init_absorber_state(cfg, initial_weights=(0.4, -0.2), initial_bias=1.5)
        masked = [_scaled_vec(0, (9.0, 9.0), 50.0, active=False)]
        state = accumulate_micro_slice(state, masked)
        next_state, receipt = apply_accumulated_step(state, cfg)
        self.assertFalse(receipt.applied)
        self.assertEqual(next_state.weights, (0.4, -0.2))
        self.assertEqual(next_state.bias, 1.5)

    def test_schedule_decay_and_weight_decay(self) -> None:
        cfg = StepScheduleConfig(rule_epoch=1, feature_dim=2, lr=0.1, decay_rate=0.5)
        s0 = init_absorber_state(cfg, initial_weights=(1.0, 1.0), step_index=0)
        p = [_scaled_vec(0, (1.0, 0.0), 0.0)]
        s1, r1 = apply_accumulated_step(accumulate_micro_slice(s0, p), cfg)
        _, r2 = apply_accumulated_step(accumulate_micro_slice(s1, p), cfg)
        self.assertAlmostEqual(r1.effective_lr, 0.1, places=9)
        self.assertAlmostEqual(r2.effective_lr, 0.05, places=9)

    def test_stale_epoch_pulse_rejected(self) -> None:
        cfg = StepScheduleConfig(rule_epoch=2, feature_dim=2)
        state = init_absorber_state(cfg)
        with self.assertRaises(ValueError):
            accumulate_micro_slice(state, [_scaled_vec(0, (1.0, 1.0), 5.0, epoch=1)])

    def test_reset_state_for_epoch_clears_stale_accum(self) -> None:
        cfg = StepScheduleConfig(rule_epoch=2, feature_dim=2)
        state = accumulate_micro_slice(
            init_absorber_state(cfg),
            [_scaled_vec(0, (1.0, 2.0), 10.0, epoch=2)],
        )
        self.assertEqual(state.accum_shard.active_count, 1)
        clean = reset_state_for_epoch(
            state, new_rule_epoch=1, restore_weights=(0.1, 0.2), restore_bias=0.5, restore_step=3
        )
        self.assertEqual(clean.rule_epoch, 1)
        self.assertEqual(clean.accum_shard.active_count, 0)
        self.assertEqual(clean.weights, (0.1, 0.2))
        self.assertEqual(clean.step_index, 3)


if __name__ == "__main__":
    unittest.main()
