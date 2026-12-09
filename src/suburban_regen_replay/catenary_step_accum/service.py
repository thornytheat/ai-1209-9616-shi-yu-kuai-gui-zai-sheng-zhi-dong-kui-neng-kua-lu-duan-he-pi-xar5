"""Gradient accumulation, overflow-safe norm clipping, and epoch state fencing."""

import math
from typing import Sequence

from suburban_regen_replay.coast_slot_mask.contracts import ScaledPulseVector
from suburban_regen_replay.regen_energy_sum.contracts import SectionEnergyShard
from suburban_regen_replay.regen_energy_sum.service import SectionEnergyReducer

from .contracts import AbsorberModelState, StepScheduleConfig, StepUpdateReceipt


def safe_l2_norm(values: Sequence[float]) -> float:
    """Compute overflow-safe Euclidean norm using max-magnitude rescaling."""
    mags = [abs(v) for v in values if math.isfinite(v)]
    if not mags:
        return 0.0
    peak = max(mags)
    if peak == 0.0:
        return 0.0
    return peak * math.sqrt(math.fsum((val / peak) ** 2 for val in values if math.isfinite(val)))


def clip_gradients(
    grad_vec: Sequence[float],
    bias_grad: float,
    clip_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Scale weight and bias gradients jointly when L2 norm exceeds clip_norm."""
    pre_norm = safe_l2_norm(list(grad_vec) + [bias_grad])
    if clip_norm <= 0.0 or pre_norm <= clip_norm or pre_norm == 0.0:
        return tuple(grad_vec), bias_grad, pre_norm, pre_norm, False
    scale = clip_norm / pre_norm
    clipped_grads = tuple(val * scale for val in grad_vec)
    clipped_bias = bias_grad * scale
    return clipped_grads, clipped_bias, pre_norm, safe_l2_norm(list(clipped_grads) + [clipped_bias]), True


def init_absorber_state(
    config: StepScheduleConfig,
    initial_weights: Sequence[float] | None = None,
    initial_bias: float = 0.0,
    step_index: int = 0,
) -> AbsorberModelState:
    """Initialize absorber model parameters and empty gradient accumulator."""
    config.validate()
    if initial_weights is not None and len(initial_weights) != config.feature_dim:
        raise ValueError("initial_weights dimension mismatch")
    weights = tuple(float(v) for v in initial_weights) if initial_weights is not None else tuple(0.0 for _ in range(config.feature_dim))
    empty_shard = SectionEnergyReducer(config.rule_epoch, config.feature_dim).snapshot(shard_id="accum_init")
    return AbsorberModelState(config.rule_epoch, step_index, weights, float(initial_bias), empty_shard)


def compute_pulse_gradients(
    pulse: ScaledPulseVector,
    weights: Sequence[float],
    bias: float,
) -> tuple[tuple[float, ...], float, float]:
    """Compute weighted linear regression gradients; masked slots yield zero."""
    dim = len(weights)
    if not pulse.is_active or pulse.trust_weight <= 0.0:
        return tuple(0.0 for _ in range(dim)), 0.0, 0.0
    if len(pulse.features) != dim:
        raise ValueError("Pulse feature dimension mismatch with absorber weights")
    err = math.fsum(w * x for w, x in zip(weights, pulse.features)) + bias - pulse.target_absorb_kwh
    if not math.isfinite(err):
        return tuple(0.0 for _ in range(dim)), 0.0, 0.0
    bounded_err = max(-1e120, min(1e120, err))
    sample_loss = 0.5 * pulse.trust_weight * bounded_err * bounded_err
    w_err = pulse.trust_weight * err
    return tuple(w_err * x for x in pulse.features), w_err, sample_loss


def accumulate_micro_slice(
    state: AbsorberModelState,
    scaled_pulses: Sequence[ScaledPulseVector],
    slice_id: str = "micro_accum",
) -> AbsorberModelState:
    """Accumulate scaled pulses into state's exact register without updating weights."""
    reducer = SectionEnergyReducer(rule_epoch=state.rule_epoch, feature_dim=len(state.weights))
    reducer.merge_shard(state.accum_shard)
    for pulse in scaled_pulses:
        if pulse.rule_epoch != state.rule_epoch:
            raise ValueError(f"Stale or mismatched pulse epoch {pulse.rule_epoch} for model epoch {state.rule_epoch}")
        grad_vec, bias_grad, sample_loss = compute_pulse_gradients(pulse, state.weights, state.bias)
        reducer.add_scaled_pulse(pulse, grad_vec=grad_vec, bias_grad=bias_grad, sample_loss=sample_loss)
    return AbsorberModelState(
        state.rule_epoch, state.step_index, state.weights, state.bias, reducer.snapshot(shard_id=slice_id, section_id="corridor")
    )


def merge_accumulated_shards(
    state: AbsorberModelState,
    shards: Sequence[SectionEnergyShard],
    merged_id: str = "merged_accum",
) -> AbsorberModelState:
    """Attach pre-reduced gradient shards into pending model accumulator."""
    reducer = SectionEnergyReducer(rule_epoch=state.rule_epoch, feature_dim=len(state.weights))
    reducer.merge_shard(state.accum_shard)
    for shard in shards:
        reducer.merge_shard(shard)
    return AbsorberModelState(
        state.rule_epoch, state.step_index, state.weights, state.bias, reducer.snapshot(shard_id=merged_id, section_id="corridor")
    )


def apply_accumulated_step(
    state: AbsorberModelState,
    config: StepScheduleConfig,
    scale_multiplier: float = 1.0,
) -> tuple[AbsorberModelState, StepUpdateReceipt]:
    """Apply normalized clipped gradient step with schedule decay and clear buffer."""
    config.validate()
    if state.rule_epoch != config.rule_epoch:
        raise ValueError(f"Model epoch {state.rule_epoch} does not match schedule epoch {config.rule_epoch}")
    if len(state.weights) != config.feature_dim:
        raise ValueError("Model feature_dim does not match schedule config")

    eff_lr = config.lr * (config.decay_rate ** state.step_index) * max(0.0, scale_multiplier)
    empty_shard = SectionEnergyReducer(config.rule_epoch, config.feature_dim).snapshot(shard_id="accum_cleared")
    total_weight = state.accum_shard.total_trust_weight
    if state.accum_shard.active_count == 0 or total_weight <= 0.0:
        receipt = StepUpdateReceipt(state.rule_epoch, state.step_index, False, 0, False, 0.0, 0.0, eff_lr, 0.0, state.weights, state.bias)
        return AbsorberModelState(state.rule_epoch, state.step_index, state.weights, state.bias, empty_shard), receipt

    mean_grads = [g / total_weight for g in state.accum_shard.grad_sums]
    mean_bias_grad = state.accum_shard.bias_grad / total_weight
    mean_loss = state.accum_shard.total_loss / total_weight
    clipped_g, clipped_bg, pre_norm, post_norm, was_clipped = clip_gradients(mean_grads, mean_bias_grad, config.clip_norm)

    decay_factor = 1.0 - eff_lr * config.weight_decay
    new_weights = tuple(w * decay_factor - eff_lr * g for w, g in zip(state.weights, clipped_g))
    new_bias = state.bias - eff_lr * clipped_bg
    next_step = state.step_index + 1
    next_state = AbsorberModelState(state.rule_epoch, next_step, new_weights, new_bias, empty_shard)
    receipt = StepUpdateReceipt(
        state.rule_epoch, next_step, True, state.accum_shard.active_count,
        was_clipped, pre_norm, post_norm, eff_lr, mean_loss, new_weights, new_bias,
    )
    return next_state, receipt


def reset_state_for_epoch(
    state: AbsorberModelState,
    new_rule_epoch: int,
    restore_weights: Sequence[float] | None = None,
    restore_bias: float | None = None,
    restore_step: int = 0,
) -> AbsorberModelState:
    """Isolate and discard stale accumulated gradients upon rule rollback or switch."""
    if new_rule_epoch < 1:
        raise ValueError("new_rule_epoch must be >= 1")
    dim = len(state.weights)
    if restore_weights is not None and len(restore_weights) != dim:
        raise ValueError("Restored weights dimension mismatch")
    weights = tuple(float(v) for v in restore_weights) if restore_weights is not None else state.weights
    bias = float(restore_bias) if restore_bias is not None else state.bias
    fresh_shard = SectionEnergyReducer(new_rule_epoch, dim).snapshot(shard_id=f"epoch_{new_rule_epoch}_clean")
    return AbsorberModelState(new_rule_epoch, restore_step, weights, bias, fresh_shard)
