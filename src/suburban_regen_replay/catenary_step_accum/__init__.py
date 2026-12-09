"""Public interface for absorber gradient accumulation and step updates."""

from .contracts import AbsorberModelState, StepScheduleConfig, StepUpdateReceipt
from .service import (
    accumulate_micro_slice,
    apply_accumulated_step,
    clip_gradients,
    compute_pulse_gradients,
    init_absorber_state,
    merge_accumulated_shards,
    reset_state_for_epoch,
    safe_l2_norm,
)

__all__ = [
    "AbsorberModelState",
    "StepScheduleConfig",
    "StepUpdateReceipt",
    "accumulate_micro_slice",
    "apply_accumulated_step",
    "clip_gradients",
    "compute_pulse_gradients",
    "init_absorber_state",
    "merge_accumulated_shards",
    "reset_state_for_epoch",
    "safe_l2_norm",
]
