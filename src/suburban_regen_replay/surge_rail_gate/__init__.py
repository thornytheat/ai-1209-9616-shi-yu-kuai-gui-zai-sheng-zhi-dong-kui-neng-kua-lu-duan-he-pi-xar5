"""Public interface for pantograph surge gating and rule epoch fencing."""

from .contracts import GateVerdict, SectionSurgeReport, SurgeGatePolicy
from .service import (
    apply_surge_attenuation,
    check_epoch_alignment,
    detect_future_violations,
    evaluate_surge_gate,
)

__all__ = [
    "GateVerdict",
    "SectionSurgeReport",
    "SurgeGatePolicy",
    "apply_surge_attenuation",
    "check_epoch_alignment",
    "detect_future_violations",
    "evaluate_surge_gate",
]
