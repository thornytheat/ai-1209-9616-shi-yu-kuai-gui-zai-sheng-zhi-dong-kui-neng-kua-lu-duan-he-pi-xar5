"""Public interface for catenary feature scaling and coasting slot masking."""

from .contracts import (
    DEFAULT_CLAMP_SIGMA,
    DEFAULT_MIN_STD_FLOOR,
    DEFAULT_NOMINAL_KV,
    DEFAULT_SURGE_TEMP,
    CatenaryMoments,
    ScaledPulseVector,
    TractionScaleRule,
)
from .service import (
    compute_pulse_surge_score,
    compute_pulse_trust_weight,
    fit_catenary_moments,
    merge_catenary_moments,
    normalize_surge_distribution,
    scale_pulse_batch,
    stabilized_sigmoid,
)

__all__ = [
    "CatenaryMoments",
    "DEFAULT_CLAMP_SIGMA",
    "DEFAULT_MIN_STD_FLOOR",
    "DEFAULT_NOMINAL_KV",
    "DEFAULT_SURGE_TEMP",
    "ScaledPulseVector",
    "TractionScaleRule",
    "compute_pulse_surge_score",
    "compute_pulse_trust_weight",
    "fit_catenary_moments",
    "merge_catenary_moments",
    "normalize_surge_distribution",
    "scale_pulse_batch",
    "stabilized_sigmoid",
]
