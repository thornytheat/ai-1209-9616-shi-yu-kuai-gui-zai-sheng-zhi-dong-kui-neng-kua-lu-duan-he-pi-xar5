"""Contracts for catenary feature scaling, coasting masks, and moment estimation."""

from dataclasses import dataclass

DEFAULT_NOMINAL_KV = 25.0
DEFAULT_MIN_STD_FLOOR = 1e-6
DEFAULT_SURGE_TEMP = 1.5
DEFAULT_CLAMP_SIGMA = 6.0


@dataclass(frozen=True)
class TractionScaleRule:
    """Versioned scaling parameters for traction substation telemetry."""

    rule_epoch: int
    nominal_kv: float = DEFAULT_NOMINAL_KV
    min_std_floor: float = DEFAULT_MIN_STD_FLOOR
    surge_temp: float = DEFAULT_SURGE_TEMP
    clamp_sigma: float = DEFAULT_CLAMP_SIGMA

    def validate(self) -> None:
        """Ensure scaling parameters stay within safe positive bounds."""
        if self.rule_epoch < 1:
            raise ValueError("rule_epoch must be >= 1")
        if self.nominal_kv <= 0.0:
            raise ValueError("nominal_kv must be positive")
        if self.min_std_floor <= 0.0:
            raise ValueError("min_std_floor must be positive")
        if self.surge_temp <= 0.0:
            raise ValueError("surge_temp must be positive")
        if self.clamp_sigma <= 0.0:
            raise ValueError("clamp_sigma must be positive")


@dataclass(frozen=True)
class CatenaryMoments:
    """Shifted second-order moment summary computed strictly on active pulses."""

    rule_epoch: int
    feature_dim: int
    active_count: int
    masked_count: int
    anchor_vec: tuple[float, ...]
    mean_vec: tuple[float, ...]
    var_vec: tuple[float, ...]
    std_vec: tuple[float, ...]
    zero_var_dims: tuple[int, ...]
    mean_dec: tuple[str, ...] = ()
    var_dec: tuple[str, ...] = ()
    std_dec: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScaledPulseVector:
    """Scaled pulse observation with zeroed contribution when masked."""

    pulse_key: tuple[int, str, str, str, int]
    substation_id: str
    section_id: str
    interval_ts: int
    rule_epoch: int
    features: tuple[float, ...]
    target_absorb_kwh: float
    trust_weight: float
    surge_score: float
    is_active: bool
