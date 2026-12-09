"""Contracts for pantograph surge gating, causal fencing, and epoch isolation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SurgeGatePolicy:
    """Safety and version fence policy for incoming corridor braking shards."""

    rule_epoch: int
    cutoff_ts: int
    nominal_kv: float = 25.0
    max_kv_deviation: float = 4.5
    max_surge_ratio: float = 12.0
    outlier_attenuation: float = 0.25
    min_active_ratio: float = 0.1

    def validate(self) -> None:
        """Verify policy thresholds are positive and attenuation lies in (0, 1]."""
        if self.rule_epoch < 1:
            raise ValueError("rule_epoch must be >= 1")
        if self.nominal_kv <= 0.0:
            raise ValueError("nominal_kv must be positive")
        if self.max_kv_deviation <= 0.0:
            raise ValueError("max_kv_deviation must be positive")
        if self.max_surge_ratio <= 0.0:
            raise ValueError("max_surge_ratio must be positive")
        if not (0.0 < self.outlier_attenuation <= 1.0):
            raise ValueError("outlier_attenuation must be in (0, 1]")


@dataclass(frozen=True)
class SectionSurgeReport:
    """Per-section pantograph bounce and catenary surge diagnostics."""

    section_id: str
    active_count: int
    outlier_count: int
    peak_surge_score: float
    section_attenuation: float
    quarantined: bool


@dataclass(frozen=True)
class GateVerdict:
    """Decision record produced by surge_rail_gate before gradient commit."""

    accepted: bool
    quarantined: bool
    reason: str
    rule_epoch: int
    cutoff_ts: int
    attenuation_factor: float
    outlier_count: int
    future_violation_count: int
    normalized_section_weights: tuple[tuple[str, float], ...]
    section_reports: tuple[SectionSurgeReport, ...]
