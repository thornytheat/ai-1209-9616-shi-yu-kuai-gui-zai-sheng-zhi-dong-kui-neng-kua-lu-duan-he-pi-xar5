"""Contracts for deterministic cross-section regenerative energy reduction."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SectionEnergyShard:
    """Fixed-footprint exact accumulator snapshot for a section or slice."""

    shard_id: str
    section_id: str
    rule_epoch: int
    feature_dim: int
    active_count: int
    masked_count: int
    energy_sum_dec: str
    weight_sum_dec: str
    loss_sum_dec: str
    bias_grad_dec: str
    grad_sums_dec: tuple[str, ...]

    @property
    def net_energy_kwh(self) -> float:
        """Return IEEE-754 float value of accumulated net absorbed energy."""
        return float(self.energy_sum_dec)

    @property
    def total_trust_weight(self) -> float:
        """Return IEEE-754 float value of accumulated trust weights."""
        return float(self.weight_sum_dec)

    @property
    def total_loss(self) -> float:
        """Return IEEE-754 float value of accumulated weighted loss."""
        return float(self.loss_sum_dec)

    @property
    def bias_grad(self) -> float:
        """Return IEEE-754 float value of accumulated bias gradient."""
        return float(self.bias_grad_dec)

    @property
    def grad_sums(self) -> tuple[float, ...]:
        """Return IEEE-754 float tuple of accumulated feature gradients."""
        return tuple(float(item) for item in self.grad_sums_dec)

    def to_dict(self) -> dict[str, Any]:
        """Serialize shard registers for SQLite WAL persistence."""
        return {
            "shard_id": self.shard_id,
            "section_id": self.section_id,
            "rule_epoch": self.rule_epoch,
            "feature_dim": self.feature_dim,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "energy_sum_dec": self.energy_sum_dec,
            "weight_sum_dec": self.weight_sum_dec,
            "loss_sum_dec": self.loss_sum_dec,
            "bias_grad_dec": self.bias_grad_dec,
            "grad_sums_dec": list(self.grad_sums_dec),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SectionEnergyShard":
        """Reconstruct a SectionEnergyShard from serialized WAL payload."""
        return cls(
            shard_id=str(payload["shard_id"]),
            section_id=str(payload["section_id"]),
            rule_epoch=int(payload["rule_epoch"]),
            feature_dim=int(payload["feature_dim"]),
            active_count=int(payload["active_count"]),
            masked_count=int(payload["masked_count"]),
            energy_sum_dec=str(payload["energy_sum_dec"]),
            weight_sum_dec=str(payload["weight_sum_dec"]),
            loss_sum_dec=str(payload["loss_sum_dec"]),
            bias_grad_dec=str(payload["bias_grad_dec"]),
            grad_sums_dec=tuple(str(v) for v in payload["grad_sums_dec"]),
        )


@dataclass(frozen=True)
class ReductionParitySummary:
    """Comparison summary between two cross-section reduction topologies."""

    left_label: str
    right_label: str
    energy_diff: float
    weight_diff: float
    max_grad_diff: float
    bias_grad_diff: float
    exact_match: bool
