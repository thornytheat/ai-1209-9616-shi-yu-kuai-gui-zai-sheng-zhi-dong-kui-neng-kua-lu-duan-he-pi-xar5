"""Contracts and exceptions for SQLite WAL traction rule and checkpoint ledger."""

from dataclasses import dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when expected_lock_rev does not match the stored WAL revision."""


class VersionFenceError(RuntimeError):
    """Raised when a commit targets a stale or superseded rule_epoch."""


class IdempotencyConflictError(RuntimeError):
    """Raised when an idempotency_key is reused with a different payload digest."""


@dataclass(frozen=True)
class TractionRuleSnapshot:
    """Versioned corridor rule parameters persisted in traction_rule_versions."""

    corridor_id: str
    rule_epoch: int
    nominal_kv: float = 25.0
    min_std_floor: float = 1e-6
    surge_temp: float = 1.5
    clamp_sigma: float = 6.0
    lr: float = 0.04
    weight_decay: float = 0.002
    clip_norm: float = 4.0
    decay_rate: float = 0.985
    max_kv_deviation: float = 4.5
    max_surge_ratio: float = 12.0
    outlier_attenuation: float = 0.25
    min_active_ratio: float = 0.1

    def to_params_dict(self) -> dict[str, Any]:
        """Serialize rule parameters to JSON-ready mapping."""
        return {
            "nominal_kv": self.nominal_kv,
            "min_std_floor": self.min_std_floor,
            "surge_temp": self.surge_temp,
            "clamp_sigma": self.clamp_sigma,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "clip_norm": self.clip_norm,
            "decay_rate": self.decay_rate,
            "max_kv_deviation": self.max_kv_deviation,
            "max_surge_ratio": self.max_surge_ratio,
            "outlier_attenuation": self.outlier_attenuation,
            "min_active_ratio": self.min_active_ratio,
        }

    @classmethod
    def from_params_dict(
        cls,
        corridor_id: str,
        rule_epoch: int,
        params: dict[str, Any],
    ) -> "TractionRuleSnapshot":
        """Reconstruct a TractionRuleSnapshot from stored JSON parameters."""
        return cls(
            corridor_id=corridor_id,
            rule_epoch=rule_epoch,
            nominal_kv=float(params["nominal_kv"]),
            min_std_floor=float(params["min_std_floor"]),
            surge_temp=float(params["surge_temp"]),
            clamp_sigma=float(params["clamp_sigma"]),
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
            clip_norm=float(params["clip_norm"]),
            decay_rate=float(params["decay_rate"]),
            max_kv_deviation=float(params["max_kv_deviation"]),
            max_surge_ratio=float(params["max_surge_ratio"]),
            outlier_attenuation=float(params["outlier_attenuation"]),
            min_active_ratio=float(params["min_active_ratio"]),
        )


@dataclass(frozen=True)
class CorridorCheckpoint:
    """Persisted checkpoint state for a suburban express rail corridor."""

    corridor_id: str
    active_epoch: int
    lock_rev: int
    step_index: int
    feature_dim: int
    weights: tuple[float, ...]
    bias: float
    net_energy_dec: str
    active_count: int
    journal_mode: str


@dataclass(frozen=True)
class LedgerCommitRecord:
    """Committed or retracted shard audit record stored in shard_commit_ledger."""

    idempotency_key: str
    corridor_id: str
    shard_id: str
    rule_epoch: int
    lock_rev: int
    payload_digest: str
    active_count: int
    energy_sum_dec: str
    status: str
    deduplicated: bool = False


@dataclass(frozen=True)
class RoundStageReceipt:
    """Receipt returned after staging one split batch of an evaluation round."""

    corridor_id: str
    round_id: str
    batch_id: str
    idempotency_key: str
    rule_epoch: int
    staged_batches: int
    expected_batches: int
    round_status: str
    payload_digest: str
    deduplicated: bool = False

    @property
    def round_sealed(self) -> bool:
        """Return True when every expected batch of the round has been staged."""
        return self.round_status in {"SEALED", "FINALIZED"}


@dataclass(frozen=True)
class RoundFinalizeReceipt:
    """Receipt returned after atomically posting a sealed evaluation round."""

    corridor_id: str
    round_id: str
    rule_epoch: int
    lock_rev: int
    payload_digest: str
    active_count: int
    energy_sum_dec: str
    status: str
    deduplicated: bool = False


@dataclass(frozen=True)
class EvalRoundStatus:
    """Read model describing the lifecycle state of an evaluation round."""

    corridor_id: str
    round_id: str
    rule_epoch: int
    cutoff_ts: int
    expected_batches: int
    staged_batches: int
    status: str
    lock_rev: int | None
    sections: tuple[str, ...]
    created_at: float
    finalized_at: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the round status to a JSON-ready mapping."""
        return {
            "corridor_id": self.corridor_id,
            "round_id": self.round_id,
            "rule_epoch": self.rule_epoch,
            "cutoff_ts": self.cutoff_ts,
            "expected_batches": self.expected_batches,
            "staged_batches": self.staged_batches,
            "status": self.status,
            "lock_rev": self.lock_rev,
            "sections": list(self.sections),
            "created_at": self.created_at,
            "finalized_at": self.finalized_at,
        }
