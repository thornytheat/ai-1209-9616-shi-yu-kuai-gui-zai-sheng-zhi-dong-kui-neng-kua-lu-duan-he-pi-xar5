"""Contracts for energy-absorption gradient accumulation and scheduled updates."""

from dataclasses import dataclass

from suburban_regen_replay.regen_energy_sum.contracts import SectionEnergyShard


@dataclass(frozen=True)
class StepScheduleConfig:
    """Hyperparameter schedule bound to a specific traction rule epoch."""

    rule_epoch: int
    feature_dim: int
    lr: float = 0.04
    weight_decay: float = 0.002
    clip_norm: float = 4.0
    decay_rate: float = 0.985

    def validate(self) -> None:
        """Validate positive learning rate, clip norm, and schedule bounds."""
        if self.rule_epoch < 1:
            raise ValueError("rule_epoch must be >= 1")
        if self.feature_dim < 1:
            raise ValueError("feature_dim must be >= 1")
        if self.lr <= 0.0:
            raise ValueError("lr must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if self.clip_norm <= 0.0:
            raise ValueError("clip_norm must be positive")
        if not (0.0 < self.decay_rate <= 1.0):
            raise ValueError("decay_rate must be in (0, 1]")


@dataclass(frozen=True)
class AbsorberModelState:
    """Current absorber weights and pending micro-batch gradient accumulator."""

    rule_epoch: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    accum_shard: SectionEnergyShard


@dataclass(frozen=True)
class StepUpdateReceipt:
    """Diagnostic receipt emitted after applying or skipping a gradient step."""

    rule_epoch: int
    step_index: int
    applied: bool
    active_count: int
    clipped: bool
    pre_clip_norm: float
    post_clip_norm: float
    effective_lr: float
    loss_mse: float
    weights: tuple[float, ...]
    bias: float
