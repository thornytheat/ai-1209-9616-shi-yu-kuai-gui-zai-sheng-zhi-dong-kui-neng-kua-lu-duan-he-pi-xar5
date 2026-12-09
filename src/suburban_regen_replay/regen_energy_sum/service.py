"""Fixed-memory exact reduction across rail sections and arbitrary batch splits."""

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from suburban_regen_replay.coast_slot_mask.contracts import ScaledPulseVector

from .contracts import ReductionParitySummary, SectionEnergyShard

_REDUCTION_PRECISION = 80


def _to_dec(value: float) -> Decimal:
    if not math.isfinite(value):
        return Decimal(0)
    return Decimal.from_float(value)


class SectionEnergyReducer:
    """Streaming O(D) high-precision energy and gradient reducer."""

    def __init__(self, rule_epoch: int, feature_dim: int) -> None:
        if rule_epoch < 1:
            raise ValueError("rule_epoch must be >= 1")
        if feature_dim < 0:
            raise ValueError("feature_dim must be non-negative")
        self.rule_epoch = rule_epoch
        self.feature_dim = feature_dim
        self.active_count = 0
        self.masked_count = 0
        self._energy_sum = Decimal(0)
        self._weight_sum = Decimal(0)
        self._loss_sum = Decimal(0)
        self._bias_grad_sum = Decimal(0)
        self._grad_sums = [Decimal(0) for _ in range(feature_dim)]

    def reset(self, new_rule_epoch: int | None = None) -> None:
        """Clear all accumulated registers, optionally advancing rule epoch."""
        if new_rule_epoch is not None:
            if new_rule_epoch < 1:
                raise ValueError("new_rule_epoch must be >= 1")
            self.rule_epoch = new_rule_epoch
        self.active_count = 0
        self.masked_count = 0
        self._energy_sum = Decimal(0)
        self._weight_sum = Decimal(0)
        self._loss_sum = Decimal(0)
        self._bias_grad_sum = Decimal(0)
        self._grad_sums = [Decimal(0) for _ in range(self.feature_dim)]

    def add_scaled_pulse(
        self,
        pulse: ScaledPulseVector,
        grad_vec: Sequence[float] | None = None,
        bias_grad: float = 0.0,
        sample_loss: float = 0.0,
    ) -> None:
        """Accumulate a single scaled pulse; masked slots contribute strictly zero."""
        if pulse.rule_epoch != self.rule_epoch:
            raise ValueError(
                f"Pulse epoch {pulse.rule_epoch} mismatches reducer epoch {self.rule_epoch}"
            )
        if not pulse.is_active or pulse.trust_weight <= 0.0:
            self.masked_count += 1
            return
        if len(pulse.features) != self.feature_dim:
            raise ValueError("Feature dimension mismatch in pulse")
        if grad_vec is not None and len(grad_vec) != self.feature_dim:
            raise ValueError("Gradient vector dimension mismatch")

        self.active_count += 1
        with localcontext() as ctx:
            ctx.prec = _REDUCTION_PRECISION
            self._energy_sum += _to_dec(pulse.target_absorb_kwh)
            self._weight_sum += _to_dec(pulse.trust_weight)
            self._loss_sum += _to_dec(sample_loss)
            self._bias_grad_sum += _to_dec(bias_grad)
            if grad_vec is not None:
                for idx in range(self.feature_dim):
                    self._grad_sums[idx] += _to_dec(grad_vec[idx])

    def add_energy_only(self, pulses: Iterable[ScaledPulseVector]) -> None:
        """Accumulate net energy and trust weights for a collection of scaled pulses."""
        for pulse in pulses:
            self.add_scaled_pulse(pulse)

    def merge_shard(self, shard: SectionEnergyShard) -> None:
        """Merge a pre-reduced shard into this corridor register."""
        if shard.rule_epoch != self.rule_epoch:
            raise ValueError(
                f"Shard epoch {shard.rule_epoch} mismatches reducer epoch {self.rule_epoch}"
            )
        if shard.feature_dim != self.feature_dim:
            raise ValueError("Shard feature dimension mismatch")
        self.active_count += shard.active_count
        self.masked_count += shard.masked_count
        with localcontext() as ctx:
            ctx.prec = _REDUCTION_PRECISION
            self._energy_sum += Decimal(shard.energy_sum_dec)
            self._weight_sum += Decimal(shard.weight_sum_dec)
            self._loss_sum += Decimal(shard.loss_sum_dec)
            self._bias_grad_sum += Decimal(shard.bias_grad_dec)
            for idx in range(self.feature_dim):
                self._grad_sums[idx] += Decimal(shard.grad_sums_dec[idx])

    def retract_shard(self, shard: SectionEnergyShard) -> None:
        """Retract a previously committed shard cleanly from corridor totals."""
        if shard.rule_epoch != self.rule_epoch:
            raise ValueError(
                f"Cannot retract shard from epoch {shard.rule_epoch} under {self.rule_epoch}"
            )
        if shard.feature_dim != self.feature_dim:
            raise ValueError("Shard feature dimension mismatch during retraction")
        self.active_count = max(0, self.active_count - shard.active_count)
        self.masked_count = max(0, self.masked_count - shard.masked_count)
        with localcontext() as ctx:
            ctx.prec = _REDUCTION_PRECISION
            self._energy_sum -= Decimal(shard.energy_sum_dec)
            self._weight_sum -= Decimal(shard.weight_sum_dec)
            self._loss_sum -= Decimal(shard.loss_sum_dec)
            self._bias_grad_sum -= Decimal(shard.bias_grad_dec)
            for idx in range(self.feature_dim):
                self._grad_sums[idx] -= Decimal(shard.grad_sums_dec[idx])

    def snapshot(self, shard_id: str, section_id: str = "corridor") -> SectionEnergyShard:
        """Export current fixed-precision accumulator state as an immutable shard."""
        with localcontext() as ctx:
            ctx.prec = _REDUCTION_PRECISION
            return SectionEnergyShard(
                shard_id=shard_id,
                section_id=section_id,
                rule_epoch=self.rule_epoch,
                feature_dim=self.feature_dim,
                active_count=self.active_count,
                masked_count=self.masked_count,
                energy_sum_dec=str(self._energy_sum),
                weight_sum_dec=str(self._weight_sum),
                loss_sum_dec=str(self._loss_sum),
                bias_grad_dec=str(self._bias_grad_sum),
                grad_sums_dec=tuple(str(val) for val in self._grad_sums),
            )


def reduce_section_shards(
    shards: Sequence[SectionEnergyShard],
    rule_epoch: int,
    feature_dim: int,
    target_shard_id: str = "reduced_corridor",
) -> SectionEnergyShard:
    """Deterministically merge section shards via balanced pairwise tree reduction."""
    if not shards:
        return SectionEnergyReducer(rule_epoch=rule_epoch, feature_dim=feature_dim).snapshot(
            shard_id=target_shard_id
        )
    ordered = sorted(shards, key=lambda item: (item.section_id, item.shard_id))
    layer = list(ordered)
    step = 0
    while len(layer) > 1:
        next_layer: list[SectionEnergyShard] = []
        for idx in range(0, len(layer), 2):
            if idx + 1 >= len(layer):
                next_layer.append(layer[idx])
                continue
            reducer = SectionEnergyReducer(rule_epoch=rule_epoch, feature_dim=feature_dim)
            reducer.merge_shard(layer[idx])
            reducer.merge_shard(layer[idx + 1])
            next_layer.append(
                reducer.snapshot(
                    shard_id=f"{target_shard_id}_L{step}_{idx // 2}",
                    section_id="corridor",
                )
            )
        layer = next_layer
        step += 1

    final_reducer = SectionEnergyReducer(rule_epoch=rule_epoch, feature_dim=feature_dim)
    final_reducer.merge_shard(layer[0])
    return final_reducer.snapshot(shard_id=target_shard_id, section_id="corridor")


def compare_reduction_shards(
    left: SectionEnergyShard,
    right: SectionEnergyShard,
    left_label: str = "left",
    right_label: str = "right",
    tol: float = 0.0,
) -> ReductionParitySummary:
    """Compare two reduction shards across energy, weight, and gradient outputs."""
    energy_diff = abs(left.net_energy_kwh - right.net_energy_kwh)
    weight_diff = abs(left.total_trust_weight - right.total_trust_weight)
    bias_diff = abs(left.bias_grad - right.bias_grad)
    grad_diffs = [abs(a - b) for a, b in zip(left.grad_sums, right.grad_sums)]
    max_grad_diff = max(grad_diffs) if grad_diffs else 0.0
    exact_match = (
        energy_diff <= tol
        and weight_diff <= tol
        and bias_diff <= tol
        and max_grad_diff <= tol
        and left.active_count == right.active_count
    )
    return ReductionParitySummary(
        left_label=left_label,
        right_label=right_label,
        energy_diff=energy_diff,
        weight_diff=weight_diff,
        max_grad_diff=max_grad_diff,
        bias_grad_diff=bias_diff,
        exact_match=exact_match,
    )
