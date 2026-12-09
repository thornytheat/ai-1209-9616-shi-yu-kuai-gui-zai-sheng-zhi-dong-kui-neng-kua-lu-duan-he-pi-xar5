"""Shifted feature moments, zero-contribution masking, and bounded surge weights."""

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from suburban_regen_replay.traction_line_feed.contracts import BrakingPulse
from suburban_regen_replay.traction_line_feed.service import canonical_pulse_key, is_active_pulse

from .contracts import CatenaryMoments, ScaledPulseVector, TractionScaleRule

_MOMENT_PRECISION = 50


def stabilized_sigmoid(raw_score: float) -> float:
    """Evaluate logistic curve safely across extreme positive or negative inputs."""
    if not math.isfinite(raw_score):
        return 0.5
    if raw_score >= 0.0:
        return 1.0 if raw_score > 700.0 else 1.0 / (1.0 + math.exp(-raw_score))
    return 0.0 if raw_score < -700.0 else math.exp(raw_score) / (1.0 + math.exp(raw_score))


def normalize_surge_distribution(scores: Sequence[float]) -> tuple[float, ...]:
    """Compute overflow- and underflow-safe exponential weights across scores."""
    if not scores:
        return ()
    finite_scores = [s if math.isfinite(s) else 0.0 for s in scores]
    peak = max(finite_scores)
    shifted_exps = [0.0 if (s - peak) < -700.0 else math.exp(s - peak) for s in finite_scores]
    denom = math.fsum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(finite_scores))
        return tuple(uniform for _ in finite_scores)
    return tuple(val / denom for val in shifted_exps)


def compute_pulse_surge_score(pulse: BrakingPulse, rule: TractionScaleRule) -> float:
    """Compute dimensionless catenary voltage-current surge score for a pulse."""
    kv_dev = abs(pulse.catenary_kv - rule.nominal_kv) / max(rule.nominal_kv, 1e-6)
    amp_term = min(abs(pulse.regen_amps) / 400.0, 1e6)
    return (kv_dev * (1.0 + amp_term)) / max(rule.surge_temp, 1e-6)


def compute_pulse_trust_weight(pulse: BrakingPulse, rule: TractionScaleRule) -> float:
    """Compute order-independent bounded trust weight in [0.25, 1.0] for active pulse."""
    return 0.25 + 0.75 * stabilized_sigmoid(2.5 - compute_pulse_surge_score(pulse, rule))


def _empty_moments(rule_epoch: int, feature_dim: int, masked_count: int) -> CatenaryMoments:
    zeros = tuple(0.0 for _ in range(feature_dim))
    ones = tuple(1.0 for _ in range(feature_dim))
    zero_dec = tuple("0" for _ in range(feature_dim))
    one_dec = tuple("1" for _ in range(feature_dim))
    return CatenaryMoments(
        rule_epoch=rule_epoch, feature_dim=feature_dim, active_count=0, masked_count=masked_count,
        anchor_vec=zeros, mean_vec=zeros, var_vec=zeros, std_vec=ones,
        zero_var_dims=tuple(range(feature_dim)), mean_dec=zero_dec, var_dec=zero_dec, std_dec=one_dec,
    )


def fit_catenary_moments(
    pulses: Iterable[BrakingPulse],
    rule: TractionScaleRule,
    feature_dim: int | None = None,
) -> CatenaryMoments:
    """Estimate shifted moments solely over active pulses, guarding large offsets."""
    rule.validate()
    pulse_list = sorted(pulses, key=canonical_pulse_key)
    inferred_dim = feature_dim
    if inferred_dim is None:
        inferred_dim = next((len(p.absorber_feats) for p in pulse_list if len(p.absorber_feats) > 0), 0)
    if not inferred_dim or inferred_dim <= 0:
        return _empty_moments(rule.rule_epoch, 0, len(pulse_list))

    active_items = [item for item in pulse_list if is_active_pulse(item, expected_dim=inferred_dim)]
    masked_count = len(pulse_list) - len(active_items)
    if not active_items:
        return _empty_moments(rule.rule_epoch, inferred_dim, masked_count)

    anchor = active_items[0].absorber_feats
    n_dec = Decimal(len(active_items))
    floor_sq = Decimal.from_float(rule.min_std_floor) ** 2

    with localcontext() as ctx:
        ctx.prec = _MOMENT_PRECISION
        anchor_dec = [Decimal.from_float(v) for v in anchor]
        sum_dx = [Decimal(0) for _ in range(inferred_dim)]
        sum_dx2 = [Decimal(0) for _ in range(inferred_dim)]
        for item in active_items:
            for idx, val in enumerate(item.absorber_feats):
                dx = Decimal.from_float(val) - anchor_dec[idx]
                sum_dx[idx] += dx
                sum_dx2[idx] += dx * dx

        mean_vals, var_vals, std_vals, zero_dims = [], [], [], []
        mean_decs, var_decs, std_decs = [], [], []
        for idx in range(inferred_dim):
            mean_dx = sum_dx[idx] / n_dec
            mean_exact = anchor_dec[idx] + mean_dx
            mean_vals.append(float(mean_exact))
            mean_decs.append(str(mean_exact))
            var_exact = max(Decimal(0), (sum_dx2[idx] / n_dec) - (mean_dx * mean_dx))
            if var_exact <= floor_sq:
                var_vals.append(0.0)
                std_vals.append(1.0)
                var_decs.append("0")
                std_decs.append("1")
                zero_dims.append(idx)
            else:
                std_exact = var_exact.sqrt()
                std_float = float(std_exact)
                if not math.isfinite(std_float) or std_float <= rule.min_std_floor:
                    var_vals.append(0.0)
                    std_vals.append(1.0)
                    var_decs.append("0")
                    std_decs.append("1")
                    zero_dims.append(idx)
                else:
                    var_vals.append(float(var_exact))
                    std_vals.append(std_float)
                    var_decs.append(str(var_exact))
                    std_decs.append(str(std_exact))

    return CatenaryMoments(
        rule_epoch=rule.rule_epoch, feature_dim=inferred_dim, active_count=len(active_items),
        masked_count=masked_count, anchor_vec=tuple(float(v) for v in anchor),
        mean_vec=tuple(mean_vals), var_vec=tuple(var_vals), std_vec=tuple(std_vals),
        zero_var_dims=tuple(zero_dims), mean_dec=tuple(mean_decs),
        var_dec=tuple(var_decs), std_dec=tuple(std_decs),
    )


def merge_catenary_moments(
    left: CatenaryMoments,
    right: CatenaryMoments,
    min_std_floor: float = 1e-6,
) -> CatenaryMoments:
    """Combine two section moment summaries accurately without storing samples."""
    if left.rule_epoch != right.rule_epoch:
        raise ValueError("Cannot merge moments across different rule epochs")
    if left.active_count == 0:
        return CatenaryMoments(
            rule_epoch=right.rule_epoch, feature_dim=right.feature_dim, active_count=right.active_count,
            masked_count=left.masked_count + right.masked_count, anchor_vec=right.anchor_vec,
            mean_vec=right.mean_vec, var_vec=right.var_vec, std_vec=right.std_vec, zero_var_dims=right.zero_var_dims,
            mean_dec=right.mean_dec, var_dec=right.var_dec, std_dec=right.std_dec,
        )
    if right.active_count == 0:
        return CatenaryMoments(
            rule_epoch=left.rule_epoch, feature_dim=left.feature_dim, active_count=left.active_count,
            masked_count=left.masked_count + right.masked_count, anchor_vec=left.anchor_vec,
            mean_vec=left.mean_vec, var_vec=left.var_vec, std_vec=left.std_vec, zero_var_dims=left.zero_var_dims,
            mean_dec=left.mean_dec, var_dec=left.var_dec, std_dec=left.std_dec,
        )
    if left.feature_dim != right.feature_dim:
        raise ValueError("Feature dimension mismatch during moment merge")

    dim = left.feature_dim
    n_a, n_b = Decimal(left.active_count), Decimal(right.active_count)
    n_tot = n_a + n_b
    floor_sq = Decimal.from_float(min_std_floor) ** 2
    mean_vals, var_vals, std_vals, zero_dims = [], [], [], []
    mean_decs, var_decs, std_decs = [], [], []

    with localcontext() as ctx:
        ctx.prec = _MOMENT_PRECISION
        for idx in range(dim):
            mu_a = Decimal(left.mean_dec[idx]) if left.mean_dec else Decimal.from_float(left.mean_vec[idx])
            mu_b = Decimal(right.mean_dec[idx]) if right.mean_dec else Decimal.from_float(right.mean_vec[idx])
            va = Decimal(left.var_dec[idx]) if left.var_dec else Decimal.from_float(left.var_vec[idx])
            vb = Decimal(right.var_dec[idx]) if right.var_dec else Decimal.from_float(right.var_vec[idx])
            delta = mu_b - mu_a
            mu_ab = mu_a + delta * (n_b / n_tot)
            mean_vals.append(float(mu_ab))
            mean_decs.append(str(mu_ab))
            m2 = n_a * va + n_b * vb + (delta * delta) * (n_a * n_b / n_tot)
            var_ab = max(Decimal(0), m2 / n_tot)
            if var_ab <= floor_sq:
                var_vals.append(0.0)
                std_vals.append(1.0)
                var_decs.append("0")
                std_decs.append("1")
                zero_dims.append(idx)
            else:
                std_ab = var_ab.sqrt()
                var_vals.append(float(var_ab))
                std_vals.append(float(std_ab))
                var_decs.append(str(var_ab))
                std_decs.append(str(std_ab))

    return CatenaryMoments(
        rule_epoch=left.rule_epoch, feature_dim=dim, active_count=left.active_count + right.active_count,
        masked_count=left.masked_count + right.masked_count, anchor_vec=left.anchor_vec,
        mean_vec=tuple(mean_vals), var_vec=tuple(var_vals), std_vec=tuple(std_vals),
        zero_var_dims=tuple(zero_dims), mean_dec=tuple(mean_decs),
        var_dec=tuple(var_decs), std_dec=tuple(std_decs),
    )


def scale_pulse_batch(
    pulses: Iterable[BrakingPulse],
    moments: CatenaryMoments,
    rule: TractionScaleRule,
) -> list[ScaledPulseVector]:
    """Scale pulses using active moments while zeroing all masked coast/pad slots."""
    rule.validate()
    if moments.rule_epoch != rule.rule_epoch:
        raise ValueError("Scale rule epoch does not match moments rule epoch")

    dim = moments.feature_dim
    zero_vec = tuple(0.0 for _ in range(dim))
    zero_var_set = set(moments.zero_var_dims)
    scaled_out: list[ScaledPulseVector] = []

    with localcontext() as ctx:
        ctx.prec = _MOMENT_PRECISION
        mean_decs = [
            Decimal(moments.mean_dec[i]) if moments.mean_dec else Decimal.from_float(moments.mean_vec[i])
            for i in range(dim)
        ]
        std_decs = [
            Decimal(moments.std_dec[i]) if moments.std_dec else Decimal.from_float(moments.std_vec[i])
            for i in range(dim)
        ]

        for pulse in sorted(pulses, key=canonical_pulse_key):
            key = canonical_pulse_key(pulse)
            if not is_active_pulse(pulse, expected_dim=dim if dim > 0 else None):
                scaled_out.append(
                    ScaledPulseVector(
                        pulse_key=key, substation_id=pulse.substation_id, section_id=pulse.section_id,
                        interval_ts=pulse.interval_ts, rule_epoch=rule.rule_epoch, features=zero_vec,
                        target_absorb_kwh=0.0, trust_weight=0.0, surge_score=0.0, is_active=False,
                    )
                )
                continue

            norm_feats: list[float] = []
            for idx in range(dim):
                if idx in zero_var_set:
                    norm_feats.append(0.0)
                    continue
                z_val = float((Decimal.from_float(pulse.absorber_feats[idx]) - mean_decs[idx]) / std_decs[idx])
                norm_feats.append(max(-rule.clamp_sigma, min(rule.clamp_sigma, z_val)))

            scaled_out.append(
                ScaledPulseVector(
                    pulse_key=key, substation_id=pulse.substation_id, section_id=pulse.section_id,
                    interval_ts=pulse.interval_ts, rule_epoch=rule.rule_epoch, features=tuple(norm_feats),
                    target_absorb_kwh=pulse.target_absorb_kwh,
                    trust_weight=compute_pulse_trust_weight(pulse, rule),
                    surge_score=compute_pulse_surge_score(pulse, rule),
                    is_active=True,
                )
            )
    return scaled_out
