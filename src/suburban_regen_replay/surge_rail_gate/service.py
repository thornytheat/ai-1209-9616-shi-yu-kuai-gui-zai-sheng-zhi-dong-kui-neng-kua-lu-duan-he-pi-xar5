"""Pantograph bounce surge gate, stale rule epoch fence, and outlier attenuation."""

from typing import Sequence

from suburban_regen_replay.catenary_step_accum.contracts import AbsorberModelState
from suburban_regen_replay.coast_slot_mask.contracts import ScaledPulseVector
from suburban_regen_replay.coast_slot_mask.service import normalize_surge_distribution
from suburban_regen_replay.traction_line_feed.contracts import BrakingPulse

from .contracts import GateVerdict, SectionSurgeReport, SurgeGatePolicy


def detect_future_violations(raw_pulses: Sequence[BrakingPulse], cutoff_ts: int) -> int:
    """Count telemetry intervals exceeding the causal cutoff timestamp."""
    return sum(1 for item in raw_pulses if int(item.interval_ts) > int(cutoff_ts))


def check_epoch_alignment(
    incoming_epoch: int,
    policy: SurgeGatePolicy,
    model_state: AbsorberModelState | None = None,
) -> tuple[bool, str]:
    """Verify incoming shard and model state match the active policy rule_epoch."""
    if int(incoming_epoch) != int(policy.rule_epoch):
        return False, f"stale_rule_epoch: incoming={incoming_epoch} expected={policy.rule_epoch}"
    if model_state is not None and int(model_state.rule_epoch) != int(policy.rule_epoch):
        return False, f"model_epoch_mismatch: state={model_state.rule_epoch} expected={policy.rule_epoch}"
    return True, "aligned"


def _quarantine_verdict(policy: SurgeGatePolicy, reason: str, future_count: int = 0) -> GateVerdict:
    return GateVerdict(False, True, reason, policy.rule_epoch, policy.cutoff_ts, 0.0, 0, future_count, (), ())


def evaluate_surge_gate(
    raw_pulses: Sequence[BrakingPulse],
    scaled_pulses: Sequence[ScaledPulseVector],
    policy: SurgeGatePolicy,
    incoming_epoch: int,
    model_state: AbsorberModelState | None = None,
) -> GateVerdict:
    """Evaluate epoch alignment, causal window bounds, and pantograph arc outliers."""
    policy.validate()
    aligned, align_reason = check_epoch_alignment(incoming_epoch, policy, model_state=model_state)
    if not aligned:
        return _quarantine_verdict(policy, align_reason)

    future_count = detect_future_violations(raw_pulses, policy.cutoff_ts)
    if future_count > 0:
        return _quarantine_verdict(policy, f"future_interval_leakage: count={future_count}", future_count=future_count)

    for scaled in scaled_pulses:
        if scaled.rule_epoch != policy.rule_epoch:
            return _quarantine_verdict(policy, f"stale_scaled_pulse_epoch: {scaled.rule_epoch}")
        if scaled.is_active and scaled.interval_ts > policy.cutoff_ts:
            return _quarantine_verdict(policy, f"future_scaled_interval: ts={scaled.interval_ts}", future_count=1)

    active_scaled = [item for item in scaled_pulses if item.is_active]
    if not active_scaled:
        return GateVerdict(True, False, "all_slots_masked", policy.rule_epoch, policy.cutoff_ts, 0.0, 0, 0, (), ())

    raw_by_key = {item.canonical_key(): item for item in raw_pulses}
    by_section: dict[str, list[ScaledPulseVector]] = {}
    for item in active_scaled:
        by_section.setdefault(item.section_id, []).append(item)

    section_ids = sorted(by_section.keys())
    section_peaks, section_reports, total_outliers = [], [], 0
    for sec_id in section_ids:
        sec_items = by_section[sec_id]
        outliers, peak_score = 0, 0.0
        for item in sec_items:
            raw_item = raw_by_key.get(item.pulse_key)
            kv_dev = abs(raw_item.catenary_kv - policy.nominal_kv) if raw_item is not None else 0.0
            if item.surge_score > policy.max_surge_ratio or kv_dev > policy.max_kv_deviation:
                outliers += 1
            peak_score = max(peak_score, item.surge_score)
        total_outliers += outliers
        sec_atten = policy.outlier_attenuation if outliers > 0 else 1.0
        section_peaks.append(peak_score)
        section_reports.append(SectionSurgeReport(sec_id, len(sec_items), outliers, peak_score, sec_atten, False))

    paired_weights = tuple((sec_id, float(w)) for sec_id, w in zip(section_ids, normalize_surge_distribution(section_peaks)))
    if total_outliers == 0:
        overall_atten, reason = 1.0, "nominal_pass"
    else:
        overall_atten = max(policy.outlier_attenuation, 1.0 - (total_outliers / float(len(active_scaled))) * (1.0 - policy.outlier_attenuation))
        reason = f"surge_attenuated: outliers={total_outliers}"

    return GateVerdict(
        True, False, reason, policy.rule_epoch, policy.cutoff_ts,
        overall_atten, total_outliers, 0, paired_weights, tuple(section_reports),
    )


def apply_surge_attenuation(
    scaled_pulses: Sequence[ScaledPulseVector],
    policy: SurgeGatePolicy,
    verdict: GateVerdict,
) -> list[ScaledPulseVector]:
    """Attenuate individual pantograph bounce outliers deterministically across splits."""
    policy.validate()
    if not verdict.accepted or verdict.quarantined:
        return [
            ScaledPulseVector(
                item.pulse_key, item.substation_id, item.section_id, item.interval_ts, item.rule_epoch,
                tuple(0.0 for _ in item.features), 0.0, 0.0, 0.0, False,
            )
            for item in scaled_pulses
        ]

    adjusted: list[ScaledPulseVector] = []
    for item in scaled_pulses:
        if not item.is_active:
            adjusted.append(item)
            continue
        next_weight = item.trust_weight * policy.outlier_attenuation if item.surge_score > policy.max_surge_ratio else item.trust_weight
        adjusted.append(
            ScaledPulseVector(
                item.pulse_key, item.substation_id, item.section_id, item.interval_ts, item.rule_epoch,
                item.features, item.target_absorb_kwh, next_weight, item.surge_score, True,
            )
        )
    return adjusted


def summarize_gate_verdict(verdict: GateVerdict) -> dict[str, object]:
    """Produce a compact diagnostic summary dictionary for a GateVerdict."""
    quarantined_sections = [r.section_id for r in verdict.section_reports if r.quarantined]
    outlier_sections = [r.section_id for r in verdict.section_reports if r.outlier_count > 0]
    total_active = sum(r.active_count for r in verdict.section_reports)
    return {
        "accepted": verdict.accepted,
        "quarantined": verdict.quarantined,
        "reason": verdict.reason,
        "rule_epoch": verdict.rule_epoch,
        "cutoff_ts": verdict.cutoff_ts,
        "active_count": total_active,
        "outlier_count": verdict.outlier_count,
        "attenuation_factor": verdict.attenuation_factor,
        "future_violation_count": verdict.future_violation_count,
        "outlier_sections": outlier_sections,
        "quarantined_sections": quarantined_sections,
        "section_weights": dict(verdict.normalized_section_weights),
    }


def filter_quarantined_sections(
    scaled_pulses: Sequence[ScaledPulseVector],
    verdict: GateVerdict,
) -> list[ScaledPulseVector]:
    """Drop pulses belonging to any quarantined section from downstream accumulation."""
    if not verdict.accepted or verdict.quarantined:
        return []
    quarantined_ids = {r.section_id for r in verdict.section_reports if r.quarantined}
    if not quarantined_ids:
        return list(scaled_pulses)
    return [item for item in scaled_pulses if item.section_id not in quarantined_ids]

