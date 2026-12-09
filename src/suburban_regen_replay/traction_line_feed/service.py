"""Substation telemetry intake, slot masking, causal fencing, and slicing."""

import math
from typing import Iterable, Sequence

from .contracts import (
    INACTIVE_STATUSES,
    MAX_VALID_MAGNITUDE,
    SENTINEL_THRESHOLD,
    BrakingPulse,
    IntakeAudit,
    MicroSliceEnvelope,
)


def canonical_pulse_key(pulse: BrakingPulse) -> tuple[int, str, str, str, int]:
    """Return canonical total-order sort key for a braking pulse."""
    return pulse.canonical_key()


def is_finite_pulse(pulse: BrakingPulse) -> bool:
    """Verify scalar telemetry and all absorber features are finite numbers."""
    scalars = (pulse.catenary_kv, pulse.regen_amps, pulse.dwell_sec, pulse.target_absorb_kwh)
    return all(math.isfinite(val) for val in scalars) and all(math.isfinite(v) for v in pulse.absorber_feats)


def _has_missing_sentinel(pulse: BrakingPulse) -> bool:
    """Detect sensor outage sentinel markers in voltage, current, or features."""
    if pulse.catenary_kv <= SENTINEL_THRESHOLD or pulse.regen_amps <= SENTINEL_THRESHOLD or pulse.dwell_sec < 0.0:
        return True
    if abs(pulse.target_absorb_kwh) >= MAX_VALID_MAGNITUDE:
        return True
    return any(feat <= SENTINEL_THRESHOLD or abs(feat) >= MAX_VALID_MAGNITUDE for feat in pulse.absorber_feats)


def classify_pulse_slot(pulse: BrakingPulse, expected_dim: int | None = None) -> str:
    """Classify a pulse into ACTIVE, COAST, PAD, or SENTINEL."""
    status = pulse.feed_status.upper()
    if status == "PAD":
        return "PAD"
    if not is_finite_pulse(pulse) or _has_missing_sentinel(pulse) or len(pulse.absorber_feats) == 0:
        return "SENTINEL"
    if expected_dim is not None and len(pulse.absorber_feats) != expected_dim:
        return "SENTINEL"
    if pulse.coast_flag or status == "COAST" or (pulse.regen_amps <= 0.0 and pulse.dwell_sec <= 0.0):
        return "COAST"
    if status in INACTIVE_STATUSES:
        return "SENTINEL"
    return "ACTIVE"


def is_active_pulse(pulse: BrakingPulse, expected_dim: int | None = None) -> bool:
    """Return True only if the pulse carries valid active braking contribution."""
    return classify_pulse_slot(pulse, expected_dim=expected_dim) == "ACTIVE"


def sanitize_pulse(pulse: BrakingPulse, expected_dim: int) -> BrakingPulse:
    """Normalize inactive slots so masked fields carry explicit zero placeholders."""
    slot_kind = classify_pulse_slot(pulse, expected_dim=expected_dim)
    if slot_kind == "ACTIVE":
        return pulse
    return BrakingPulse(
        substation_id=pulse.substation_id,
        section_id=pulse.section_id,
        train_run_id=pulse.train_run_id,
        slot_seq=pulse.slot_seq,
        interval_ts=pulse.interval_ts,
        catenary_kv=0.0,
        regen_amps=0.0,
        dwell_sec=0.0,
        coast_flag=True,
        absorber_feats=tuple(0.0 for _ in range(expected_dim)),
        target_absorb_kwh=0.0,
        feed_status=slot_kind,
    )


def build_padding_pulse(corridor_id: str, slot_idx: int, cutoff_ts: int, feature_dim: int) -> BrakingPulse:
    """Create a deterministic zero-contribution timetable padding pulse."""
    return BrakingPulse(
        substation_id=f"{corridor_id}_pad_sub",
        section_id="pad_section",
        train_run_id="pad_run",
        slot_seq=100000 + slot_idx,
        interval_ts=cutoff_ts,
        catenary_kv=0.0,
        regen_amps=0.0,
        dwell_sec=0.0,
        coast_flag=True,
        absorber_feats=tuple(0.0 for _ in range(feature_dim)),
        target_absorb_kwh=0.0,
        feed_status="PAD",
    )


def _infer_feature_dim(pulses: Sequence[BrakingPulse], explicit_dim: int | None) -> int:
    if explicit_dim is not None and explicit_dim > 0:
        return explicit_dim
    for pulse in pulses:
        if pulse.feed_status.upper() not in INACTIVE_STATUSES and len(pulse.absorber_feats) > 0:
            return len(pulse.absorber_feats)
    for pulse in pulses:
        if len(pulse.absorber_feats) > 0:
            return len(pulse.absorber_feats)
    return 0


def filter_causal_and_order(
    pulses: Iterable[BrakingPulse],
    corridor_id: str,
    rule_epoch: int,
    cutoff_ts: int,
    feature_dim: int | None = None,
) -> tuple[list[BrakingPulse], IntakeAudit]:
    """Enforce causal cutoff_ts fence, classify slots, and order canonically."""
    raw_list = list(pulses)
    inferred_dim = _infer_feature_dim(raw_list, feature_dim)
    valid_window: list[BrakingPulse] = []
    future_fenced = 0
    for pulse in raw_list:
        if int(pulse.interval_ts) > int(cutoff_ts):
            future_fenced += 1
        else:
            valid_window.append(pulse)
    valid_window.sort(key=canonical_pulse_key)

    sanitized: list[BrakingPulse] = []
    counts = {"ACTIVE": 0, "COAST": 0, "PAD": 0, "SENTINEL": 0}
    exp_dim = inferred_dim if inferred_dim > 0 else None
    for pulse in valid_window:
        kind = classify_pulse_slot(pulse, expected_dim=exp_dim)
        counts[kind] += 1
        sanitized.append(pulse if kind == "ACTIVE" else sanitize_pulse(pulse, inferred_dim))

    audit = IntakeAudit(
        corridor_id=corridor_id,
        rule_epoch=rule_epoch,
        cutoff_ts=cutoff_ts,
        total_raw=len(raw_list),
        active_kept=counts["ACTIVE"],
        coast_masked=counts["COAST"],
        sentinel_masked=counts["SENTINEL"],
        pad_masked=counts["PAD"],
        future_fenced=future_fenced,
        feature_dim=inferred_dim,
    )
    return sanitized, audit


def ingest_and_slice_corridor(
    pulses: Iterable[BrakingPulse],
    corridor_id: str,
    rule_epoch: int,
    cutoff_ts: int,
    batch_size: int = 8,
    feature_dim: int | None = None,
    pad_last_slice: bool = False,
) -> tuple[list[MicroSliceEnvelope], IntakeAudit]:
    """Filter causal window, sort canonically, and slice into micro-batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    ordered, audit = filter_causal_and_order(pulses, corridor_id, rule_epoch, cutoff_ts, feature_dim)
    if not ordered:
        return [], audit

    envelopes: list[MicroSliceEnvelope] = []
    for slice_idx, start in enumerate(range(0, len(ordered), batch_size)):
        chunk = list(ordered[start : start + batch_size])
        pad_added = 0
        if pad_last_slice and len(chunk) < batch_size and audit.feature_dim > 0:
            pad_added = batch_size - len(chunk)
            for offset in range(pad_added):
                chunk.append(build_padding_pulse(corridor_id, slice_idx * batch_size + offset, cutoff_ts, audit.feature_dim))
        active_in_chunk = sum(1 for item in chunk if item.feed_status == "ACTIVE")
        envelopes.append(
            MicroSliceEnvelope(
                slice_id=f"{corridor_id}:ep{rule_epoch}:s{slice_idx:04d}",
                corridor_id=corridor_id,
                rule_epoch=rule_epoch,
                cutoff_ts=cutoff_ts,
                pulses=tuple(chunk),
                active_count=active_in_chunk,
                masked_count=len(chunk) - active_in_chunk,
                future_rejected_count=audit.future_fenced if slice_idx == 0 else 0,
                padding_count=pad_added,
            )
        )
    return envelopes, audit


def partition_by_section(
    pulses: Iterable[BrakingPulse],
    corridor_id: str,
    rule_epoch: int,
    cutoff_ts: int,
    feature_dim: int | None = None,
) -> tuple[dict[str, list[BrakingPulse]], IntakeAudit]:
    """Group causally valid canonically ordered pulses by feeder section."""
    ordered, audit = filter_causal_and_order(pulses, corridor_id, rule_epoch, cutoff_ts, feature_dim)
    grouped: dict[str, list[BrakingPulse]] = {}
    for pulse in ordered:
        grouped.setdefault(pulse.section_id, []).append(pulse)
    return dict(sorted(grouped.items())), audit


def parse_pulse_payloads(raw_items: Sequence[dict]) -> list[BrakingPulse]:
    """Decode JSON pulse dictionaries into validated BrakingPulse instances."""
    return [BrakingPulse.from_dict(item) for item in raw_items]
