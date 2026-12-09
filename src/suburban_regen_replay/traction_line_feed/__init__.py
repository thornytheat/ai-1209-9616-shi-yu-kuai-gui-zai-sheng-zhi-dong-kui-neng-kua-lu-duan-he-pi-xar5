"""Public interface for traction substation telemetry intake."""

from .contracts import (
    INACTIVE_STATUSES,
    MAX_VALID_MAGNITUDE,
    SENTINEL_THRESHOLD,
    VALID_STATUSES,
    BrakingPulse,
    IntakeAudit,
    MicroSliceEnvelope,
)
from .service import (
    build_padding_pulse,
    canonical_pulse_key,
    classify_pulse_slot,
    filter_causal_and_order,
    ingest_and_slice_corridor,
    is_active_pulse,
    is_finite_pulse,
    parse_pulse_payloads,
    partition_by_section,
    sanitize_pulse,
)

__all__ = [
    "BrakingPulse",
    "INACTIVE_STATUSES",
    "IntakeAudit",
    "MAX_VALID_MAGNITUDE",
    "MicroSliceEnvelope",
    "SENTINEL_THRESHOLD",
    "VALID_STATUSES",
    "build_padding_pulse",
    "canonical_pulse_key",
    "classify_pulse_slot",
    "filter_causal_and_order",
    "ingest_and_slice_corridor",
    "is_active_pulse",
    "is_finite_pulse",
    "parse_pulse_payloads",
    "partition_by_section",
    "sanitize_pulse",
]
