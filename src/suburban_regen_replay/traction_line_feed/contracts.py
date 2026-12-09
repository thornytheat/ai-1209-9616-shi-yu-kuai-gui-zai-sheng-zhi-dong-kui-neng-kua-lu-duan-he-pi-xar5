"""Contracts for suburban rail traction substation telemetry intake."""

from dataclasses import dataclass
from typing import Any

SENTINEL_THRESHOLD = -999.0
MAX_VALID_MAGNITUDE = 1e15
INACTIVE_STATUSES = frozenset({"COAST", "PAD", "SENTINEL", "OFFLINE"})
VALID_STATUSES = frozenset({"ACTIVE", "COAST", "PAD", "SENTINEL", "OFFLINE"})


@dataclass(frozen=True)
class BrakingPulse:
    """Single timetable regenerative braking observation from a traction section."""

    substation_id: str
    section_id: str
    train_run_id: str
    slot_seq: int
    interval_ts: int
    catenary_kv: float
    regen_amps: float
    dwell_sec: float
    coast_flag: bool
    absorber_feats: tuple[float, ...]
    target_absorb_kwh: float
    feed_status: str = "ACTIVE"

    def canonical_key(self) -> tuple[int, str, str, str, int]:
        """Return stable total-order key independent of arrival permutation."""
        return (int(self.interval_ts), self.substation_id, self.section_id, self.train_run_id, int(self.slot_seq))

    def to_dict(self) -> dict[str, Any]:
        """Serialize braking pulse to JSON-compatible dictionary."""
        return {
            "substation_id": self.substation_id,
            "section_id": self.section_id,
            "train_run_id": self.train_run_id,
            "slot_seq": self.slot_seq,
            "interval_ts": self.interval_ts,
            "catenary_kv": self.catenary_kv,
            "regen_amps": self.regen_amps,
            "dwell_sec": self.dwell_sec,
            "coast_flag": self.coast_flag,
            "absorber_feats": list(self.absorber_feats),
            "target_absorb_kwh": self.target_absorb_kwh,
            "feed_status": self.feed_status,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BrakingPulse":
        """Construct a BrakingPulse from a mapping payload."""
        feats = tuple(float(v) for v in payload.get("absorber_feats", ()))
        status = str(payload.get("feed_status", "ACTIVE")).upper()
        if status not in VALID_STATUSES:
            status = "SENTINEL"
        return cls(
            substation_id=str(payload["substation_id"]),
            section_id=str(payload["section_id"]),
            train_run_id=str(payload["train_run_id"]),
            slot_seq=int(payload["slot_seq"]),
            interval_ts=int(payload["interval_ts"]),
            catenary_kv=float(payload["catenary_kv"]),
            regen_amps=float(payload["regen_amps"]),
            dwell_sec=float(payload.get("dwell_sec", 0.0)),
            coast_flag=bool(payload.get("coast_flag", False)),
            absorber_feats=feats,
            target_absorb_kwh=float(payload["target_absorb_kwh"]),
            feed_status=status,
        )


@dataclass(frozen=True)
class MicroSliceEnvelope:
    """Deterministic micro-batch slice bound to a rule epoch and causal cutoff."""

    slice_id: str
    corridor_id: str
    rule_epoch: int
    cutoff_ts: int
    pulses: tuple[BrakingPulse, ...]
    active_count: int
    masked_count: int
    future_rejected_count: int
    padding_count: int


@dataclass(frozen=True)
class IntakeAudit:
    """Summary counters produced during corridor telemetry intake."""

    corridor_id: str
    rule_epoch: int
    cutoff_ts: int
    total_raw: int
    active_kept: int
    coast_masked: int
    sentinel_masked: int
    pad_masked: int
    future_fenced: int
    feature_dim: int
