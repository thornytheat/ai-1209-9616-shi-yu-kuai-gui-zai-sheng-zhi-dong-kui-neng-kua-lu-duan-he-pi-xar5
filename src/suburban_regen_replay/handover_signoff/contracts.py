"""Contracts for shift-handover signable-scope adjudication."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SupplyZone:
    """A power supply zone settling independently at shift handover."""

    zone_id: str
    section_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the zone to a JSON-ready mapping."""
        return {"zone_id": self.zone_id, "section_ids": list(self.section_ids)}


@dataclass(frozen=True)
class SectionRoundStatus:
    """Latest posted evaluation-round status of one feeder section."""

    section_id: str
    round_id: str
    rule_epoch: int
    finalized: bool

    @property
    def version(self) -> str:
        """Return the comparable version tag of the posted section result."""
        return f"ep{int(self.rule_epoch)}:{self.round_id}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the section status to a JSON-ready mapping."""
        return {
            "section_id": self.section_id,
            "round_id": self.round_id,
            "rule_epoch": self.rule_epoch,
            "finalized": self.finalized,
            "version": self.version,
        }


@dataclass(frozen=True)
class ZoneSignoffDecision:
    """Adjudicated sign-off decision for one supply zone."""

    zone_id: str
    signable: bool
    reason: str
    closure_sections: tuple[str, ...]
    blocking_sections: tuple[str, ...]
    version: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the decision to a JSON-ready mapping."""
        return {
            "zone_id": self.zone_id,
            "signable": self.signable,
            "reason": self.reason,
            "closure_sections": list(self.closure_sections),
            "blocking_sections": list(self.blocking_sections),
            "version": self.version,
        }


@dataclass(frozen=True)
class SignoffScopeReport:
    """System-adjudicated scope of supply zones signable at shift handover."""

    target_round: str | None
    signable_zones: tuple[str, ...]
    deferred_zones: tuple[str, ...]
    decisions: tuple[ZoneSignoffDecision, ...]
    fully_signable: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-ready mapping."""
        return {
            "target_round": self.target_round,
            "signable_zones": list(self.signable_zones),
            "deferred_zones": list(self.deferred_zones),
            "fully_signable": self.fully_signable,
            "decisions": [decision.to_dict() for decision in self.decisions],
        }
