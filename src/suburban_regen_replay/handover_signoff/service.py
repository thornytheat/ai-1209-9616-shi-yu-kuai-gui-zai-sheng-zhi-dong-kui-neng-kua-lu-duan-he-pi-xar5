"""Deterministic signable-scope adjudication for shift handover.

Waiting for every supply zone before sign-off stalls zones that could settle
independently, while signing early can leave weight-sharing sections on
different versions. This module computes the exact signable scope: a zone is
signable only when every section in its weight-sharing closure is finalized
on one uniform version.
"""

from typing import Mapping, Sequence

from .contracts import SectionRoundStatus, SignoffScopeReport, SupplyZone, ZoneSignoffDecision


class _SectionUnionFind:
    """Union-find over feeder sections coupled by shared absorber weights."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, section: str) -> str:
        """Return the canonical representative for a section component."""
        root = self._parent.setdefault(section, section)
        if root != section:
            self._parent[section] = self.find(root)
        return self._parent[section]

    def union(self, left: str, right: str) -> None:
        """Couple two sections into one weight-sharing component."""
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if root_right < root_left:
            root_left, root_right = root_right, root_left
        self._parent[root_right] = root_left


def _build_weight_closure(
    zones: Sequence[SupplyZone],
    weight_sharing_groups: Sequence[Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    """Expand each zone's sections to the transitive weight-sharing closure."""
    union_find = _SectionUnionFind()
    for group in weight_sharing_groups:
        members = sorted({str(section) for section in group})
        for section in members:
            union_find.union(members[0], section)
    for zone in zones:
        for section in zone.section_ids:
            union_find.find(str(section))

    components: dict[str, list[str]] = {}
    for section in list(union_find._parent.keys()):
        components.setdefault(union_find.find(section), []).append(section)

    closure_by_zone: dict[str, tuple[str, ...]] = {}
    for zone in zones:
        closure: set[str] = set()
        for section in zone.section_ids:
            root = union_find.find(str(section))
            closure.update(components.get(root, [str(section)]))
        closure_by_zone[zone.zone_id] = tuple(sorted(closure))
    return closure_by_zone


def adjudicate_signable_scope(
    zones: Sequence[SupplyZone],
    weight_sharing_groups: Sequence[Sequence[str]],
    section_rounds: Mapping[str, SectionRoundStatus],
    target_round: str | None = None,
) -> SignoffScopeReport:
    """Adjudicate which supply zones may be signed off right now.

    A zone is signable iff every section in its weight-sharing closure has a
    finalized round and all finalized sections share one uniform version
    (matching `target_round` when provided). Zones are evaluated independently
    so ready zones are never blocked by unrelated incomplete zones.
    """
    ordered_zones = sorted(zones, key=lambda zone: zone.zone_id)
    closure_by_zone = _build_weight_closure(ordered_zones, weight_sharing_groups)
    status_by_section = {str(key): value for key, value in section_rounds.items()}

    decisions: list[ZoneSignoffDecision] = []
    for zone in ordered_zones:
        closure = closure_by_zone.get(zone.zone_id, ())
        if not closure:
            decisions.append(
                ZoneSignoffDecision(zone.zone_id, False, "empty_zone", (), (), None)
            )
            continue

        blocking: list[str] = []
        versions: set[str] = set()
        for section in closure:
            status = status_by_section.get(section)
            if status is None or not status.finalized:
                blocking.append(section)
                continue
            if target_round is not None and status.round_id != target_round:
                blocking.append(section)
                continue
            versions.add(status.version)

        if blocking:
            decisions.append(
                ZoneSignoffDecision(
                    zone.zone_id, False, "awaiting_sections", closure, tuple(blocking), None
                )
            )
            continue
        if len(versions) > 1:
            decisions.append(
                ZoneSignoffDecision(
                    zone.zone_id, False, "version_skew", closure, tuple(closure), None
                )
            )
            continue
        version = next(iter(versions)) if versions else None
        decisions.append(
            ZoneSignoffDecision(zone.zone_id, True, "signable", closure, (), version)
        )

    signable = tuple(decision.zone_id for decision in decisions if decision.signable)
    deferred = tuple(decision.zone_id for decision in decisions if not decision.signable)
    return SignoffScopeReport(
        target_round=target_round,
        signable_zones=signable,
        deferred_zones=deferred,
        decisions=tuple(decisions),
        fully_signable=not deferred,
    )
