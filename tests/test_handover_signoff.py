"""Unit tests for shift-handover signable-scope adjudication."""

import random
import unittest

from suburban_regen_replay.coordinator import CorridorReplayCoordinator
from suburban_regen_replay.handover_signoff import (
    SectionRoundStatus,
    SupplyZone,
    adjudicate_signable_scope,
)
from suburban_regen_replay.http_api import dispatch_request
from suburban_regen_replay.regen_replay_bench.service import generate_synthetic_corridor_pulses

_CUTOFF = 1700001000


def _zones() -> list[SupplyZone]:
    return [
        SupplyZone("zone_east", ("sec_a", "sec_b")),
        SupplyZone("zone_west", ("sec_c",)),
        SupplyZone("zone_north", ("sec_d", "sec_e")),
    ]


def _status(finalized: bool, round_id: str = "r9", epoch: int = 1) -> dict[str, SectionRoundStatus]:
    return {
        "sec_a": SectionRoundStatus("sec_a", round_id, epoch, finalized),
        "sec_b": SectionRoundStatus("sec_b", round_id, epoch, finalized),
        "sec_c": SectionRoundStatus("sec_c", round_id, epoch, finalized),
        "sec_d": SectionRoundStatus("sec_d", round_id, epoch, finalized),
        "sec_e": SectionRoundStatus("sec_e", round_id, epoch, finalized),
    }


class TestHandoverSignoff(unittest.TestCase):
    """Verify the system-adjudicated signable scope at shift handover."""

    def test_independent_zones_all_signable(self) -> None:
        report = adjudicate_signable_scope(_zones(), [], _status(True), target_round="r9")
        self.assertTrue(report.fully_signable)
        self.assertEqual(report.signable_zones, ("zone_east", "zone_north", "zone_west"))
        self.assertEqual(report.deferred_zones, ())
        for decision in report.decisions:
            self.assertEqual(decision.version, "ep1:r9")

    def test_pending_section_defers_only_its_zone(self) -> None:
        status = _status(True)
        status["sec_d"] = SectionRoundStatus("sec_d", "r9", 1, False)
        report = adjudicate_signable_scope(_zones(), [], status, target_round="r9")
        self.assertEqual(report.signable_zones, ("zone_east", "zone_west"))
        self.assertEqual(report.deferred_zones, ("zone_north",))
        north = next(d for d in report.decisions if d.zone_id == "zone_north")
        self.assertEqual(north.reason, "awaiting_sections")
        self.assertEqual(north.blocking_sections, ("sec_d",))

    def test_shared_weight_closure_defers_coupled_zones(self) -> None:
        status = _status(True)
        status["sec_c"] = SectionRoundStatus("sec_c", "r9", 1, False)
        groups = [("sec_b", "sec_c")]
        report = adjudicate_signable_scope(_zones(), groups, status, target_round="r9")
        # sec_b shares weights with sec_c, so zone_east is coupled to zone_west.
        self.assertEqual(report.signable_zones, ("zone_north",))
        self.assertEqual(set(report.deferred_zones), {"zone_east", "zone_west"})
        east = next(d for d in report.decisions if d.zone_id == "zone_east")
        self.assertEqual(east.blocking_sections, ("sec_c",))
        self.assertEqual(east.closure_sections, ("sec_a", "sec_b", "sec_c"))

    def test_version_skew_defers_shared_sections(self) -> None:
        status = _status(True)
        status["sec_c"] = SectionRoundStatus("sec_c", "r8", 1, True)
        groups = [("sec_b", "sec_c")]
        report = adjudicate_signable_scope(_zones(), groups, status)
        self.assertEqual(report.signable_zones, ("zone_north",))
        east = next(d for d in report.decisions if d.zone_id == "zone_east")
        west = next(d for d in report.decisions if d.zone_id == "zone_west")
        self.assertEqual(east.reason, "version_skew")
        self.assertEqual(west.reason, "version_skew")

    def test_target_round_mismatch_defers(self) -> None:
        status = _status(True, round_id="r8")
        report = adjudicate_signable_scope(_zones(), [], status, target_round="r9")
        self.assertEqual(report.signable_zones, ())
        self.assertEqual(len(report.deferred_zones), 3)

    def test_adjudication_deterministic_under_permutation(self) -> None:
        status = _status(True)
        status["sec_e"] = SectionRoundStatus("sec_e", "r9", 1, False)
        groups = [("sec_b", "sec_c")]
        baseline = adjudicate_signable_scope(_zones(), groups, status, target_round="r9")
        for seed in range(5):
            zones = list(_zones())
            random.Random(seed).shuffle(zones)
            shuffled_groups = [tuple(reversed(g)) for g in groups]
            shuffled_status = dict(reversed(list(status.items())))
            report = adjudicate_signable_scope(zones, shuffled_groups, shuffled_status, target_round="r9")
            self.assertEqual(report, baseline)

    def test_coordinator_adjudicates_from_finalized_rounds(self) -> None:
        coord = CorridorReplayCoordinator(":memory:")
        try:
            coord.ensure_corridor("corr", feature_dim=4)
            pulses = generate_synthetic_corridor_pulses(12, 4, seed=5, cutoff_ts=_CUTOFF)
            result = coord.submit_eval_batch(
                "corr", "r9", "b0", pulses, "k0", 1, _CUTOFF, expected_batches=1
            )
            self.assertTrue(result["finalized"])
            sections = result["sections"]
            self.assertTrue(sections)

            zones = [
                SupplyZone("zone_done", tuple(sections)),
                SupplyZone("zone_waiting", ("sec_missing",)),
            ]
            scope = coord.adjudicate_handover_scope(
                zones=zones,
                weight_sharing_groups=[],
                corridor_round_refs=[("corr", "r9")],
                target_round="r9",
            )
            self.assertEqual(scope["signable_zones"], ["zone_done"])
            self.assertEqual(scope["deferred_zones"], ["zone_waiting"])
        finally:
            coord.close()

    def test_http_signoff_scope_endpoint(self) -> None:
        coord = CorridorReplayCoordinator(":memory:")
        try:
            status, body = dispatch_request(
                coord, "POST", "/api/v1/handover/signoff-scope",
                body={
                    "zones": [
                        {"zone_id": "zone_east", "section_ids": ["sec_a", "sec_b"]},
                        {"zone_id": "zone_west", "section_ids": ["sec_c"]},
                    ],
                    "weight_sharing_groups": [["sec_b", "sec_c"]],
                    "section_rounds": [
                        {"section_id": "sec_a", "round_id": "r9", "rule_epoch": 1, "finalized": True},
                        {"section_id": "sec_b", "round_id": "r9", "rule_epoch": 1, "finalized": True},
                        {"section_id": "sec_c", "round_id": "r9", "rule_epoch": 1, "finalized": False},
                    ],
                    "target_round": "r9",
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(body["signable_zones"], [])
            self.assertEqual(set(body["deferred_zones"]), {"zone_east", "zone_west"})
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
