"""Standard-library ThreadingHTTPServer API for suburban_regen_replay."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from suburban_regen_replay.coast_slot_mask.contracts import TractionScaleRule
from suburban_regen_replay.catenary_step_accum.contracts import StepScheduleConfig
from suburban_regen_replay.handover_signoff.contracts import SectionRoundStatus, SupplyZone
from suburban_regen_replay.rail_ckpt_wal.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    VersionFenceError,
)
from suburban_regen_replay.regen_replay_bench.service import verify_replay_parity
from suburban_regen_replay.surge_rail_gate.contracts import SurgeGatePolicy
from suburban_regen_replay.traction_line_feed.service import parse_pulse_payloads

from .coordinator import CorridorReplayCoordinator

SUPPORTED_ROUTES = [
    {"method": "GET", "path": "/healthz"},
    {"method": "GET", "path": "/routes"},
    {"method": "GET", "path": "/api/v1/corridors/<corridor_id>/state"},
    {"method": "POST", "path": "/api/v1/corridors/<corridor_id>/batches"},
    {"method": "POST", "path": "/api/v1/corridors/<corridor_id>/rounds/<round_id>/batches"},
    {"method": "GET", "path": "/api/v1/corridors/<corridor_id>/rounds/<round_id>"},
    {"method": "POST", "path": "/api/v1/corridors/<corridor_id>/rounds/<round_id>/finalize"},
    {"method": "POST", "path": "/api/v1/corridors/<corridor_id>/rules/rollback"},
    {"method": "POST", "path": "/api/v1/corridors/<corridor_id>/shards/retract"},
    {"method": "POST", "path": "/api/v1/handover/signoff-scope"},
    {"method": "POST", "path": "/api/v1/recovery/rounds"},
    {"method": "POST", "path": "/api/v1/replay/parity"},
]


def dispatch_request(
    coordinator: CorridorReplayCoordinator,
    method: str,
    raw_path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Route an HTTP method, path, and JSON body to coordinator operations."""
    path = urlparse(raw_path).path
    parts = [seg for seg in path.split("/") if seg]
    payload = body or {}

    if method == "GET" and path == "/healthz":
        return HTTPStatus.OK, {
            "status": "ok",
            "service": "suburban_regen_replay",
            "journal_mode": coordinator.store.journal_mode,
        }

    if method == "GET" and path == "/routes":
        return HTTPStatus.OK, {"routes": SUPPORTED_ROUTES}

    if method == "GET" and len(parts) == 5 and parts[:3] == ["api", "v1", "corridors"] and parts[4] == "state":
        corridor_id = parts[3]
        try:
            return HTTPStatus.OK, coordinator.get_corridor_state(corridor_id)
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "corridor_not_found", "detail": str(exc)}

    if method == "POST" and len(parts) == 5 and parts[:3] == ["api", "v1", "corridors"] and parts[4] == "batches":
        corridor_id = parts[3]
        try:
            feature_dim = int(payload.get("feature_dim", 4))
            coordinator.ensure_corridor(corridor_id=corridor_id, feature_dim=feature_dim)
            pulses = parse_pulse_payloads(payload.get("pulses", []))
            result = coordinator.process_corridor_batch(
                corridor_id=corridor_id,
                pulses=pulses,
                shard_id=str(payload["shard_id"]),
                idempotency_key=str(payload["idempotency_key"]),
                expected_lock_rev=int(payload["expected_lock_rev"]),
                rule_epoch=int(payload["rule_epoch"]),
                cutoff_ts=int(payload["cutoff_ts"]),
                micro_batch_size=int(payload.get("micro_batch_size", 8)),
            )
            return HTTPStatus.OK, result
        except (OptimisticLockError, IdempotencyConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": "concurrency_conflict", "detail": str(exc)}
        except VersionFenceError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "version_fence", "detail": str(exc)}
        except (KeyError, ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    if (
        method == "POST"
        and len(parts) == 7
        and parts[:3] == ["api", "v1", "corridors"]
        and parts[4] == "rounds"
        and parts[6] == "batches"
    ):
        corridor_id, round_id = parts[3], parts[5]
        try:
            feature_dim = int(payload.get("feature_dim", 4))
            pulses = parse_pulse_payloads(payload.get("pulses", []))
            result = coordinator.submit_eval_batch(
                corridor_id=corridor_id,
                round_id=round_id,
                batch_id=str(payload["batch_id"]),
                pulses=pulses,
                idempotency_key=str(payload["idempotency_key"]),
                rule_epoch=int(payload["rule_epoch"]),
                cutoff_ts=int(payload["cutoff_ts"]),
                expected_batches=int(payload["expected_batches"]),
                micro_batch_size=int(payload.get("micro_batch_size", 8)),
                feature_dim=feature_dim,
            )
            return HTTPStatus.OK, result
        except (OptimisticLockError, IdempotencyConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": "concurrency_conflict", "detail": str(exc)}
        except VersionFenceError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "version_fence", "detail": str(exc)}
        except (KeyError, ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    if (
        method == "GET"
        and len(parts) == 6
        and parts[:3] == ["api", "v1", "corridors"]
        and parts[4] == "rounds"
    ):
        corridor_id, round_id = parts[3], parts[5]
        try:
            return HTTPStatus.OK, coordinator.get_eval_round_status(corridor_id, round_id)
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "round_not_found", "detail": str(exc)}

    if (
        method == "POST"
        and len(parts) == 7
        and parts[:3] == ["api", "v1", "corridors"]
        and parts[4] == "rounds"
        and parts[6] == "finalize"
    ):
        corridor_id, round_id = parts[3], parts[5]
        try:
            result = coordinator.finalize_eval_round(
                corridor_id=corridor_id,
                round_id=round_id,
                micro_batch_size=int(payload.get("micro_batch_size", 8)),
            )
            return HTTPStatus.OK, result
        except (OptimisticLockError, IdempotencyConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": "concurrency_conflict", "detail": str(exc)}
        except VersionFenceError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "version_fence", "detail": str(exc)}
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "round_not_found", "detail": str(exc)}
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    if method == "POST" and path == "/api/v1/recovery/rounds":
        try:
            corridor_id = payload.get("corridor_id")
            result = coordinator.recover_pending_rounds(
                corridor_id=str(corridor_id) if corridor_id is not None else None,
                micro_batch_size=int(payload.get("micro_batch_size", 8)),
            )
            return HTTPStatus.OK, result
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    if method == "POST" and path == "/api/v1/handover/signoff-scope":
        try:
            zones = [
                SupplyZone(zone_id=str(item["zone_id"]), section_ids=tuple(str(s) for s in item["section_ids"]))
                for item in payload.get("zones", [])
            ]
            groups = [
                tuple(str(section) for section in group)
                for group in payload.get("weight_sharing_groups", [])
            ]
            section_rounds = {
                str(item["section_id"]): SectionRoundStatus(
                    section_id=str(item["section_id"]),
                    round_id=str(item["round_id"]),
                    rule_epoch=int(item["rule_epoch"]),
                    finalized=bool(item["finalized"]),
                )
                for item in payload.get("section_rounds", [])
            }
            corridor_refs = []
            for ref in payload.get("corridor_round_refs", []):
                if isinstance(ref, dict):
                    corridor_refs.append((str(ref["corridor_id"]), str(ref["round_id"])))
                else:
                    corridor_id_ref, round_id_ref = ref
                    corridor_refs.append((str(corridor_id_ref), str(round_id_ref)))
            target_round = payload.get("target_round")
            result = coordinator.adjudicate_handover_scope(
                zones=zones,
                weight_sharing_groups=groups,
                section_rounds=section_rounds,
                corridor_round_refs=corridor_refs,
                target_round=str(target_round) if target_round is not None else None,
            )
            return HTTPStatus.OK, result
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    if (
        method == "POST"
        and len(parts) == 6
        and parts[:3] == ["api", "v1", "corridors"]
        and parts[4:] == ["rules", "rollback"]
    ):
        corridor_id = parts[3]
        try:
            result = coordinator.rollback_corridor_rule(
                corridor_id=corridor_id,
                target_epoch=int(payload["target_epoch"]),
                expected_lock_rev=int(payload["expected_lock_rev"]),
            )
            return HTTPStatus.OK, result
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "concurrency_conflict", "detail": str(exc)}
        except (VersionFenceError, ValueError) as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "rollback_rejected", "detail": str(exc)}
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}

    if (
        method == "POST"
        and len(parts) == 6
        and parts[:3] == ["api", "v1", "corridors"]
        and parts[4:] == ["shards", "retract"]
    ):
        corridor_id = parts[3]
        try:
            result = coordinator.retract_corridor_shard(
                corridor_id=corridor_id,
                shard_id=str(payload["shard_id"]),
                expected_lock_rev=int(payload["expected_lock_rev"]),
            )
            return HTTPStatus.OK, result
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "concurrency_conflict", "detail": str(exc)}
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    if method == "POST" and path == "/api/v1/replay/parity":
        try:
            pulses = parse_pulse_payloads(payload.get("pulses", []))
            corridor_id = str(payload.get("corridor_id", "replay_corridor"))
            rule_epoch = int(payload.get("rule_epoch", 1))
            cutoff_ts = int(payload.get("cutoff_ts", 1700001000))
            feature_dim = int(payload.get("feature_dim", 4))
            micro_batch_size = int(payload.get("micro_batch_size", 4))
            report = verify_replay_parity(
                pulses=pulses,
                corridor_id=corridor_id,
                scale_rule=TractionScaleRule(rule_epoch=rule_epoch),
                step_config=StepScheduleConfig(rule_epoch=rule_epoch, feature_dim=feature_dim),
                gate_policy=SurgeGatePolicy(rule_epoch=rule_epoch, cutoff_ts=cutoff_ts),
                micro_batch_size=micro_batch_size,
            )
            return HTTPStatus.OK, {
                "corridor_id": report.corridor_id,
                "rule_epoch": report.rule_epoch,
                "exact_parity": report.exact_parity,
                "max_weight_diff": report.max_weight_diff,
                "max_bias_diff": report.max_bias_diff,
                "max_energy_diff": report.max_energy_diff,
                "topologies": [
                    {
                        "mode_name": snap.mode_name,
                        "active_count": snap.active_count,
                        "net_energy_kwh": snap.net_energy_kwh,
                        "bias": snap.bias,
                        "weights": list(snap.weights),
                    }
                    for snap in report.topologies
                ],
            }
        except (KeyError, ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path}


class RegenReplayHTTPHandler(BaseHTTPRequestHandler):
    """HTTP request handler backed by a shared CorridorReplayCoordinator."""

    coordinator: CorridorReplayCoordinator

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        status, body = dispatch_request(self.coordinator, "GET", self.path)
        self._send_json(status, body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_json", "detail": str(exc)},
            )
            return
        status, resp = dispatch_request(self.coordinator, "POST", self.path, body=body)
        self._send_json(status, resp)


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, CorridorReplayCoordinator]:
    """Instantiate ThreadingHTTPServer bound to coordinator."""
    coordinator = CorridorReplayCoordinator(db_path=db_path)

    class BoundHandler(RegenReplayHTTPHandler):
        pass

    BoundHandler.coordinator = coordinator
    server = ThreadingHTTPServer((host, port), BoundHandler)
    return server, coordinator
