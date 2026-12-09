"""Standard-library ThreadingHTTPServer API for suburban_regen_replay."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from suburban_regen_replay.coast_slot_mask.contracts import TractionScaleRule
from suburban_regen_replay.catenary_step_accum.contracts import StepScheduleConfig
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
    {"method": "POST", "path": "/api/v1/corridors/<corridor_id>/rules/rollback"},
    {"method": "POST", "path": "/api/v1/corridors/<corridor_id>/shards/retract"},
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
