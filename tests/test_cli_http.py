"""Unit tests for HTTP API routing, ThreadingHTTPServer smoke, and CLI commands."""

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from suburban_regen_replay.cli import run_cli
from suburban_regen_replay.coordinator import CorridorReplayCoordinator
from suburban_regen_replay.http_api import create_http_server, dispatch_request
from suburban_regen_replay.rail_ckpt_wal.contracts import TractionRuleSnapshot
from suburban_regen_replay.regen_replay_bench.service import generate_synthetic_corridor_pulses


class TestCliHttp(unittest.TestCase):
    """Verify standard-library HTTP routes, 404 handling, and CLI entrypoints."""

    def test_http_healthz_and_routes_dispatch(self) -> None:
        coord = CorridorReplayCoordinator(":memory:")
        try:
            status_h, body_h = dispatch_request(coord, "GET", "/healthz")
            self.assertEqual(status_h, 200)
            self.assertEqual(body_h["status"], "ok")

            status_r, body_r = dispatch_request(coord, "GET", "/routes")
            self.assertEqual(status_r, 200)
            self.assertGreaterEqual(len(body_r["routes"]), 5)

            status_404, body_404 = dispatch_request(coord, "GET", "/unknown/path")
            self.assertEqual(status_404, 404)
            self.assertEqual(body_404["error"], "not_found")
        finally:
            coord.close()

    def test_http_batch_retract_and_rollback_lifecycle(self) -> None:
        coord = CorridorReplayCoordinator(":memory:")
        try:
            cutoff = 1700001000
            pulses = [
                p.to_dict()
                for p in generate_synthetic_corridor_pulses(
                    num_items=8, feature_dim=4, seed=3, cutoff_ts=cutoff
                )
            ]
            st1, b1 = dispatch_request(
                coord,
                "POST",
                "/api/v1/corridors/s1_line/batches",
                body={
                    "shard_id": "shard_01",
                    "idempotency_key": "http-k1",
                    "expected_lock_rev": 1,
                    "rule_epoch": 1,
                    "cutoff_ts": cutoff,
                    "feature_dim": 4,
                    "pulses": pulses,
                },
            )
            self.assertEqual(st1, 200)
            self.assertEqual(b1["lock_rev"], 2)

            st_conflict, _ = dispatch_request(
                coord,
                "POST",
                "/api/v1/corridors/s1_line/batches",
                body={
                    "shard_id": "shard_02",
                    "idempotency_key": "http-k2",
                    "expected_lock_rev": 1,
                    "rule_epoch": 1,
                    "cutoff_ts": cutoff,
                    "feature_dim": 4,
                    "pulses": pulses,
                },
            )
            self.assertEqual(st_conflict, 409)

            coord.publish_rule_and_sync(
                TractionRuleSnapshot(corridor_id="s1_line", rule_epoch=2),
                expected_lock_rev=2,
            )
            st_rb, b_rb = dispatch_request(
                coord,
                "POST",
                "/api/v1/corridors/s1_line/rules/rollback",
                body={"target_epoch": 1, "expected_lock_rev": 3},
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(b_rb["active_epoch"], 1)

            st_ret, b_ret = dispatch_request(
                coord,
                "POST",
                "/api/v1/corridors/s1_line/shards/retract",
                body={"shard_id": "shard_01", "expected_lock_rev": b_rb["lock_rev"]},
            )
            self.assertEqual(st_ret, 200)
            self.assertEqual(b_ret["status"], "RETRACTED")

            st_get, b_get = dispatch_request(coord, "GET", "/api/v1/corridors/s1_line/state")
            self.assertEqual(st_get, 200)
            self.assertEqual(b_get["active_count"], 0)
        finally:
            coord.close()

    def test_http_replay_parity_endpoint(self) -> None:
        coord = CorridorReplayCoordinator(":memory:")
        try:
            cutoff = 1700001000
            pulses = [
                p.to_dict()
                for p in generate_synthetic_corridor_pulses(
                    num_items=12, feature_dim=4, seed=5, cutoff_ts=cutoff
                )
            ]
            status, body = dispatch_request(
                coord,
                "POST",
                "/api/v1/replay/parity",
                body={"corridor_id": "s1", "cutoff_ts": cutoff, "pulses": pulses},
            )
            self.assertEqual(status, 200)
            self.assertTrue(body["exact_parity"])
        finally:
            coord.close()

    def test_http_ephemeral_port_smoke(self) -> None:
        server, coord = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            coord.close()
            thread.join(timeout=1.0)

    def test_cli_demo_and_fault_replay_json(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = run_cli(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_json = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_json["corridor_id"], "line_s1_east")

        buf_fault = io.StringIO()
        with contextlib.redirect_stdout(buf_fault):
            rc_fault = run_cli(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        fault_json = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_json["passed"])

    def test_cli_bench_json_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_cli(["bench", "--items", "120", "--batch-size", "12"])
        self.assertEqual(rc, 0)
        bench_json = json.loads(buf.getvalue())
        self.assertTrue(bench_json["linear_bounded"])
        self.assertEqual(bench_json["items_count"], 120)


if __name__ == "__main__":
    unittest.main()
