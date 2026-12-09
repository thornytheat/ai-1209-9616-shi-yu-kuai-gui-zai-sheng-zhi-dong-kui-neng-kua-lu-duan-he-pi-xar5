"""Command-line interface for suburban_regen_replay."""

import argparse
import json
import os
from typing import Sequence

from suburban_regen_replay.regen_replay_bench.service import run_streaming_bench

from .coordinator import CorridorReplayCoordinator
from .http_api import create_http_server


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="suburban_regen_replay",
        description="Deterministic cross-section regenerative braking replay CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", aliases=["run"], help="Run end-to-end corridor demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite WAL path")

    bench_p = sub.add_parser("bench", help="Run O(N) streaming memory and throughput probe")
    bench_p.add_argument("--items", type=int, default=800, help="Number of pulses to stream")
    bench_p.add_argument("--batch-size", type=int, default=16, help="Micro-batch slice size")
    bench_p.add_argument("--feature-dim", type=int, default=4, help="Absorber feature dimension")

    fault_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Run adversarial parity, surge overflow, and lock fault replay",
    )
    fault_p.add_argument("--db", default=":memory:", help="SQLite WAL path")

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("REGEN_REPLAY_DB", ":memory:"),
        help="SQLite WAL file path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute CLI subcommand and emit structured JSON diagnostics."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in {"demo", "run"}:
        coord = CorridorReplayCoordinator(db_path=args.db)
        try:
            output = coord.run_demo_workflow()
        finally:
            coord.close()
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        report = run_streaming_bench(
            items_count=args.items,
            feature_dim=args.feature_dim,
            batch_size=args.batch_size,
        )
        output = {
            "items_count": report.items_count,
            "batch_size": report.batch_size,
            "feature_dim": report.feature_dim,
            "elapsed_ms": report.elapsed_ms,
            "throughput_items_per_sec": report.throughput_items_per_sec,
            "p95_slice_ms": report.p95_slice_ms,
            "peak_traced_bytes": report.peak_traced_bytes,
            "small_peak_bytes": report.small_peak_bytes,
            "memory_growth_ratio": report.memory_growth_ratio,
            "linear_bounded": report.linear_bounded,
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if report.linear_bounded else 1

    if args.command in {"fault-replay", "fuzz"}:
        coord = CorridorReplayCoordinator(db_path=args.db)
        try:
            output = coord.run_fault_replay_suite()
        finally:
            coord.close()
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["passed"] else 1

    if args.command == "serve":
        server, coord = create_http_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


def main() -> None:
    """Entrypoint wrapper exiting with CLI status code."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
