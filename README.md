> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# suburban_regen_replay

Deterministic cross-section regenerative braking energy aggregation and replay engine for suburban express rail traction substations.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m suburban_regen_replay.cli demo
PYTHONPATH=src python3 -m suburban_regen_replay.cli bench --items 400
PYTHONPATH=src python3 -m suburban_regen_replay.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m suburban_regen_replay.cli serve --host 0.0.0.0 --port 8000
```

## Overview

`suburban_regen_replay` ingests braking energy telemetry across traction power sections, filters coasting/padded slots and future-window records, normalizes catenary voltage/current features with shifted moment precision, reduces cross-section energy and gradients deterministically across arbitrary batch splits or shard topologies, enforces pantograph surge gating and rule-epoch boundaries, and commits corridor absorber weights to a SQLite WAL ledger with optimistic locking, idempotent replay, late-shard retraction, and multi-module version rollback.

Zero third-party dependencies: built strictly on the Python 3.11 standard library.

## Package Layout

- `src/suburban_regen_replay/traction_line_feed`: Substation telemetry intake, canonical ordering, coasting/padding slot masking, and causal cutoff enforcement.
- `src/suburban_regen_replay/coast_slot_mask`: Shifted feature moment calibration, zero-variance floor protection, masked zero-contribution scaling, and stabilized receptivity scoring.
- `src/suburban_regen_replay/regen_energy_sum`: Fixed-memory high-precision cross-section energy and gradient reducer with order invariance and shard retraction.
- `src/suburban_regen_replay/catenary_step_accum`: Energy-absorption predictor gradient accumulation, norm clipping, schedule decay, and epoch-scoped accumulator isolation.
- `src/suburban_regen_replay/surge_rail_gate`: Pantograph bounce surge attenuation, causal timestamp verification, and stale rule-epoch gating.
- `src/suburban_regen_replay/rail_ckpt_wal`: SQLite WAL persistence for traction rules, optimistic locking (`BEGIN IMMEDIATE`), idempotency keys, split-batch evaluation-round staging and atomic finalization, late-shard retraction, and version rollback.
- `src/suburban_regen_replay/handover_signoff`: Shift-handover signable-scope adjudication over weight-sharing section closures.
- `src/suburban_regen_replay/regen_replay_bench`: Multi-topology parity verifier (single, micro-batch, full-batch, shuffled, multi-shard, padded) and `tracemalloc` linear-memory probe.
- `src/suburban_regen_replay/coordinator.py`, `http_api.py`, `cli.py`: End-to-end orchestration, standard-library HTTP service, and CLI entrypoint.

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18375` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18375/healthz
docker compose down --remove-orphans -v
```
