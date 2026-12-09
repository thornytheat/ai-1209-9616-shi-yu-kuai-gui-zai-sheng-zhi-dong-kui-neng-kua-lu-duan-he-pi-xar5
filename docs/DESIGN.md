# Architecture Design — suburban_regen_replay

## System Goal

Suburban express rail corridors distribute regenerative braking energy across multiple traction substations and feeder sections. Telemetry frames arrive in uneven micro-batches, out-of-order section shards, or padded timetable slots during train coasting intervals. Downstream energy-absorption weight updates must remain identical regardless of batch slicing, shard partitioning, arrival permutation, or timetable padding, while supporting atomic rule-version rollback and late-shard retraction.

## Module Dependency Graph (Strict DAG)

```
traction_line_feed
   ├──► coast_slot_mask
   │       ├──► regen_energy_sum ──► catenary_step_accum
   │       └──► surge_rail_gate ◄───────┘
   │                └──► rail_ckpt_wal ◄──┘
   └──► regen_replay_bench (verifies intake -> mask -> sum -> accum -> gate)
```

Cross-package imports strictly target each subpackage's public `__init__.py`, `contracts.py`, or `service.py` surface.

## Core Numerical & State Invariants

1. **Deterministic Reduction Across Topologies**:
   Every active braking pulse carries a canonical tuple key `(interval_ts, substation_id, section_id, train_run_id, slot_seq)`. Before scaling or reduction, pulses are ordered canonically and accumulated in fixed-footprint high-precision decimal registers (`O(D)` space per corridor, independent of sample count `N`). Combining section shards in any merge order yields bit-identical IEEE-754 weights, bias, and energy totals across single-item, micro-batch, full-batch, randomly shuffled, multi-shard, and padded runs.

2. **Coasting, Padding, and Sentinel Isolation**:
   Coasting slots (`coast_flag=True`), padded timetable frames (`feed_status="PAD"`), offline/sentinel records (`<= -999.0` or non-finite values) are flagged inactive at intake and carry zero trust weight (`0.0`). They are excluded from shifted moment sums, effective sample counts, loss accumulation, and gradient updates.

3. **Large-Offset, Zero-Variance, and Extreme-Surge Stability**:
   Feature moments shift around an anchor observation before accumulating squared deviations, preventing catastrophic cancellation on high-offset traction signals (e.g., 25 kV baseline with millivolt ripple). Flat-voltage or empty active sets clamp standard deviation safely to a positive floor. Surge receptivity scores shift exponents by the active maximum before exponentiation and clamp argument bounds prior to norm evaluation so extreme arc transients never yield `NaN` or `inf`.

4. **Causal Window & Rule Epoch Propagation**:
   Records with `interval_ts > cutoff_ts` are rejected at both intake and surge gating. Rule versions (`rule_epoch`) originate in `rail_ckpt_wal` and propagate through `coast_slot_mask`, `catenary_step_accum`, and `surge_rail_gate`. Rolling back `rule_epoch` atomically restores the target epoch's checkpoint weights, clears stale epoch gradient buffers, and fences any late-arriving shards tagged with superseded epochs.

5. **SQLite WAL Optimistic Concurrency & Retraction**:
   `rail_ckpt_wal` runs SQLite in `WAL` mode with `BEGIN IMMEDIATE` write transactions. Every rule publication, shard commit, shard retraction, and rollback checks `expected_lock_rev` and records SHA-256 payload digests keyed by `idempotency_key`. Duplicate replays return the recorded commit receipt; conflicting payloads under the same key are rejected. Retracting a late shard marks its ledger status `RETRACTED` and deterministically recomputes or subtracts its exact energy/gradient contribution.
