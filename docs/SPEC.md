# Technical Specification — suburban_regen_replay

## Domain Contracts

### BrakingPulse (`traction_line_feed.contracts`)
| Field | Type | Description |
|---|---|---|
| `substation_id` | `str` | Traction substation identifier (e.g., `sub_east_01`) |
| `section_id` | `str` | Catenary feeder section identifier |
| `train_run_id` | `str` | Scheduled train trip identifier |
| `slot_seq` | `int` | Discrete timetable slot sequence within run |
| `interval_ts` | `int` | Epoch seconds of the braking interval |
| `catenary_kv` | `float` | Line catenary voltage in kV (sentinel `<= -999.0`) |
| `regen_amps` | `float` | Regenerative current fed back in A (sentinel `<= -999.0`) |
| `dwell_sec` | `float` | Braking dwell duration in seconds |
| `coast_flag` | `bool` | `True` when train is coasting with zero regen |
| `absorber_feats` | `tuple[float, ...]` | Feature vector for substation absorber prediction |
| `target_absorb_kwh` | `float` | Observed absorbed regenerative energy in kWh |
| `feed_status` | `str` | One of `ACTIVE`, `COAST`, `PAD`, `SENTINEL`, `OFFLINE` |

### Rule Version Parameters (`TractionRuleSnapshot`)
- `corridor_id`: Corridor identifier string.
- `rule_epoch`: Monotonic integer rule generation.
- `lock_rev`: Optimistic concurrency revision incremented on every WAL mutation.
- `nominal_kv`, `min_std_floor`, `surge_temp`, `clamp_sigma`: Scaling & trust calibration parameters.
- `lr`, `weight_decay`, `clip_norm`, `decay_rate`: Absorber gradient step parameters.

## HTTP API Endpoints

- `GET /healthz`: Returns `200` with service status and configured corridor count.
- `GET /routes`: Returns JSON list of supported routes and HTTP methods.
- `GET /api/v1/corridors/<corridor_id>/state`: Returns current active rule epoch, lock revision, absorber weights, bias, and ledger counts.
- `POST /api/v1/corridors/<corridor_id>/batches`: Submits a braking telemetry batch with `idempotency_key`, `expected_lock_rev`, `rule_epoch`, `cutoff_ts`, and `pulses`.
- `POST /api/v1/corridors/<corridor_id>/rounds/<round_id>/batches`: Stages one split batch of an evaluation round (`batch_id`, `idempotency_key`, `rule_epoch`, `cutoff_ts`, `expected_batches`, `pulses`). Staged batches never touch posted totals; when the final expected batch arrives (in any arrival order) the round seals and is posted atomically with weights and energy identical to a single whole-batch evaluation.
- `GET /api/v1/corridors/<corridor_id>/rounds/<round_id>`: Returns round lifecycle status (`OPEN`, `SEALED`, `FINALIZED`), staged/expected batch counts, and covered sections.
- `POST /api/v1/corridors/<corridor_id>/rounds/<round_id>/finalize`: Idempotently drives a sealed round to finalization; safe to retry after interruption.
- `POST /api/v1/recovery/rounds`: Re-drives sealed-but-unfinalized rounds after a crash. Open (partially staged) rounds stay staged and invisible to the ledger, which always reflects the last fully finalized round.
- `POST /api/v1/handover/signoff-scope`: Adjudicates which supply zones may be signed off at shift handover. Accepts `zones`, `weight_sharing_groups`, `section_rounds` (or `corridor_round_refs`), and optional `target_round`; a zone is signable only when every section in its weight-sharing closure is finalized on one uniform version.
- `POST /api/v1/corridors/<corridor_id>/rules/rollback`: Rolls back active `rule_epoch` to `target_epoch` under `expected_lock_rev` and isolates stale accumulators.
- `POST /api/v1/corridors/<corridor_id>/shards/retract`: Retracts a committed shard by `shard_id` under `expected_lock_rev` and reconciles corridor weights.
- `POST /api/v1/replay/parity`: Runs multi-topology parity verification across single, micro-batch, full-batch, shuffled, and multi-shard modes.

Unknown routes return `404` JSON `{"error": "not_found", "path": "<path>"}`.

## CLI Commands

- `demo` / `run`: Executes a full suburban rail corridor workflow with coasting slots, large baseline offsets, shard retraction, and rule rollback.
- `bench --items N [--batch-size B]`: Measures $O(N)$ throughput, P95 latency, and `tracemalloc` memory growth across two scales.
- `fault-replay` / `fuzz`: Exercises topology equivalence, large-offset variance, zero-variance guard, extreme-surge overflow safety, future-window fencing, stale-epoch isolation, and WAL optimistic locking.
- `serve --host <host> --port <port>`: Starts `ThreadingHTTPServer`.
