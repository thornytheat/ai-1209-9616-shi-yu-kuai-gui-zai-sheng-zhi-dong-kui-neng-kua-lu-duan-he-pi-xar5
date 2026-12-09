"""SQLite WAL ledger with BEGIN IMMEDIATE locking, idempotency, and rollback."""

from decimal import Decimal, localcontext
import functools
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Sequence

from suburban_regen_replay.catenary_step_accum.contracts import AbsorberModelState
from suburban_regen_replay.surge_rail_gate.contracts import SurgeGatePolicy

from .contracts import (
    CorridorCheckpoint,
    EvalRoundStatus,
    IdempotencyConflictError,
    LedgerCommitRecord,
    OptimisticLockError,
    RoundFinalizeReceipt,
    RoundStageReceipt,
    TractionRuleSnapshot,
    VersionFenceError,
)

_WAL_DECIMAL_PREC = 80


def _stable_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _serialized(method):
    """Serialize store operations on the shared SQLite connection."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class RailCheckpointStore:
    """SQLite WAL store managing traction rule epochs, checkpoints, and shard commits."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        mode_row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
        self.journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._create_schema()

    def _create_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traction_rule_versions (
                    corridor_id TEXT NOT NULL, rule_epoch INTEGER NOT NULL, params_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (corridor_id, rule_epoch)
                );
                CREATE TABLE IF NOT EXISTS corridor_checkpoints (
                    corridor_id TEXT PRIMARY KEY, active_epoch INTEGER NOT NULL, lock_rev INTEGER NOT NULL,
                    step_index INTEGER NOT NULL, feature_dim INTEGER NOT NULL, weights_json TEXT NOT NULL,
                    bias REAL NOT NULL, net_energy_dec TEXT NOT NULL, active_count INTEGER NOT NULL, updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS epoch_anchor_snapshots (
                    corridor_id TEXT NOT NULL, rule_epoch INTEGER NOT NULL, step_index INTEGER NOT NULL,
                    weights_json TEXT NOT NULL, bias REAL NOT NULL, net_energy_dec TEXT NOT NULL,
                    active_count INTEGER NOT NULL, PRIMARY KEY (corridor_id, rule_epoch)
                );
                CREATE TABLE IF NOT EXISTS shard_commit_ledger (
                    idempotency_key TEXT PRIMARY KEY, corridor_id TEXT NOT NULL, shard_id TEXT NOT NULL,
                    rule_epoch INTEGER NOT NULL, lock_rev INTEGER NOT NULL, payload_digest TEXT NOT NULL,
                    active_count INTEGER NOT NULL, energy_sum_dec TEXT NOT NULL, shard_json TEXT NOT NULL,
                    status TEXT NOT NULL, created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ledger_corridor_shard ON shard_commit_ledger (corridor_id, shard_id, status);
                CREATE TABLE IF NOT EXISTS corridor_eval_rounds (
                    corridor_id TEXT NOT NULL, round_id TEXT NOT NULL, rule_epoch INTEGER NOT NULL,
                    cutoff_ts INTEGER NOT NULL, expected_batches INTEGER NOT NULL, staged_batches INTEGER NOT NULL,
                    status TEXT NOT NULL, payload_digest TEXT, lock_rev INTEGER, sections_json TEXT,
                    created_at REAL NOT NULL, finalized_at REAL, PRIMARY KEY (corridor_id, round_id)
                );
                CREATE TABLE IF NOT EXISTS round_staged_batches (
                    corridor_id TEXT NOT NULL, round_id TEXT NOT NULL, batch_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL, rule_epoch INTEGER NOT NULL, payload_digest TEXT NOT NULL,
                    pulses_json TEXT NOT NULL, pulse_count INTEGER NOT NULL, status TEXT NOT NULL,
                    created_at REAL NOT NULL, PRIMARY KEY (corridor_id, round_id, batch_id)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_staged_idem ON round_staged_batches (idempotency_key);
                CREATE INDEX IF NOT EXISTS idx_eval_rounds_status ON corridor_eval_rounds (corridor_id, status);
                """
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CorridorCheckpoint:
        weights = tuple(float(v) for v in json.loads(row["weights_json"]))
        return CorridorCheckpoint(
            corridor_id=str(row["corridor_id"]), active_epoch=int(row["active_epoch"]),
            lock_rev=int(row["lock_rev"]), step_index=int(row["step_index"]),
            feature_dim=int(row["feature_dim"]), weights=weights, bias=float(row["bias"]),
            net_energy_dec=str(row["net_energy_dec"]), active_count=int(row["active_count"]),
            journal_mode=self.journal_mode,
        )

    def _require_checkpoint(self, corridor_id: str) -> sqlite3.Row:
        row = self._conn.execute("SELECT * FROM corridor_checkpoints WHERE corridor_id = ?;", (corridor_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown corridor: {corridor_id}")
        return row

    @_serialized
    def initialize_corridor(
        self,
        rule: TractionRuleSnapshot,
        feature_dim: int,
        initial_weights: Sequence[float] | None = None,
        initial_bias: float = 0.0,
    ) -> CorridorCheckpoint:
        """Initialize a corridor with epoch 1 rule and clean checkpoint if absent."""
        if feature_dim < 1:
            raise ValueError("feature_dim must be >= 1")
        weights = [float(v) for v in initial_weights] if initial_weights is not None else [0.0] * feature_dim
        if len(weights) != feature_dim:
            raise ValueError("initial_weights dimension mismatch")
        now = time.time()
        weights_json = json.dumps(weights)
        params_json = json.dumps(rule.to_params_dict(), sort_keys=True)

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute("SELECT * FROM corridor_checkpoints WHERE corridor_id = ?;", (rule.corridor_id,)).fetchone()
            if existing is not None:
                self._conn.execute("ROLLBACK;")
                return self._row_to_checkpoint(existing)
            self._conn.execute(
                "INSERT INTO traction_rule_versions (corridor_id, rule_epoch, params_json, is_active, created_at) VALUES (?, ?, ?, 1, ?);",
                (rule.corridor_id, rule.rule_epoch, params_json, now),
            )
            self._conn.execute(
                "INSERT INTO corridor_checkpoints (corridor_id, active_epoch, lock_rev, step_index, feature_dim, weights_json, bias, net_energy_dec, active_count, updated_at) VALUES (?, ?, 1, 0, ?, ?, ?, '0', 0, ?);",
                (rule.corridor_id, rule.rule_epoch, feature_dim, weights_json, float(initial_bias), now),
            )
            self._conn.execute(
                "INSERT INTO epoch_anchor_snapshots (corridor_id, rule_epoch, step_index, weights_json, bias, net_energy_dec, active_count) VALUES (?, ?, 0, ?, ?, '0', 0);",
                (rule.corridor_id, rule.rule_epoch, weights_json, float(initial_bias)),
            )
            row = self._require_checkpoint(rule.corridor_id)
            self._conn.execute("COMMIT;")
            return self._row_to_checkpoint(row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_serialized
    def get_checkpoint(self, corridor_id: str) -> CorridorCheckpoint:
        """Fetch current corridor checkpoint."""
        return self._row_to_checkpoint(self._require_checkpoint(corridor_id))

    @_serialized
    def get_active_rule(self, corridor_id: str) -> TractionRuleSnapshot:
        """Fetch currently active traction rule parameters for corridor."""
        row = self._conn.execute(
            "SELECT rule_epoch, params_json FROM traction_rule_versions WHERE corridor_id = ? AND is_active = 1 ORDER BY rule_epoch DESC LIMIT 1;",
            (corridor_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"No active rule for corridor: {corridor_id}")
        return TractionRuleSnapshot.from_params_dict(corridor_id, int(row["rule_epoch"]), json.loads(row["params_json"]))

    @_serialized
    def publish_rule_version(self, rule: TractionRuleSnapshot, expected_lock_rev: int) -> CorridorCheckpoint:
        """Publish a newer rule_epoch under BEGIN IMMEDIATE optimistic lock."""
        now = time.time()
        params_json = json.dumps(rule.to_params_dict(), sort_keys=True)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ckpt = self._require_checkpoint(rule.corridor_id)
            if int(ckpt["lock_rev"]) != int(expected_lock_rev):
                raise OptimisticLockError(f"Lock mismatch: expected={expected_lock_rev} actual={ckpt['lock_rev']}")
            if rule.rule_epoch <= int(ckpt["active_epoch"]):
                raise VersionFenceError(f"New epoch {rule.rule_epoch} must exceed active epoch {ckpt['active_epoch']}")
            self._conn.execute("UPDATE traction_rule_versions SET is_active = 0 WHERE corridor_id = ?;", (rule.corridor_id,))
            self._conn.execute(
                "INSERT INTO traction_rule_versions (corridor_id, rule_epoch, params_json, is_active, created_at) VALUES (?, ?, ?, 1, ?);",
                (rule.corridor_id, rule.rule_epoch, params_json, now),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO epoch_anchor_snapshots (corridor_id, rule_epoch, step_index, weights_json, bias, net_energy_dec, active_count) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (rule.corridor_id, rule.rule_epoch, int(ckpt["step_index"]), str(ckpt["weights_json"]), float(ckpt["bias"]), str(ckpt["net_energy_dec"]), int(ckpt["active_count"])),
            )
            next_rev = int(ckpt["lock_rev"]) + 1
            self._conn.execute(
                "UPDATE corridor_checkpoints SET active_epoch = ?, lock_rev = ?, updated_at = ? WHERE corridor_id = ?;",
                (rule.rule_epoch, next_rev, now, rule.corridor_id),
            )
            updated = self._require_checkpoint(rule.corridor_id)
            self._conn.execute("COMMIT;")
            return self._row_to_checkpoint(updated)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_serialized
    def commit_shard_step(
        self,
        corridor_id: str,
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        rule_epoch: int,
        next_weights: Sequence[float],
        next_bias: float,
        next_step: int,
        active_delta: int,
        energy_delta_dec: str,
        shard_payload: dict[str, Any],
    ) -> LedgerCommitRecord:
        """Atomically commit a shard gradient step with idempotency and epoch fence."""
        now = time.time()
        digest = _stable_digest({"corridor_id": corridor_id, "shard_id": shard_id, "rule_epoch": rule_epoch, "active_delta": active_delta, "energy_delta_dec": energy_delta_dec, "shard": shard_payload})
        shard_json = json.dumps(shard_payload, sort_keys=True)
        weights_json = json.dumps([float(v) for v in next_weights])

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            prior = self._conn.execute("SELECT * FROM shard_commit_ledger WHERE idempotency_key = ?;", (idempotency_key,)).fetchone()
            if prior is not None:
                if str(prior["payload_digest"]) != digest:
                    raise IdempotencyConflictError(f"Idempotency key {idempotency_key} reused with conflicting payload")
                self._conn.execute("COMMIT;")
                return LedgerCommitRecord(
                    idempotency_key=str(prior["idempotency_key"]), corridor_id=str(prior["corridor_id"]),
                    shard_id=str(prior["shard_id"]), rule_epoch=int(prior["rule_epoch"]),
                    lock_rev=int(prior["lock_rev"]), payload_digest=str(prior["payload_digest"]),
                    active_count=int(prior["active_count"]), energy_sum_dec=str(prior["energy_sum_dec"]),
                    status=str(prior["status"]), deduplicated=True,
                )

            ckpt = self._require_checkpoint(corridor_id)
            if int(ckpt["active_epoch"]) != int(rule_epoch):
                raise VersionFenceError(f"Shard epoch {rule_epoch} fenced by active epoch {ckpt['active_epoch']}")
            if int(ckpt["lock_rev"]) != int(expected_lock_rev):
                raise OptimisticLockError(f"Lock mismatch: expected={expected_lock_rev} actual={ckpt['lock_rev']}")
            if len(next_weights) != int(ckpt["feature_dim"]):
                raise ValueError("next_weights dimension mismatch")

            with localcontext() as ctx:
                ctx.prec = _WAL_DECIMAL_PREC
                new_energy = str(Decimal(str(ckpt["net_energy_dec"])) + Decimal(energy_delta_dec))
            new_active = int(ckpt["active_count"]) + int(active_delta)
            next_rev = int(ckpt["lock_rev"]) + 1

            self._conn.execute(
                "UPDATE corridor_checkpoints SET lock_rev = ?, step_index = ?, weights_json = ?, bias = ?, net_energy_dec = ?, active_count = ?, updated_at = ? WHERE corridor_id = ?;",
                (next_rev, int(next_step), weights_json, float(next_bias), new_energy, new_active, now, corridor_id),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO epoch_anchor_snapshots (corridor_id, rule_epoch, step_index, weights_json, bias, net_energy_dec, active_count) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (corridor_id, int(rule_epoch), int(next_step), weights_json, float(next_bias), new_energy, new_active),
            )
            self._conn.execute(
                "INSERT INTO shard_commit_ledger (idempotency_key, corridor_id, shard_id, rule_epoch, lock_rev, payload_digest, active_count, energy_sum_dec, shard_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?);",
                (idempotency_key, corridor_id, shard_id, int(rule_epoch), next_rev, digest, int(active_delta), energy_delta_dec, shard_json, now),
            )
            self._conn.execute("COMMIT;")
            return LedgerCommitRecord(
                idempotency_key=idempotency_key, corridor_id=corridor_id, shard_id=shard_id,
                rule_epoch=int(rule_epoch), lock_rev=next_rev, payload_digest=digest,
                active_count=int(active_delta), energy_sum_dec=energy_delta_dec, status="COMMITTED", deduplicated=False,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_serialized
    def retract_late_shard(
        self,
        corridor_id: str,
        shard_id: str,
        expected_lock_rev: int,
        reconciled_weights: Sequence[float] | None = None,
        reconciled_bias: float | None = None,
    ) -> LedgerCommitRecord:
        """Retract a committed shard from WAL totals under optimistic locking."""
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ckpt = self._require_checkpoint(corridor_id)
            if int(ckpt["lock_rev"]) != int(expected_lock_rev):
                raise OptimisticLockError(f"Lock mismatch: expected={expected_lock_rev} actual={ckpt['lock_rev']}")
            target = self._conn.execute(
                "SELECT * FROM shard_commit_ledger WHERE corridor_id = ? AND shard_id = ? AND status = 'COMMITTED' ORDER BY created_at DESC LIMIT 1;",
                (corridor_id, shard_id),
            ).fetchone()
            if target is None:
                raise KeyError(f"No committed shard found: {shard_id}")

            with localcontext() as ctx:
                ctx.prec = _WAL_DECIMAL_PREC
                adjusted_energy = str(Decimal(str(ckpt["net_energy_dec"])) - Decimal(str(target["energy_sum_dec"])))
            adjusted_active = max(0, int(ckpt["active_count"]) - int(target["active_count"]))
            next_rev = int(ckpt["lock_rev"]) + 1
            weights_json = json.dumps([float(v) for v in reconciled_weights]) if reconciled_weights is not None else str(ckpt["weights_json"])
            bias_val = float(reconciled_bias) if reconciled_bias is not None else float(ckpt["bias"])

            self._conn.execute("UPDATE shard_commit_ledger SET status = 'RETRACTED', lock_rev = ? WHERE idempotency_key = ?;", (next_rev, str(target["idempotency_key"])))
            self._conn.execute(
                "UPDATE corridor_checkpoints SET lock_rev = ?, weights_json = ?, bias = ?, net_energy_dec = ?, active_count = ?, updated_at = ? WHERE corridor_id = ?;",
                (next_rev, weights_json, bias_val, adjusted_energy, adjusted_active, now, corridor_id),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO epoch_anchor_snapshots (corridor_id, rule_epoch, step_index, weights_json, bias, net_energy_dec, active_count) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (corridor_id, int(ckpt["active_epoch"]), int(ckpt["step_index"]), weights_json, bias_val, adjusted_energy, adjusted_active),
            )
            self._conn.execute("COMMIT;")
            return LedgerCommitRecord(
                idempotency_key=str(target["idempotency_key"]), corridor_id=corridor_id, shard_id=shard_id,
                rule_epoch=int(target["rule_epoch"]), lock_rev=next_rev, payload_digest=str(target["payload_digest"]),
                active_count=int(target["active_count"]), energy_sum_dec=str(target["energy_sum_dec"]),
                status="RETRACTED", deduplicated=False,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_serialized
    def rollback_rule_version(self, corridor_id: str, target_epoch: int, expected_lock_rev: int) -> CorridorCheckpoint:
        """Roll corridor back to target_epoch, restoring clean checkpoint and isolating newer commits."""
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ckpt = self._require_checkpoint(corridor_id)
            if int(ckpt["lock_rev"]) != int(expected_lock_rev):
                raise OptimisticLockError(f"Lock mismatch: expected={expected_lock_rev} actual={ckpt['lock_rev']}")
            if target_epoch > int(ckpt["active_epoch"]):
                raise VersionFenceError(f"Target rollback epoch {target_epoch} exceeds active {ckpt['active_epoch']}")
            if not self._conn.execute("SELECT 1 FROM traction_rule_versions WHERE corridor_id = ? AND rule_epoch = ?;", (corridor_id, target_epoch)).fetchone():
                raise KeyError(f"Target rule_epoch {target_epoch} not found")
            anchor = self._conn.execute("SELECT * FROM epoch_anchor_snapshots WHERE corridor_id = ? AND rule_epoch = ?;", (corridor_id, target_epoch)).fetchone()
            if anchor is None:
                raise KeyError(f"Missing anchor snapshot for epoch {target_epoch}")

            self._conn.execute("UPDATE traction_rule_versions SET is_active = 0 WHERE corridor_id = ?;", (corridor_id,))
            self._conn.execute("UPDATE traction_rule_versions SET is_active = 1 WHERE corridor_id = ? AND rule_epoch = ?;", (corridor_id, target_epoch))
            self._conn.execute("UPDATE shard_commit_ledger SET status = 'ISOLATED_ROLLBACK' WHERE corridor_id = ? AND rule_epoch > ? AND status = 'COMMITTED';", (corridor_id, target_epoch))
            next_rev = int(ckpt["lock_rev"]) + 1
            self._conn.execute(
                "UPDATE corridor_checkpoints SET active_epoch = ?, lock_rev = ?, step_index = ?, weights_json = ?, bias = ?, net_energy_dec = ?, active_count = ?, updated_at = ? WHERE corridor_id = ?;",
                (target_epoch, next_rev, int(anchor["step_index"]), str(anchor["weights_json"]), float(anchor["bias"]), str(anchor["net_energy_dec"]), int(anchor["active_count"]), now, corridor_id),
            )
            updated = self._require_checkpoint(corridor_id)
            self._conn.execute("COMMIT;")
            return self._row_to_checkpoint(updated)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_serialized
    def list_ledger_records(self, corridor_id: str, status: str | None = None) -> list[LedgerCommitRecord]:
        """List shard commit ledger entries for diagnostics or deterministic replay."""
        query = (
            "SELECT * FROM shard_commit_ledger WHERE corridor_id = ? AND status = ? ORDER BY created_at ASC, idempotency_key ASC;"
            if status is not None
            else "SELECT * FROM shard_commit_ledger WHERE corridor_id = ? ORDER BY created_at ASC, idempotency_key ASC;"
        )
        params = (corridor_id, status) if status is not None else (corridor_id,)
        return [
            LedgerCommitRecord(
                idempotency_key=str(row["idempotency_key"]), corridor_id=str(row["corridor_id"]),
                shard_id=str(row["shard_id"]), rule_epoch=int(row["rule_epoch"]), lock_rev=int(row["lock_rev"]),
                payload_digest=str(row["payload_digest"]), active_count=int(row["active_count"]),
                energy_sum_dec=str(row["energy_sum_dec"]), status=str(row["status"]), deduplicated=False,
            )
            for row in self._conn.execute(query, params).fetchall()
        ]

    @_serialized
    def build_policy_from_active_rule(self, corridor_id: str, cutoff_ts: int) -> SurgeGatePolicy:
        """Construct a SurgeGatePolicy synchronized with the active WAL rule version."""
        rule = self.get_active_rule(corridor_id)
        return SurgeGatePolicy(
            rule_epoch=rule.rule_epoch, cutoff_ts=cutoff_ts, nominal_kv=rule.nominal_kv,
            max_kv_deviation=rule.max_kv_deviation, max_surge_ratio=rule.max_surge_ratio,
            outlier_attenuation=rule.outlier_attenuation, min_active_ratio=rule.min_active_ratio,
        )

    @_serialized
    def sync_model_state_from_checkpoint(self, corridor_id: str, prior_state: AbsorberModelState) -> AbsorberModelState:
        """Align in-memory AbsorberModelState with WAL checkpoint on epoch drift."""
        ckpt = self.get_checkpoint(corridor_id)
        if prior_state.rule_epoch == ckpt.active_epoch:
            return prior_state
        return AbsorberModelState(
            rule_epoch=ckpt.active_epoch, step_index=ckpt.step_index, weights=ckpt.weights, bias=ckpt.bias,
            accum_shard=prior_state.accum_shard.__class__(
                shard_id=f"wal_sync_ep{ckpt.active_epoch}", section_id="corridor", rule_epoch=ckpt.active_epoch,
                feature_dim=ckpt.feature_dim, active_count=0, masked_count=0, energy_sum_dec="0",
                weight_sum_dec="0", loss_sum_dec="0", bias_grad_dec="0",
                grad_sums_dec=tuple("0" for _ in range(ckpt.feature_dim)),
            ),
        )

    @staticmethod
    def _row_to_eval_round(row: sqlite3.Row) -> EvalRoundStatus:
        sections = tuple(str(s) for s in json.loads(row["sections_json"])) if row["sections_json"] else ()
        return EvalRoundStatus(
            corridor_id=str(row["corridor_id"]), round_id=str(row["round_id"]),
            rule_epoch=int(row["rule_epoch"]), cutoff_ts=int(row["cutoff_ts"]),
            expected_batches=int(row["expected_batches"]), staged_batches=int(row["staged_batches"]),
            status=str(row["status"]),
            lock_rev=int(row["lock_rev"]) if row["lock_rev"] is not None else None,
            sections=sections, created_at=float(row["created_at"]),
            finalized_at=float(row["finalized_at"]) if row["finalized_at"] is not None else None,
        )

    def _fetch_eval_round_row(self, corridor_id: str, round_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM corridor_eval_rounds WHERE corridor_id = ? AND round_id = ?;",
            (corridor_id, round_id),
        ).fetchone()

    @_serialized
    def stage_round_batch(
        self,
        corridor_id: str,
        round_id: str,
        batch_id: str,
        idempotency_key: str,
        rule_epoch: int,
        cutoff_ts: int,
        expected_batches: int,
        pulses_payload: Sequence[dict[str, Any]],
    ) -> RoundStageReceipt:
        """Stage one split batch of an evaluation round without touching posted totals.

        Staging is idempotent on `idempotency_key`, fences stale rule epochs, and
        seals the round once every expected batch has arrived (in any order).
        """
        if not round_id or not batch_id:
            raise ValueError("round_id and batch_id must be non-empty")
        if int(expected_batches) < 1:
            raise ValueError("expected_batches must be >= 1")
        now = time.time()
        payload = [dict(item) for item in pulses_payload]
        digest = _stable_digest({
            "corridor_id": corridor_id, "round_id": round_id, "batch_id": batch_id,
            "rule_epoch": int(rule_epoch), "cutoff_ts": int(cutoff_ts), "pulses": payload,
        })
        pulses_json = json.dumps(payload, sort_keys=True)

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ckpt = self._require_checkpoint(corridor_id)
            if int(ckpt["active_epoch"]) != int(rule_epoch):
                raise VersionFenceError(
                    f"Batch epoch {rule_epoch} fenced by active epoch {ckpt['active_epoch']}"
                )

            prior = self._conn.execute(
                "SELECT * FROM round_staged_batches WHERE idempotency_key = ?;", (idempotency_key,)
            ).fetchone()
            if prior is not None:
                if str(prior["payload_digest"]) != digest:
                    raise IdempotencyConflictError(
                        f"Idempotency key {idempotency_key} reused with conflicting payload"
                    )
                round_row = self._fetch_eval_round_row(corridor_id, round_id)
                if round_row is None:
                    raise KeyError(f"Unknown eval round: {round_id}")
                self._conn.execute("COMMIT;")
                return RoundStageReceipt(
                    corridor_id=corridor_id, round_id=round_id, batch_id=str(prior["batch_id"]),
                    idempotency_key=idempotency_key, rule_epoch=int(prior["rule_epoch"]),
                    staged_batches=int(round_row["staged_batches"]),
                    expected_batches=int(round_row["expected_batches"]),
                    round_status=str(round_row["status"]), payload_digest=str(prior["payload_digest"]),
                    deduplicated=True,
                )

            clash = self._conn.execute(
                "SELECT 1 FROM round_staged_batches WHERE corridor_id = ? AND round_id = ? AND batch_id = ?;",
                (corridor_id, round_id, batch_id),
            ).fetchone()
            if clash is not None:
                raise IdempotencyConflictError(
                    f"Batch {batch_id} already staged under a different idempotency key"
                )

            round_row = self._fetch_eval_round_row(corridor_id, round_id)
            if round_row is None:
                self._conn.execute(
                    "INSERT INTO corridor_eval_rounds (corridor_id, round_id, rule_epoch, cutoff_ts, expected_batches, staged_batches, status, created_at) VALUES (?, ?, ?, ?, ?, 0, 'OPEN', ?);",
                    (corridor_id, round_id, int(rule_epoch), int(cutoff_ts), int(expected_batches), now),
                )
                staged_so_far = 0
            else:
                if int(round_row["expected_batches"]) != int(expected_batches):
                    raise ValueError(
                        f"expected_batches mismatch: round={round_row['expected_batches']} incoming={expected_batches}"
                    )
                if int(round_row["rule_epoch"]) != int(rule_epoch) or int(round_row["cutoff_ts"]) != int(cutoff_ts):
                    raise ValueError("Round rule_epoch/cutoff_ts mismatch with staged round")
                if str(round_row["status"]) in {"SEALED", "FINALIZED"}:
                    raise VersionFenceError(
                        f"Round {round_id} already {round_row['status']}; late batch {batch_id} rejected"
                    )
                staged_so_far = int(round_row["staged_batches"])

            self._conn.execute(
                "INSERT INTO round_staged_batches (corridor_id, round_id, batch_id, idempotency_key, rule_epoch, payload_digest, pulses_json, pulse_count, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'STAGED', ?);",
                (corridor_id, round_id, batch_id, idempotency_key, int(rule_epoch), digest, pulses_json, len(payload), now),
            )
            staged_now = staged_so_far + 1
            round_status = "SEALED" if staged_now >= int(expected_batches) else "OPEN"
            self._conn.execute(
                "UPDATE corridor_eval_rounds SET staged_batches = ?, status = ? WHERE corridor_id = ? AND round_id = ?;",
                (staged_now, round_status, corridor_id, round_id),
            )
            self._conn.execute("COMMIT;")
            return RoundStageReceipt(
                corridor_id=corridor_id, round_id=round_id, batch_id=batch_id,
                idempotency_key=idempotency_key, rule_epoch=int(rule_epoch),
                staged_batches=staged_now, expected_batches=int(expected_batches),
                round_status=round_status, payload_digest=digest, deduplicated=False,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_serialized
    def fetch_staged_round_batch(
        self,
        corridor_id: str,
        round_id: str,
        after_batch_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch the next staged batch in deterministic batch_id order (keyset pagination)."""
        if after_batch_id is None:
            row = self._conn.execute(
                "SELECT * FROM round_staged_batches WHERE corridor_id = ? AND round_id = ? ORDER BY batch_id ASC LIMIT 1;",
                (corridor_id, round_id),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM round_staged_batches WHERE corridor_id = ? AND round_id = ? AND batch_id > ? ORDER BY batch_id ASC LIMIT 1;",
                (corridor_id, round_id, after_batch_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "corridor_id": str(row["corridor_id"]),
            "round_id": str(row["round_id"]),
            "batch_id": str(row["batch_id"]),
            "rule_epoch": int(row["rule_epoch"]),
            "payload_digest": str(row["payload_digest"]),
            "pulse_count": int(row["pulse_count"]),
            "pulses": json.loads(row["pulses_json"]),
        }

    @_serialized
    def finalize_eval_round(
        self,
        corridor_id: str,
        round_id: str,
        expected_lock_rev: int,
        rule_epoch: int,
        next_weights: Sequence[float],
        next_bias: float,
        next_step: int,
        active_delta: int,
        energy_delta_dec: str,
        shard_payload: dict[str, Any],
        sections: Sequence[str],
    ) -> RoundFinalizeReceipt:
        """Atomically post a sealed evaluation round as one ledger commit.

        Incomplete rounds are rejected so the ledger never exposes half-round
        results; repeated finalization of the same round is deduplicated.
        """
        now = time.time()
        digest = _stable_digest({
            "corridor_id": corridor_id, "round_id": round_id, "rule_epoch": int(rule_epoch),
            "next_weights": [float(v) for v in next_weights], "next_bias": float(next_bias),
            "next_step": int(next_step), "active_delta": int(active_delta),
            "energy_delta_dec": str(energy_delta_dec),
        })
        weights_json = json.dumps([float(v) for v in next_weights])
        shard_json = json.dumps(shard_payload, sort_keys=True)
        sections_json = json.dumps(sorted({str(s) for s in sections}))

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            round_row = self._fetch_eval_round_row(corridor_id, round_id)
            if round_row is None:
                raise KeyError(f"Unknown eval round: {round_id}")
            if str(round_row["status"]) == "FINALIZED":
                if str(round_row["payload_digest"]) != digest:
                    raise IdempotencyConflictError(
                        f"Round {round_id} already finalized with a different payload"
                    )
                self._conn.execute("COMMIT;")
                return RoundFinalizeReceipt(
                    corridor_id=corridor_id, round_id=round_id, rule_epoch=int(round_row["rule_epoch"]),
                    lock_rev=int(round_row["lock_rev"]), payload_digest=str(round_row["payload_digest"]),
                    active_count=int(active_delta), energy_sum_dec=str(energy_delta_dec),
                    status="FINALIZED", deduplicated=True,
                )
            if str(round_row["status"]) != "SEALED" or int(round_row["staged_batches"]) < int(round_row["expected_batches"]):
                raise VersionFenceError(
                    f"Round {round_id} incomplete: staged {round_row['staged_batches']}/{round_row['expected_batches']}"
                )

            ckpt = self._require_checkpoint(corridor_id)
            if int(ckpt["active_epoch"]) != int(rule_epoch):
                raise VersionFenceError(
                    f"Round epoch {rule_epoch} fenced by active epoch {ckpt['active_epoch']}"
                )
            if int(ckpt["lock_rev"]) != int(expected_lock_rev):
                raise OptimisticLockError(
                    f"Lock mismatch: expected={expected_lock_rev} actual={ckpt['lock_rev']}"
                )
            if len(next_weights) != int(ckpt["feature_dim"]):
                raise ValueError("next_weights dimension mismatch")

            with localcontext() as ctx:
                ctx.prec = _WAL_DECIMAL_PREC
                new_energy = str(Decimal(str(ckpt["net_energy_dec"])) + Decimal(energy_delta_dec))
            new_active = int(ckpt["active_count"]) + int(active_delta)
            next_rev = int(ckpt["lock_rev"]) + 1

            self._conn.execute(
                "UPDATE corridor_checkpoints SET lock_rev = ?, step_index = ?, weights_json = ?, bias = ?, net_energy_dec = ?, active_count = ?, updated_at = ? WHERE corridor_id = ?;",
                (next_rev, int(next_step), weights_json, float(next_bias), new_energy, new_active, now, corridor_id),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO epoch_anchor_snapshots (corridor_id, rule_epoch, step_index, weights_json, bias, net_energy_dec, active_count) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (corridor_id, int(rule_epoch), int(next_step), weights_json, float(next_bias), new_energy, new_active),
            )
            self._conn.execute(
                "INSERT INTO shard_commit_ledger (idempotency_key, corridor_id, shard_id, rule_epoch, lock_rev, payload_digest, active_count, energy_sum_dec, shard_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?);",
                (f"evalround:{corridor_id}:{round_id}", corridor_id, f"round:{round_id}", int(rule_epoch), next_rev, digest, int(active_delta), str(energy_delta_dec), shard_json, now),
            )
            self._conn.execute(
                "UPDATE corridor_eval_rounds SET status = 'FINALIZED', payload_digest = ?, lock_rev = ?, sections_json = ?, finalized_at = ? WHERE corridor_id = ? AND round_id = ?;",
                (digest, next_rev, sections_json, now, corridor_id, round_id),
            )
            # Drop staged pulse payloads to bound storage while keeping the
            # idempotency key + digest receipts so same-round retries dedup.
            self._conn.execute(
                "UPDATE round_staged_batches SET pulses_json = '[]', status = 'FINALIZED' WHERE corridor_id = ? AND round_id = ?;",
                (corridor_id, round_id),
            )
            self._conn.execute("COMMIT;")
            return RoundFinalizeReceipt(
                corridor_id=corridor_id, round_id=round_id, rule_epoch=int(rule_epoch),
                lock_rev=next_rev, payload_digest=digest, active_count=int(active_delta),
                energy_sum_dec=str(energy_delta_dec), status="FINALIZED", deduplicated=False,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_serialized
    def get_eval_round_status(self, corridor_id: str, round_id: str) -> EvalRoundStatus:
        """Fetch lifecycle status of one evaluation round."""
        row = self._fetch_eval_round_row(corridor_id, round_id)
        if row is None:
            raise KeyError(f"Unknown eval round: {round_id}")
        return self._row_to_eval_round(row)

    @_serialized
    def list_eval_rounds(self, corridor_id: str | None = None, status: str | None = None) -> list[EvalRoundStatus]:
        """List evaluation rounds, optionally filtered by corridor and status."""
        query = "SELECT * FROM corridor_eval_rounds"
        clauses, params = [], []
        if corridor_id is not None:
            clauses.append("corridor_id = ?")
            params.append(corridor_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at ASC, round_id ASC;"
        return [self._row_to_eval_round(row) for row in self._conn.execute(query, params).fetchall()]

    @_serialized
    def discard_eval_round_staging(self, corridor_id: str, round_id: str) -> EvalRoundStatus:
        """Drop an incomplete round and its staged batches without touching posted totals."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            round_row = self._fetch_eval_round_row(corridor_id, round_id)
            if round_row is None:
                raise KeyError(f"Unknown eval round: {round_id}")
            if str(round_row["status"]) == "FINALIZED":
                raise VersionFenceError(f"Round {round_id} already finalized; cannot discard staging")
            status = self._row_to_eval_round(round_row)
            self._conn.execute(
                "DELETE FROM round_staged_batches WHERE corridor_id = ? AND round_id = ?;",
                (corridor_id, round_id),
            )
            self._conn.execute(
                "DELETE FROM corridor_eval_rounds WHERE corridor_id = ? AND round_id = ?;",
                (corridor_id, round_id),
            )
            self._conn.execute("COMMIT;")
            return status
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
