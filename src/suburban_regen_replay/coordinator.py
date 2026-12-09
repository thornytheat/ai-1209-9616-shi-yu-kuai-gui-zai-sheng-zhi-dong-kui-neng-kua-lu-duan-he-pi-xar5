"""End-to-end coordinator linking intake, scaling, reduction, gating, and WAL."""

from pathlib import Path
from typing import Any, Sequence

from suburban_regen_replay.catenary_step_accum.contracts import AbsorberModelState, StepScheduleConfig
from suburban_regen_replay.catenary_step_accum.service import (
    accumulate_micro_slice,
    apply_accumulated_step,
    init_absorber_state,
    reset_state_for_epoch,
)
from suburban_regen_replay.coast_slot_mask.contracts import TractionScaleRule
from suburban_regen_replay.coast_slot_mask.service import (
    fit_catenary_moments,
    normalize_surge_distribution,
    scale_pulse_batch,
)
from suburban_regen_replay.rail_ckpt_wal.contracts import (
    CorridorCheckpoint,
    OptimisticLockError,
    TractionRuleSnapshot,
    VersionFenceError,
)
from suburban_regen_replay.rail_ckpt_wal.service import RailCheckpointStore
from suburban_regen_replay.regen_replay_bench.service import (
    generate_synthetic_corridor_pulses,
    verify_replay_parity,
)
from suburban_regen_replay.surge_rail_gate.contracts import SurgeGatePolicy
from suburban_regen_replay.surge_rail_gate.service import apply_surge_attenuation, evaluate_surge_gate
from suburban_regen_replay.traction_line_feed.contracts import BrakingPulse
from suburban_regen_replay.traction_line_feed.service import ingest_and_slice_corridor


class CorridorReplayCoordinator:
    """High-level coordinator propagating rules, checkpoints, and resets across modules."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.store = RailCheckpointStore(db_path=db_path)
        self._states: dict[str, AbsorberModelState] = {}

    def close(self) -> None:
        """Close backing SQLite WAL store."""
        self.store.close()

    def _rule_to_scale(self, rule: TractionRuleSnapshot) -> TractionScaleRule:
        return TractionScaleRule(rule.rule_epoch, rule.nominal_kv, rule.min_std_floor, rule.surge_temp, rule.clamp_sigma)

    def _rule_to_step(self, rule: TractionRuleSnapshot, feature_dim: int) -> StepScheduleConfig:
        return StepScheduleConfig(rule.rule_epoch, feature_dim, rule.lr, rule.weight_decay, rule.clip_norm, rule.decay_rate)

    def _rule_to_gate(self, rule: TractionRuleSnapshot, cutoff_ts: int) -> SurgeGatePolicy:
        return SurgeGatePolicy(
            rule.rule_epoch, cutoff_ts, rule.nominal_kv, rule.max_kv_deviation,
            rule.max_surge_ratio, rule.outlier_attenuation, rule.min_active_ratio,
        )

    def ensure_corridor(
        self,
        corridor_id: str,
        feature_dim: int = 4,
        rule_snapshot: TractionRuleSnapshot | None = None,
    ) -> CorridorCheckpoint:
        """Initialize corridor in WAL if missing and synchronize model state."""
        rule = rule_snapshot or TractionRuleSnapshot(corridor_id=corridor_id, rule_epoch=1)
        ckpt = self.store.initialize_corridor(rule=rule, feature_dim=feature_dim)
        if corridor_id not in self._states:
            step_cfg = self._rule_to_step(self.store.get_active_rule(corridor_id), ckpt.feature_dim)
            self._states[corridor_id] = init_absorber_state(step_cfg, ckpt.weights, ckpt.bias, ckpt.step_index)
        return ckpt

    def process_corridor_batch(
        self,
        corridor_id: str,
        pulses: Sequence[BrakingPulse],
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        rule_epoch: int,
        cutoff_ts: int,
        micro_batch_size: int = 8,
    ) -> dict[str, Any]:
        """Run intake, masking, gating, gradient accumulation, and atomic WAL commit."""
        ckpt = self.store.get_checkpoint(corridor_id)
        active_rule = self.store.get_active_rule(corridor_id)
        if int(rule_epoch) != int(active_rule.rule_epoch):
            raise VersionFenceError(f"Batch epoch {rule_epoch} rejected by active epoch {active_rule.rule_epoch}")

        step_cfg = self._rule_to_step(active_rule, ckpt.feature_dim)
        state = self._states.get(corridor_id)
        if state is None:
            state = init_absorber_state(step_cfg, ckpt.weights, ckpt.bias, ckpt.step_index)
        else:
            state = self.store.sync_model_state_from_checkpoint(corridor_id, state)

        scale_rule = self._rule_to_scale(active_rule)
        gate_policy = self._rule_to_gate(active_rule, cutoff_ts=cutoff_ts)
        envelopes, audit = ingest_and_slice_corridor(
            pulses, corridor_id, active_rule.rule_epoch, cutoff_ts, batch_size=micro_batch_size, feature_dim=ckpt.feature_dim
        )
        moments = fit_catenary_moments([p for env in envelopes for p in env.pulses], scale_rule, ckpt.feature_dim)

        total_outliers = 0
        for env in envelopes:
            scaled = scale_pulse_batch(env.pulses, moments=moments, rule=scale_rule)
            verdict = evaluate_surge_gate(env.pulses, scaled, gate_policy, env.rule_epoch, model_state=state)
            if verdict.quarantined or not verdict.accepted:
                raise VersionFenceError(verdict.reason)
            total_outliers += verdict.outlier_count
            state = accumulate_micro_slice(state, apply_surge_attenuation(scaled, gate_policy, verdict), slice_id=env.slice_id)

        shard_snap = state.accum_shard
        next_state, receipt = apply_accumulated_step(state, step_cfg)
        ledger_rec = self.store.commit_shard_step(
            corridor_id, shard_id, idempotency_key, expected_lock_rev, active_rule.rule_epoch,
            next_state.weights, next_state.bias, next_state.step_index, shard_snap.active_count,
            shard_snap.energy_sum_dec, shard_snap.to_dict(),
        )
        if not ledger_rec.deduplicated:
            self._states[corridor_id] = next_state
        updated = self.store.get_checkpoint(corridor_id)
        return {
            "corridor_id": corridor_id, "shard_id": shard_id, "rule_epoch": updated.active_epoch,
            "lock_rev": updated.lock_rev, "deduplicated": ledger_rec.deduplicated,
            "active_kept": audit.active_kept, "coast_masked": audit.coast_masked, "future_fenced": audit.future_fenced,
            "outliers_attenuated": total_outliers, "net_energy_kwh": float(updated.net_energy_dec),
            "step_index": updated.step_index, "weights": list(updated.weights), "bias": updated.bias, "loss_mse": receipt.loss_mse,
        }

    def publish_rule_and_sync(self, rule_snapshot: TractionRuleSnapshot, expected_lock_rev: int) -> CorridorCheckpoint:
        """Publish new traction rule epoch and clear pending accumulators."""
        ckpt = self.store.publish_rule_version(rule=rule_snapshot, expected_lock_rev=expected_lock_rev)
        prior = self._states.get(rule_snapshot.corridor_id)
        if prior is not None:
            self._states[rule_snapshot.corridor_id] = reset_state_for_epoch(
                prior, ckpt.active_epoch, ckpt.weights, ckpt.bias, ckpt.step_index
            )
        return ckpt

    def rollback_corridor_rule(self, corridor_id: str, target_epoch: int, expected_lock_rev: int) -> dict[str, Any]:
        """Roll back WAL rule epoch and propagate clean weights to step accumulator."""
        ckpt = self.store.rollback_rule_version(corridor_id, target_epoch, expected_lock_rev)
        prior = self._states.get(corridor_id)
        if prior is not None:
            self._states[corridor_id] = reset_state_for_epoch(
                prior, ckpt.active_epoch, ckpt.weights, ckpt.bias, ckpt.step_index
            )
        return {
            "corridor_id": corridor_id, "active_epoch": ckpt.active_epoch, "lock_rev": ckpt.lock_rev,
            "step_index": ckpt.step_index, "weights": list(ckpt.weights), "bias": ckpt.bias,
            "net_energy_kwh": float(ckpt.net_energy_dec),
        }

    def retract_corridor_shard(self, corridor_id: str, shard_id: str, expected_lock_rev: int) -> dict[str, Any]:
        """Retract a late committed shard and return updated corridor totals."""
        rec = self.store.retract_late_shard(corridor_id, shard_id, expected_lock_rev)
        ckpt = self.store.get_checkpoint(corridor_id)
        return {
            "corridor_id": corridor_id, "retracted_shard_id": rec.shard_id, "status": rec.status,
            "lock_rev": ckpt.lock_rev, "active_count": ckpt.active_count, "net_energy_kwh": float(ckpt.net_energy_dec),
        }

    def get_corridor_state(self, corridor_id: str) -> dict[str, Any]:
        """Inspect persisted checkpoint, active rule, and ledger summary."""
        ckpt = self.store.get_checkpoint(corridor_id)
        rule = self.store.get_active_rule(corridor_id)
        return {
            "corridor_id": corridor_id, "active_epoch": ckpt.active_epoch, "lock_rev": ckpt.lock_rev,
            "step_index": ckpt.step_index, "journal_mode": ckpt.journal_mode, "active_count": ckpt.active_count,
            "net_energy_kwh": float(ckpt.net_energy_dec), "weights": list(ckpt.weights), "bias": ckpt.bias,
            "rule_params": rule.to_params_dict(), "ledger_entries": len(self.store.list_ledger_records(corridor_id)),
        }

    def run_demo_workflow(self) -> dict[str, Any]:
        """Execute representative corridor batching, retraction, and rollback demo."""
        corridor_id, cutoff = "line_s1_east", 1700001000
        ckpt = self.ensure_corridor(corridor_id=corridor_id, feature_dim=4)
        pulses_a = generate_synthetic_corridor_pulses(24, 4, seed=11, base_offset=250000.0, cutoff_ts=cutoff)
        pulses_b = generate_synthetic_corridor_pulses(12, 4, seed=29, base_offset=250000.0, cutoff_ts=cutoff)
        res_a = self.process_corridor_batch(corridor_id, pulses_a, "shard_east_01", "demo-key-001", ckpt.lock_rev, 1, cutoff, 6)
        res_b = self.process_corridor_batch(corridor_id, pulses_b, "shard_east_02", "demo-key-002", res_a["lock_rev"], 1, cutoff, 4)
        retract_res = self.retract_corridor_shard(corridor_id, "shard_east_02", res_b["lock_rev"])
        ckpt_v2 = self.publish_rule_and_sync(TractionRuleSnapshot(corridor_id=corridor_id, rule_epoch=2, lr=0.06), retract_res["lock_rev"])
        rollback_res = self.rollback_corridor_rule(corridor_id, target_epoch=1, expected_lock_rev=ckpt_v2.lock_rev)
        return {"corridor_id": corridor_id, "batch_a": res_a, "after_retract": retract_res, "after_rollback": rollback_res, "final_state": self.get_corridor_state(corridor_id)}

    def run_fault_replay_suite(self) -> dict[str, Any]:
        """Execute adversarial numerical parity, stability, and concurrency checks."""
        corridor_id, cutoff = "fault_corridor", 1700001000
        pulses = generate_synthetic_corridor_pulses(36, 4, seed=77, base_offset=1e9, cutoff_ts=cutoff)
        parity = verify_replay_parity(
            pulses, corridor_id, TractionScaleRule(1), StepScheduleConfig(1, 4), SurgeGatePolicy(1, cutoff), micro_batch_size=5
        )
        extreme_weights = normalize_surge_distribution([1e9, -1e9, 1e9 - 2.0])
        surge_safe = all(0.0 <= w <= 1.0 for w in extreme_weights) and abs(sum(extreme_weights) - 1.0) < 1e-12
        ckpt = self.ensure_corridor(corridor_id=corridor_id, feature_dim=4)
        lock_rejected = False
        try:
            self.process_corridor_batch(corridor_id, pulses[:8], "bad_lock_shard", "fault-lock-1", ckpt.lock_rev + 99, 1, cutoff)
        except OptimisticLockError:
            lock_rejected = True

        return {
            "passed": parity.exact_parity and surge_safe and lock_rejected,
            "parity_exact": parity.exact_parity,
            "max_weight_diff": parity.max_weight_diff,
            "max_bias_diff": parity.max_bias_diff,
            "max_energy_diff": parity.max_energy_diff,
            "surge_distribution_safe": surge_safe,
            "optimistic_lock_enforced": lock_rejected,
            "topologies_checked": [t.mode_name for t in parity.topologies],
        }
