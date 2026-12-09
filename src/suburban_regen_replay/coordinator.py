"""End-to-end coordinator linking intake, scaling, reduction, gating, and WAL."""

from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

from suburban_regen_replay.catenary_step_accum.contracts import AbsorberModelState, StepScheduleConfig
from suburban_regen_replay.catenary_step_accum.service import (
    accumulate_micro_slice,
    apply_accumulated_step,
    init_absorber_state,
    reset_state_for_epoch,
)
from suburban_regen_replay.coast_slot_mask.contracts import CatenaryMoments, TractionScaleRule
from suburban_regen_replay.coast_slot_mask.service import (
    fit_catenary_moments,
    merge_catenary_moments,
    normalize_surge_distribution,
    scale_pulse_batch,
)
from suburban_regen_replay.handover_signoff.contracts import SectionRoundStatus, SupplyZone
from suburban_regen_replay.handover_signoff.service import adjudicate_signable_scope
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
from suburban_regen_replay.traction_line_feed.service import (
    filter_causal_and_order,
    ingest_and_slice_corridor,
    parse_pulse_payloads,
)


class CorridorReplayCoordinator:
    """High-level coordinator propagating rules, checkpoints, and resets across modules."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.store = RailCheckpointStore(db_path=db_path)
        self._states: dict[str, AbsorberModelState] = {}
        self._round_locks: dict[str, threading.Lock] = {}
        self._round_locks_guard = threading.Lock()

    def close(self) -> None:
        """Close backing SQLite WAL store."""
        self.store.close()

    def _round_lock(self, corridor_id: str) -> threading.Lock:
        """Return the per-corridor finalization lock, creating it on demand."""
        with self._round_locks_guard:
            return self._round_locks.setdefault(corridor_id, threading.Lock())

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

    def submit_eval_batch(
        self,
        corridor_id: str,
        round_id: str,
        batch_id: str,
        pulses: Sequence[BrakingPulse],
        idempotency_key: str,
        rule_epoch: int,
        cutoff_ts: int,
        expected_batches: int,
        micro_batch_size: int = 8,
        feature_dim: int = 4,
    ) -> dict[str, Any]:
        """Stage one split batch of an evaluation round and finalize when sealed.

        Staged batches never touch posted totals, so an interrupted round leaves
        the ledger at the last finalized round. Once every expected batch has
        arrived (in any order), the round is posted atomically with weights and
        energy identical to a single whole-batch evaluation of the round.
        """
        self.ensure_corridor(corridor_id=corridor_id, feature_dim=feature_dim)
        active_rule = self.store.get_active_rule(corridor_id)
        if int(rule_epoch) != int(active_rule.rule_epoch):
            raise VersionFenceError(f"Batch epoch {rule_epoch} rejected by active epoch {active_rule.rule_epoch}")

        payloads = [pulse.to_dict() for pulse in pulses]
        receipt = self.store.stage_round_batch(
            corridor_id=corridor_id, round_id=round_id, batch_id=batch_id,
            idempotency_key=idempotency_key, rule_epoch=int(rule_epoch), cutoff_ts=int(cutoff_ts),
            expected_batches=int(expected_batches), pulses_payload=payloads,
        )
        result: dict[str, Any] = {
            "corridor_id": corridor_id, "round_id": round_id, "batch_id": receipt.batch_id,
            "staged_batches": receipt.staged_batches, "expected_batches": receipt.expected_batches,
            "round_status": receipt.round_status, "deduplicated": receipt.deduplicated,
            "finalized": False,
        }
        if receipt.round_sealed:
            finalized = self.finalize_eval_round(corridor_id, round_id, micro_batch_size=micro_batch_size)
            result.update(finalized)
        return result

    def finalize_eval_round(
        self,
        corridor_id: str,
        round_id: str,
        micro_batch_size: int = 8,
    ) -> dict[str, Any]:
        """Finalize a sealed round atomically; idempotent and safe to retry."""
        with self._round_lock(corridor_id):
            status = self.store.get_eval_round_status(corridor_id, round_id)
            if status.status == "FINALIZED":
                ckpt = self.store.get_checkpoint(corridor_id)
                return {
                    "round_status": "FINALIZED", "finalized": True, "finalize_deduplicated": True,
                    "lock_rev": status.lock_rev, "rule_epoch": status.rule_epoch,
                    "step_index": ckpt.step_index, "weights": list(ckpt.weights), "bias": ckpt.bias,
                    "net_energy_kwh": float(ckpt.net_energy_dec), "sections": list(status.sections),
                }
            if status.status != "SEALED":
                return {
                    "round_status": status.status, "finalized": False,
                    "staged_batches": status.staged_batches, "expected_batches": status.expected_batches,
                }

            ckpt = self.store.get_checkpoint(corridor_id)
            active_rule = self.store.get_active_rule(corridor_id)
            step_cfg = self._rule_to_step(active_rule, ckpt.feature_dim)
            scale_rule = self._rule_to_scale(active_rule)
            gate_policy = self._rule_to_gate(active_rule, cutoff_ts=status.cutoff_ts)

            merged_moments: CatenaryMoments | None = None
            sections: set[str] = set()
            audit_totals = {"total_raw": 0, "active_kept": 0, "coast_masked": 0, "sentinel_masked": 0, "pad_masked": 0, "future_fenced": 0}
            after: str | None = None
            while True:
                batch = self.store.fetch_staged_round_batch(corridor_id, round_id, after_batch_id=after)
                if batch is None:
                    break
                after = str(batch["batch_id"])
                pulses = parse_pulse_payloads(batch["pulses"])
                ordered, audit = filter_causal_and_order(
                    pulses, corridor_id, active_rule.rule_epoch, status.cutoff_ts, ckpt.feature_dim
                )
                audit_totals["total_raw"] += audit.total_raw
                audit_totals["active_kept"] += audit.active_kept
                audit_totals["coast_masked"] += audit.coast_masked
                audit_totals["sentinel_masked"] += audit.sentinel_masked
                audit_totals["pad_masked"] += audit.pad_masked
                audit_totals["future_fenced"] += audit.future_fenced
                sections.update(pulse.section_id for pulse in ordered)
                batch_moments = fit_catenary_moments(ordered, scale_rule, ckpt.feature_dim)
                merged_moments = (
                    batch_moments if merged_moments is None
                    else merge_catenary_moments(merged_moments, batch_moments, scale_rule.min_std_floor)
                )
            if merged_moments is None:
                merged_moments = fit_catenary_moments([], scale_rule, ckpt.feature_dim)

            state = init_absorber_state(step_cfg, ckpt.weights, ckpt.bias, ckpt.step_index)
            total_outliers = 0
            after = None
            while True:
                batch = self.store.fetch_staged_round_batch(corridor_id, round_id, after_batch_id=after)
                if batch is None:
                    break
                after = str(batch["batch_id"])
                pulses = parse_pulse_payloads(batch["pulses"])
                envelopes, _ = ingest_and_slice_corridor(
                    pulses, corridor_id, active_rule.rule_epoch, status.cutoff_ts,
                    batch_size=micro_batch_size, feature_dim=ckpt.feature_dim,
                )
                for env in envelopes:
                    scaled = scale_pulse_batch(env.pulses, moments=merged_moments, rule=scale_rule)
                    verdict = evaluate_surge_gate(env.pulses, scaled, gate_policy, env.rule_epoch, model_state=state)
                    if verdict.quarantined or not verdict.accepted:
                        raise VersionFenceError(verdict.reason)
                    total_outliers += verdict.outlier_count
                    state = accumulate_micro_slice(
                        state, apply_surge_attenuation(scaled, gate_policy, verdict), slice_id=env.slice_id
                    )

            shard_snap = state.accum_shard
            next_state, receipt = apply_accumulated_step(state, step_cfg)
            fin = self.store.finalize_eval_round(
                corridor_id=corridor_id, round_id=round_id, expected_lock_rev=ckpt.lock_rev,
                rule_epoch=active_rule.rule_epoch, next_weights=next_state.weights, next_bias=next_state.bias,
                next_step=next_state.step_index, active_delta=shard_snap.active_count,
                energy_delta_dec=shard_snap.energy_sum_dec, shard_payload=shard_snap.to_dict(),
                sections=sorted(sections),
            )
            self._states[corridor_id] = next_state
            updated = self.store.get_checkpoint(corridor_id)
            return {
                "round_status": "FINALIZED", "finalized": True,
                "finalize_deduplicated": fin.deduplicated, "lock_rev": fin.lock_rev,
                "rule_epoch": updated.active_epoch, "step_index": updated.step_index,
                "round_active_count": shard_snap.active_count, "active_count": updated.active_count,
                "round_energy_kwh": float(shard_snap.energy_sum_dec),
                "net_energy_kwh": float(updated.net_energy_dec),
                "weights": list(updated.weights), "bias": updated.bias, "loss_mse": receipt.loss_mse,
                "sections": sorted(sections), "outliers_attenuated": total_outliers, "audit": audit_totals,
            }

    def get_eval_round_status(self, corridor_id: str, round_id: str) -> dict[str, Any]:
        """Inspect the lifecycle status of one evaluation round."""
        return self.store.get_eval_round_status(corridor_id, round_id).to_dict()

    def recover_pending_rounds(
        self,
        corridor_id: str | None = None,
        micro_batch_size: int = 8,
    ) -> dict[str, Any]:
        """Re-drive sealed rounds after an interruption; open rounds stay staged.

        Posted totals always reflect the last fully finalized round; partially
        staged rounds remain invisible to the ledger until they seal.
        """
        recovered: list[dict[str, Any]] = []
        for status in self.store.list_eval_rounds(corridor_id=corridor_id, status="SEALED"):
            result = self.finalize_eval_round(status.corridor_id, status.round_id, micro_batch_size=micro_batch_size)
            if result.get("finalized"):
                recovered.append({
                    "corridor_id": status.corridor_id, "round_id": status.round_id,
                    "lock_rev": result.get("lock_rev"),
                })
        open_rounds = [
            {
                "corridor_id": status.corridor_id, "round_id": status.round_id,
                "staged_batches": status.staged_batches, "expected_batches": status.expected_batches,
            }
            for status in self.store.list_eval_rounds(corridor_id=corridor_id, status="OPEN")
        ]
        return {"recovered_rounds": recovered, "open_rounds": open_rounds}

    def build_section_round_statuses(self, corridor_id: str, round_id: str) -> list[SectionRoundStatus]:
        """Derive per-section round statuses from one corridor evaluation round."""
        status = self.store.get_eval_round_status(corridor_id, round_id)
        if status.status == "FINALIZED":
            return [
                SectionRoundStatus(section_id=section, round_id=round_id, rule_epoch=status.rule_epoch, finalized=True)
                for section in status.sections
            ]
        sections: set[str] = set()
        after: str | None = None
        while True:
            batch = self.store.fetch_staged_round_batch(corridor_id, round_id, after_batch_id=after)
            if batch is None:
                break
            after = str(batch["batch_id"])
            for payload in batch["pulses"]:
                section_id = str(payload.get("section_id", ""))
                if section_id:
                    sections.add(section_id)
        return [
            SectionRoundStatus(section_id=section, round_id=round_id, rule_epoch=status.rule_epoch, finalized=False)
            for section in sorted(sections)
        ]

    def adjudicate_handover_scope(
        self,
        zones: Sequence[SupplyZone],
        weight_sharing_groups: Sequence[Sequence[str]],
        section_rounds: Mapping[str, SectionRoundStatus] | None = None,
        corridor_round_refs: Sequence[tuple[str, str]] = (),
        target_round: str | None = None,
    ) -> dict[str, Any]:
        """Compute the system-adjudicated scope of supply zones signable now."""
        statuses: dict[str, SectionRoundStatus] = dict(section_rounds or {})
        for corridor_id, round_id in corridor_round_refs:
            for section_status in self.build_section_round_statuses(corridor_id, round_id):
                statuses[section_status.section_id] = section_status
        report = adjudicate_signable_scope(
            zones=zones,
            weight_sharing_groups=weight_sharing_groups,
            section_rounds=statuses,
            target_round=target_round,
        )
        return report.to_dict()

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
