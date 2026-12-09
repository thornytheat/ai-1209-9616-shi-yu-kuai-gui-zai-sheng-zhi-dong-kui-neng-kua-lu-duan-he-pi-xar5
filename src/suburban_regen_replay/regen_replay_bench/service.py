"""Multi-topology deterministic replay parity verifier and tracemalloc probe."""

import random
import time
import tracemalloc
from typing import Iterator, Sequence

from suburban_regen_replay.catenary_step_accum.contracts import AbsorberModelState, StepScheduleConfig
from suburban_regen_replay.catenary_step_accum.service import (
    accumulate_micro_slice,
    apply_accumulated_step,
    compute_pulse_gradients,
    init_absorber_state,
    merge_accumulated_shards,
)
from suburban_regen_replay.coast_slot_mask.contracts import CatenaryMoments, TractionScaleRule
from suburban_regen_replay.coast_slot_mask.service import (
    fit_catenary_moments,
    merge_catenary_moments,
    scale_pulse_batch,
)
from suburban_regen_replay.regen_energy_sum.contracts import SectionEnergyShard
from suburban_regen_replay.regen_energy_sum.service import SectionEnergyReducer, reduce_section_shards
from suburban_regen_replay.surge_rail_gate.contracts import SurgeGatePolicy
from suburban_regen_replay.surge_rail_gate.service import apply_surge_attenuation, evaluate_surge_gate
from suburban_regen_replay.traction_line_feed.contracts import BrakingPulse
from suburban_regen_replay.traction_line_feed.service import ingest_and_slice_corridor, partition_by_section

from .contracts import MemoryBenchReport, ParityAuditReport, TopologySnapshot

_SUBSTATIONS = ("sub_east_01", "sub_east_02", "sub_west_01", "sub_west_02")
_SECTIONS = ("sec_alpha", "sec_beta", "sec_gamma")


def iter_synthetic_corridor_pulses(
    num_items: int,
    feature_dim: int = 4,
    seed: int = 42,
    base_offset: float = 0.0,
    include_coasting: bool = True,
    cutoff_ts: int = 1700001000,
) -> Iterator[BrakingPulse]:
    """Stream deterministic synthetic rail regenerative braking pulses."""
    rng = random.Random(seed)
    for idx in range(num_items):
        is_coast = include_coasting and (idx % 7 == 0)
        amps = 0.0 if is_coast else rng.uniform(110.0, 520.0)
        yield BrakingPulse(
            substation_id=_SUBSTATIONS[idx % len(_SUBSTATIONS)],
            section_id=_SECTIONS[(idx // 2) % len(_SECTIONS)],
            train_run_id=f"run_{100 + (idx % 12)}",
            slot_seq=idx,
            interval_ts=cutoff_ts - max(1, num_items - idx),
            catenary_kv=25.0 + rng.uniform(-1.6, 2.2),
            regen_amps=amps,
            dwell_sec=0.0 if is_coast else rng.uniform(6.0, 28.0),
            coast_flag=is_coast,
            absorber_feats=tuple(base_offset + rng.uniform(-2.5, 3.5) + 0.15 * d for d in range(feature_dim)),
            target_absorb_kwh=0.0 if is_coast else (12.0 + 0.04 * amps + rng.uniform(-1.5, 1.5)),
            feed_status="COAST" if is_coast else "ACTIVE",
        )


def generate_synthetic_corridor_pulses(
    num_items: int,
    feature_dim: int = 4,
    seed: int = 42,
    base_offset: float = 0.0,
    include_coasting: bool = True,
    cutoff_ts: int = 1700001000,
) -> list[BrakingPulse]:
    """Materialize a list of deterministic synthetic braking pulses."""
    return list(iter_synthetic_corridor_pulses(num_items, feature_dim, seed, base_offset, include_coasting, cutoff_ts))


def _run_slice_topology(
    mode_name: str,
    pulses: Sequence[BrakingPulse],
    corridor_id: str,
    scale_rule: TractionScaleRule,
    step_config: StepScheduleConfig,
    gate_policy: SurgeGatePolicy,
    batch_size: int,
    pad_last_slice: bool = False,
) -> TopologySnapshot:
    envelopes, _ = ingest_and_slice_corridor(
        pulses, corridor_id, scale_rule.rule_epoch, gate_policy.cutoff_ts,
        batch_size=batch_size, feature_dim=step_config.feature_dim, pad_last_slice=pad_last_slice,
    )
    moments = fit_catenary_moments([p for env in envelopes for p in env.pulses], scale_rule, step_config.feature_dim)
    model_state = init_absorber_state(step_config)
    for env in envelopes:
        scaled = scale_pulse_batch(env.pulses, moments=moments, rule=scale_rule)
        verdict = evaluate_surge_gate(env.pulses, scaled, gate_policy, env.rule_epoch, model_state=model_state)
        gated = apply_surge_attenuation(scaled, policy=gate_policy, verdict=verdict)
        model_state = accumulate_micro_slice(model_state, gated, slice_id=env.slice_id)

    net_energy, active_cnt = model_state.accum_shard.net_energy_kwh, model_state.accum_shard.active_count
    next_state, receipt = apply_accumulated_step(model_state, step_config)
    return TopologySnapshot(mode_name, active_cnt, net_energy, next_state.weights, next_state.bias, receipt.loss_mse)


def _run_multi_section_topology(
    pulses: Sequence[BrakingPulse],
    corridor_id: str,
    scale_rule: TractionScaleRule,
    step_config: StepScheduleConfig,
    gate_policy: SurgeGatePolicy,
) -> TopologySnapshot:
    grouped, _ = partition_by_section(pulses, corridor_id, scale_rule.rule_epoch, gate_policy.cutoff_ts, step_config.feature_dim)
    if not grouped:
        state, receipt = apply_accumulated_step(init_absorber_state(step_config), step_config)
        return TopologySnapshot("multi_section", 0, 0.0, state.weights, state.bias, receipt.loss_mse)

    sec_names = sorted(grouped.keys())
    merged_moments: CatenaryMoments | None = None
    for sec in sec_names:
        sec_m = fit_catenary_moments(grouped[sec], rule=scale_rule, feature_dim=step_config.feature_dim)
        merged_moments = sec_m if merged_moments is None else merge_catenary_moments(merged_moments, sec_m, scale_rule.min_std_floor)
    assert merged_moments is not None

    model_state = init_absorber_state(step_config)
    section_shards: list[SectionEnergyShard] = []
    for sec in sec_names:
        sec_pulses = grouped[sec]
        scaled = scale_pulse_batch(sec_pulses, moments=merged_moments, rule=scale_rule)
        verdict = evaluate_surge_gate(sec_pulses, scaled, gate_policy, scale_rule.rule_epoch, model_state=model_state)
        gated = apply_surge_attenuation(scaled, policy=gate_policy, verdict=verdict)
        reducer = SectionEnergyReducer(rule_epoch=scale_rule.rule_epoch, feature_dim=step_config.feature_dim)
        for item in gated:
            g_vec, b_grad, loss = compute_pulse_gradients(item, weights=model_state.weights, bias=model_state.bias)
            reducer.add_scaled_pulse(item, grad_vec=g_vec, bias_grad=b_grad, sample_loss=loss)
        section_shards.append(reducer.snapshot(shard_id=f"shard_{sec}", section_id=sec))

    corridor_shard = reduce_section_shards(section_shards, scale_rule.rule_epoch, step_config.feature_dim)
    model_state = merge_accumulated_shards(model_state, [corridor_shard])
    net_energy, active_cnt = model_state.accum_shard.net_energy_kwh, model_state.accum_shard.active_count
    next_state, receipt = apply_accumulated_step(model_state, step_config)
    return TopologySnapshot("multi_section", active_cnt, net_energy, next_state.weights, next_state.bias, receipt.loss_mse)


def verify_replay_parity(
    pulses: Sequence[BrakingPulse],
    corridor_id: str,
    scale_rule: TractionScaleRule,
    step_config: StepScheduleConfig,
    gate_policy: SurgeGatePolicy,
    micro_batch_size: int = 4,
    seed: int = 17,
    tolerance: float = 1e-11,
) -> ParityAuditReport:
    """Verify numerical parity across single, micro, full, shuffled, shard, and pad."""
    shuffled = list(pulses)
    random.Random(seed).shuffle(shuffled)
    topologies = (
        _run_slice_topology("single_item", pulses, corridor_id, scale_rule, step_config, gate_policy, 1),
        _run_slice_topology("micro_batch", pulses, corridor_id, scale_rule, step_config, gate_policy, micro_batch_size),
        _run_slice_topology("full_batch", pulses, corridor_id, scale_rule, step_config, gate_policy, max(1, len(pulses))),
        _run_slice_topology("shuffled", shuffled, corridor_id, scale_rule, step_config, gate_policy, micro_batch_size),
        _run_slice_topology("padded", pulses, corridor_id, scale_rule, step_config, gate_policy, max(2, micro_batch_size), True),
        _run_multi_section_topology(shuffled, corridor_id, scale_rule, step_config, gate_policy),
    )

    base = topologies[0]
    max_w_diff, max_b_diff, max_e_diff, all_active_match = 0.0, 0.0, 0.0, True
    for snap in topologies[1:]:
        all_active_match = all_active_match and (snap.active_count == base.active_count)
        if base.weights:
            max_w_diff = max(max_w_diff, max(abs(a - b) for a, b in zip(base.weights, snap.weights)))
        max_b_diff = max(max_b_diff, abs(base.bias - snap.bias))
        max_e_diff = max(max_e_diff, abs(base.net_energy_kwh - snap.net_energy_kwh))

    exact_parity = all_active_match and max_w_diff <= tolerance and max_b_diff <= tolerance and max_e_diff <= tolerance
    return ParityAuditReport(
        corridor_id=corridor_id, rule_epoch=scale_rule.rule_epoch, baseline_mode=base.mode_name,
        max_weight_diff=max_w_diff, max_bias_diff=max_b_diff, max_energy_diff=max_e_diff,
        exact_parity=exact_parity, topologies=topologies,
    )


def _stream_reduce_probe(
    items_count: int,
    feature_dim: int,
    batch_size: int,
    seed: int,
    warmup_items: int = 1024,
) -> tuple[float, float, int]:
    """Execute bounded-memory streaming reduction and return elapsed, p95, peak bytes."""
    rule, cfg, cutoff_ts = TractionScaleRule(rule_epoch=1), StepScheduleConfig(rule_epoch=1, feature_dim=feature_dim), 1700005000
    anchor_pulses = generate_synthetic_corridor_pulses(min(32, items_count), feature_dim, seed, cutoff_ts=cutoff_ts)
    moments = fit_catenary_moments(anchor_pulses, rule=rule, feature_dim=feature_dim)
    state: AbsorberModelState = init_absorber_state(cfg)

    # Untraced warmup through the identical streaming path: primes interpreter
    # free lists to steady state so the traced peak below reflects the fixed
    # O(batch_size) footprint instead of one-time allocator growth.
    warm_chunk: list[BrakingPulse] = []
    for pulse in iter_synthetic_corridor_pulses(warmup_items, feature_dim, seed, cutoff_ts=cutoff_ts):
        warm_chunk.append(pulse)
        if len(warm_chunk) >= batch_size:
            state = accumulate_micro_slice(state, scale_pulse_batch(warm_chunk, moments, rule), slice_id="bench_warmup")
            warm_chunk.clear()
    if warm_chunk:
        state = accumulate_micro_slice(state, scale_pulse_batch(warm_chunk, moments, rule), slice_id="bench_warmup_tail")
        warm_chunk.clear()
    state = init_absorber_state(cfg)

    tracemalloc.start()
    t0 = time.perf_counter()
    slice_durations: list[float] = []
    chunk: list[BrakingPulse] = []
    for pulse in iter_synthetic_corridor_pulses(items_count, feature_dim, seed, cutoff_ts=cutoff_ts):
        chunk.append(pulse)
        if len(chunk) >= batch_size:
            s0 = time.perf_counter()
            state = accumulate_micro_slice(state, scale_pulse_batch(chunk, moments, rule), slice_id="bench_chunk")
            if len(slice_durations) < 128:
                slice_durations.append((time.perf_counter() - s0) * 1000.0)
            chunk.clear()
    if chunk:
        s0 = time.perf_counter()
        state = accumulate_micro_slice(state, scale_pulse_batch(chunk, moments, rule), slice_id="bench_tail")
        if len(slice_durations) < 128:
            slice_durations.append((time.perf_counter() - s0) * 1000.0)
        chunk.clear()

    apply_accumulated_step(state, cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    slice_durations.sort()
    p95_ms = slice_durations[min(len(slice_durations) - 1, int(0.95 * len(slice_durations)))] if slice_durations else 0.0
    return elapsed_ms, p95_ms, peak_bytes


def run_streaming_bench(
    items_count: int = 800,
    feature_dim: int = 4,
    batch_size: int = 16,
    seed: int = 42,
) -> MemoryBenchReport:
    """Measure O(N) runtime and O(1) bounded memory growth across two scales.

    The probe compares the baseline train count against a 4x train count at an
    unchanged batch size; peak traced memory must stay within 2x.
    """
    items_count = max(16, items_count)
    small_count = max(8, items_count // 4)
    _, _, small_peak = _stream_reduce_probe(small_count, feature_dim, batch_size, seed)
    elapsed_ms, p95_ms, large_peak = _stream_reduce_probe(items_count, feature_dim, batch_size, seed)
    ratio = float(large_peak) / float(max(small_peak, 1))
    throughput = float(items_count) / max(elapsed_ms / 1000.0, 1e-6)
    return MemoryBenchReport(
        items_count=items_count, batch_size=batch_size, feature_dim=feature_dim,
        elapsed_ms=round(elapsed_ms, 3), throughput_items_per_sec=round(throughput, 1),
        p95_slice_ms=round(p95_ms, 4), peak_traced_bytes=large_peak,
        small_peak_bytes=small_peak, memory_growth_ratio=round(ratio, 3), linear_bounded=ratio <= 2.0,
    )
