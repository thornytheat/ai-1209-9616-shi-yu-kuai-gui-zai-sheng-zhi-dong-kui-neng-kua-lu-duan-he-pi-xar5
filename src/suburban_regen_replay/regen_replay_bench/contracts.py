"""Contracts for multi-topology deterministic replay parity and memory probes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TopologySnapshot:
    """Result metrics from executing one batch/shard execution topology."""

    mode_name: str
    active_count: int
    net_energy_kwh: float
    weights: tuple[float, ...]
    bias: float
    loss_mse: float


@dataclass(frozen=True)
class ParityAuditReport:
    """Parity verification report across single, micro, full, shuffled, shard, and pad."""

    corridor_id: str
    rule_epoch: int
    baseline_mode: str
    max_weight_diff: float
    max_bias_diff: float
    max_energy_diff: float
    exact_parity: bool
    topologies: tuple[TopologySnapshot, ...]


@dataclass(frozen=True)
class MemoryBenchReport:
    """Throughput, latency, and tracemalloc footprint probe result."""

    items_count: int
    batch_size: int
    feature_dim: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_slice_ms: float
    peak_traced_bytes: int
    small_peak_bytes: int
    memory_growth_ratio: float
    linear_bounded: bool
