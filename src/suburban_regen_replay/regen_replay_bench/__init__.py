"""Public interface for deterministic replay parity and memory probes."""

from .contracts import MemoryBenchReport, ParityAuditReport, TopologySnapshot
from .service import (
    generate_synthetic_corridor_pulses,
    iter_synthetic_corridor_pulses,
    run_streaming_bench,
    verify_replay_parity,
)

__all__ = [
    "MemoryBenchReport",
    "ParityAuditReport",
    "TopologySnapshot",
    "generate_synthetic_corridor_pulses",
    "iter_synthetic_corridor_pulses",
    "run_streaming_bench",
    "verify_replay_parity",
]
