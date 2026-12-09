"""Public interface for deterministic cross-section energy reduction."""

from .contracts import ReductionParitySummary, SectionEnergyShard
from .service import (
    SectionEnergyReducer,
    compare_reduction_shards,
    reduce_section_shards,
)

__all__ = [
    "ReductionParitySummary",
    "SectionEnergyReducer",
    "SectionEnergyShard",
    "compare_reduction_shards",
    "reduce_section_shards",
]
