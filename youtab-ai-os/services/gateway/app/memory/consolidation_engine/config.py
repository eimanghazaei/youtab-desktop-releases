"""Configuration for the ADR-0049 consolidation engine.

Everything that decides *behaviour* is a value here, resolved from the
environment at instance creation — never a branch keyed to a named domain
(ND-05). The consolidation threshold, the confidence curve, the per-channel
candidate counts, and the rank-fusion constants are all data, so an operator
tunes the engine without a code change and a test can add a fixture job or
weight and watch behaviour follow it.

Contract versions (ND-10) live here too. A stored provenance row carries the
major it was written at; a reader that does not support that major must fail
explicitly rather than reinterpret the row, and the version is the value it
checks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Learning-lifecycle stages (ND-03, ND-12). Ordered, and reversible: a memory
# may move back to an earlier stage, and every move is a new append-only row.
# ---------------------------------------------------------------------------

STAGE_CAPTURED = "captured"
STAGE_CONSOLIDATING = "consolidating"
STAGE_PROMOTED = "promoted"
STAGE_ARCHIVED = "archived"

LEARNING_STAGES: tuple[str, ...] = (
    STAGE_CAPTURED,
    STAGE_CONSOLIDATING,
    STAGE_PROMOTED,
    STAGE_ARCHIVED,
)

# ---------------------------------------------------------------------------
# Contract versions (ND-10). The engine writes at these majors; a consumer at a
# lower major must refuse a higher-major row, not guess.
# ---------------------------------------------------------------------------

JOB_CONTRACT_VERSION: int = 1
FUSION_CONTRACT_VERSION: int = 1


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True, slots=True)
class ConsolidationConfig:
    # ---- Episodic → semantic consolidation --------------------------------
    #: Distinct source episodes a claim needs before it is promoted to a
    #: semantic fact. The default of 2 is the line that makes "repeated"
    #: mean something: a single episode never promotes (ND core behaviour).
    min_support: int = field(
        default_factory=lambda: _env_int("MEMORY_CONSOLIDATION_MIN_SUPPORT", 2)
    )

    #: Confidence curve: ``1 - base**support``. More consistent evidence →
    #: higher confidence, asymptotically 1. ``base`` in (0, 1).
    confidence_base: float = field(
        default_factory=lambda: _env_float("MEMORY_CONSOLIDATION_CONFIDENCE_BASE", 0.5)
    )

    #: Distinct successful episodes a procedure needs before it is learned.
    procedure_min_support: int = field(
        default_factory=lambda: _env_int("MEMORY_PROCEDURE_MIN_SUPPORT", 2)
    )

    # ---- Hybrid retrieval -------------------------------------------------
    #: Candidates each channel keeps after selecting in the query, before
    #: fusion. Each channel applies scope BEFORE this limit (ND-09/ND-11).
    vector_top_n: int = field(default_factory=lambda: _env_int("MEMORY_RETRIEVAL_VECTOR_TOP_N", 50))
    lexical_top_n: int = field(
        default_factory=lambda: _env_int("MEMORY_RETRIEVAL_LEXICAL_TOP_N", 50)
    )

    #: Reciprocal-rank-fusion constant. score = Σ 1/(k + rank). Larger k
    #: flattens the contribution of top ranks.
    rrf_k: int = field(default_factory=lambda: _env_int("MEMORY_RETRIEVAL_RRF_K", 60))

    #: Post-fusion re-weight, applied ONCE after fusion (never as a pre-filter).
    recency_weight: float = field(
        default_factory=lambda: _env_float("MEMORY_RETRIEVAL_RECENCY_WEIGHT", 0.1)
    )
    importance_weight: float = field(
        default_factory=lambda: _env_float("MEMORY_RETRIEVAL_IMPORTANCE_WEIGHT", 0.1)
    )
    recency_half_life_h: float = field(
        default_factory=lambda: _env_float("MEMORY_RETRIEVAL_RECENCY_HALF_LIFE_H", 72.0)
    )

    #: Safety ceiling on the scoped candidate pull. This is NOT recency
    #: truncation — the pull is unordered-by-time and this only bounds a
    #: pathological tenant. Set high enough that ND-01/ND-11 fixtures never hit
    #: it; a real deployment pushes similarity into the query (pgvector) at the
    #: #370 embedding-space integration and drops the ceiling entirely.
    candidate_ceiling: int = field(
        default_factory=lambda: _env_int("MEMORY_RETRIEVAL_CANDIDATE_CEILING", 10000)
    )


_config: ConsolidationConfig | None = None


def get_consolidation_config() -> ConsolidationConfig:
    global _config
    if _config is None:
        _config = ConsolidationConfig()
    return _config


def reset_consolidation_config() -> None:
    """Test hook — drop the cached config so env changes are picked up."""
    global _config
    _config = None


__all__ = [
    "FUSION_CONTRACT_VERSION",
    "JOB_CONTRACT_VERSION",
    "LEARNING_STAGES",
    "STAGE_ARCHIVED",
    "STAGE_CAPTURED",
    "STAGE_CONSOLIDATING",
    "STAGE_PROMOTED",
    "ConsolidationConfig",
    "get_consolidation_config",
    "reset_consolidation_config",
]
