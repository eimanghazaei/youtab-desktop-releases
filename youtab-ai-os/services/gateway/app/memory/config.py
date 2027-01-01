"""Memory subsystem configuration.

All knobs are environment-driven so that operators can tune the substrate
without code changes. Defaults are conservative and CPU-friendly.

Note on ``default_factory``: env vars are resolved *at instance creation*,
not at class definition. This lets tests use ``monkeypatch.setenv`` and
re-create the singleton without restarting the interpreter.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from app.core.limits_policy import resolve_float_required, resolve_int_required


def _env(name: str, default: str) -> str:
    """String settings. An empty value means "unset", not "the empty string".

    A declared-but-unset compose variable arrives as ``""``, and an empty
    embedding provider or collection name is never what anybody meant.
    """
    raw = os.getenv(name, "")
    return raw.strip() or default


def _env_int(name: str, default: int) -> int:
    """Numeric settings, via the shared resolver.

    This used to be ``int(os.getenv(name, str(default)))``, with no error
    handling at all — so a declared-but-empty variable raised
    ``ValueError: invalid literal for int() with base 10: ''`` while
    constructing :class:`MemoryConfig`, which happens at import of the memory
    subsystem. In other words: declaring any of these names in compose without
    also giving it a value would have stopped the gateway booting. That is the
    precise hazard behind the rule that a variable must be verified in BOTH
    directions — declared so it reaches the container, AND empty-safe once it
    does.
    """
    return resolve_int_required(name, default=default, constant=name, module="app.memory.config")


def _env_float(name: str, default: float) -> float:
    """See :func:`_env_int` — same defect, same fix."""
    return resolve_float_required(name, default=default, constant=name, module="app.memory.config")


def _limit_candidate_pool() -> int:
    """The recall candidate pool authority, from app.memory.limits.

    Imported lazily to keep this module free of an import cycle: limits.py is a
    leaf and config.py is imported by almost everything in the subsystem.
    """
    from app.memory.limits import MAX_RECALL_CANDIDATE_POOL

    return MAX_RECALL_CANDIDATE_POOL


def _limit_final_k() -> int:
    """The recall result-count authority, from app.memory.limits."""
    from app.memory.limits import MAX_RECALL_FINAL_K

    return MAX_RECALL_FINAL_K


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    # ---- Embeddings ----------------------------------------------------------
    embedding_provider: str = field(
        default_factory=lambda: _env("MEMORY_EMBEDDING_PROVIDER", "fastembed")
    )
    embedding_model: str = field(
        default_factory=lambda: _env("MEMORY_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    embedding_dim: int = field(default_factory=lambda: _env_int("MEMORY_EMBEDDING_DIM", 384))
    embedding_cache_size: int = field(
        default_factory=lambda: _env_int("MEMORY_EMBEDDING_CACHE", 4096)
    )

    # ---- Retrieval scoring (Generative Agents formulation) -------------------
    alpha_relevance: float = field(default_factory=lambda: _env_float("MEMORY_ALPHA", 1.0))
    beta_recency: float = field(default_factory=lambda: _env_float("MEMORY_BETA", 1.0))
    gamma_importance: float = field(default_factory=lambda: _env_float("MEMORY_GAMMA", 1.0))
    delta_over_recall: float = field(default_factory=lambda: _env_float("MEMORY_DELTA", 0.2))

    # Per-kind half-life (hours). exp(-Δt/τ) decays the recency signal.
    recency_half_life_working_h: float = 0.5
    recency_half_life_short_term_h: float = 4.0
    recency_half_life_episodic_h: float = 72.0
    recency_half_life_semantic_h: float = 4380.0  # ≈ 6 months
    recency_half_life_procedural_h: float = 8760.0  # ≈ 1 year
    recency_half_life_reflective_h: float = 720.0  # ≈ 1 month

    # ---- Importance scorer ---------------------------------------------------
    importance_provider: str = field(
        default_factory=lambda: _env("MEMORY_IMPORTANCE_PROVIDER", "heuristic")
    )

    # ---- PII -----------------------------------------------------------------
    pii_provider: str = field(default_factory=lambda: _env("MEMORY_PII_PROVIDER", "regex"))

    # ---- Reflection trigger --------------------------------------------------
    reflection_importance_threshold: float = field(
        default_factory=lambda: _env_float("MEMORY_REFLECTION_THETA", 150.0)
    )

    # ---- Forgetting ----------------------------------------------------------
    forgetting_score_floor: float = field(
        default_factory=lambda: _env_float("MEMORY_FORGETTING_FLOOR", 0.05)
    )
    forgetting_check_misses_to_archive: int = field(
        default_factory=lambda: _env_int("MEMORY_FORGETTING_MISSES", 3)
    )

    # ---- Storage -------------------------------------------------------------
    qdrant_collection_episodic: str = "youtab_memory_episodic"
    qdrant_collection_semantic: str = "youtab_memory_semantic"
    qdrant_collection_reflective: str = "youtab_memory_reflective"
    qdrant_collection_procedural: str = "youtab_memory_procedural"

    # ---- Retrieval defaults --------------------------------------------------
    # These four were the ONLY fields in this dataclass with no env lookup, while
    # the module docstring above promised that "all knobs are environment-driven
    # so that operators can tune the substrate without code changes". They are
    # also the numbers that actually govern recall: `recall_top_k1` is the
    # candidate pool `MemoryBus.recall` fetches (bus.py), and `recall_top_k3` is
    # the result count — so the promise was false for exactly the values that
    # decide how much the system can remember.
    #
    # Defaults are unchanged, and each now defers to the memory.limits authority
    # for the same quantity instead of holding a second, silently divergent copy:
    # k1 to MAX_RECALL_CANDIDATE_POOL and k3 to MAX_RECALL_FINAL_K.
    recall_top_k1: int = field(
        default_factory=lambda: _env_int("MEMORY_RECALL_TOP_K1", _limit_candidate_pool())
    )
    recall_top_k2: int = field(default_factory=lambda: _env_int("MEMORY_RECALL_TOP_K2", 50))
    recall_top_k3: int = field(
        default_factory=lambda: _env_int("MEMORY_RECALL_TOP_K3", _limit_final_k())
    )
    recall_top_k4: int = field(default_factory=lambda: _env_int("MEMORY_RECALL_TOP_K4", 8))
    #: Candidate pool for `MemoryBus.reflect`. Was the bare literal `limit=50` at
    #: bus.py, which bypassed this config object entirely, and a matching bare
    #: `candidates[:12]` two lines later.
    reflection_candidate_pool: int = field(
        default_factory=lambda: _env_int("MEMORY_REFLECTION_CANDIDATE_POOL", 50)
    )


_config: MemoryConfig | None = None


def get_memory_config() -> MemoryConfig:
    global _config
    if _config is None:
        _config = MemoryConfig()
    return _config


def reset_memory_config() -> None:
    """Test hook — drops the cached config so env-var changes are picked up."""
    global _config
    _config = None
