"""Composite-score retrieval (Generative Agents formulation).

For a query ``q`` and a candidate memory ``m``::

    score(q, m) = α · relevance(q, m)
                + β · recency(m)
                + γ · importance(m)
                − δ · over_recall_penalty(m)

Defaults: α = β = γ = 1.0, δ = 0.2. All weights tunable via environment
variables (see ``app.memory.config``). Per-kind half-lives feed the
recency term so working memory decays in hours and semantic memory
decays in months.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import datetime, timezone

from app.memory.config import MemoryConfig
from app.memory.types import MemoryKind, ScoreBreakdown


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom == 0.0:
        return 0.0
    return dot / denom


def _half_life_hours_for_kind(kind: MemoryKind, cfg: MemoryConfig) -> float:
    return {
        MemoryKind.WORKING: cfg.recency_half_life_working_h,
        MemoryKind.SHORT_TERM: cfg.recency_half_life_short_term_h,
        MemoryKind.EPISODIC: cfg.recency_half_life_episodic_h,
        MemoryKind.SEMANTIC: cfg.recency_half_life_semantic_h,
        MemoryKind.PROCEDURAL: cfg.recency_half_life_procedural_h,
        MemoryKind.REFLECTIVE: cfg.recency_half_life_reflective_h,
    }.get(kind, cfg.recency_half_life_episodic_h)


def recency(reference_at: datetime | None, kind: MemoryKind, cfg: MemoryConfig) -> float:
    """``exp(−Δt / τ)`` where ``Δt`` is hours since ``reference_at`` and
    ``τ`` is the per-kind half-life."""
    if reference_at is None:
        return 0.5  # no information => neutral
    if reference_at.tzinfo is None:
        reference_at = reference_at.replace(tzinfo=timezone.utc)
    delta_h = max(0.0, (datetime.now(timezone.utc) - reference_at).total_seconds() / 3600.0)
    tau = _half_life_hours_for_kind(kind, cfg)
    return math.exp(-delta_h / max(tau, 1e-6))


def over_recall_penalty(access_count_recent: int) -> float:
    """``log(1 + n)`` — diminishes the same memory dominating every retrieval."""
    return math.log(1.0 + max(0, access_count_recent))


def composite(
    *,
    relevance_value: float,
    occurred_at: datetime | None,
    last_accessed_at: datetime | None,
    importance_value: float,
    access_count_recent: int,
    kind: MemoryKind,
    cfg: MemoryConfig,
) -> tuple[float, ScoreBreakdown]:
    """Combine the four signals into the composite score.

    The recency term blends *both* ``occurred_at`` (so old events fade) and
    ``last_accessed_at`` (so recently-recalled events stay warm). We take
    the max so a fresh recall can revive a stale memory — a small but
    important deviation from the original Generative Agents formula.
    """
    rec_occ = recency(occurred_at, kind, cfg)
    rec_acc = recency(last_accessed_at, kind, cfg) if last_accessed_at else 0.0
    rec = max(rec_occ, rec_acc)

    pen = over_recall_penalty(access_count_recent)

    score = (
        cfg.alpha_relevance * relevance_value
        + cfg.beta_recency * rec
        + cfg.gamma_importance * importance_value
        - cfg.delta_over_recall * pen
    )
    return score, ScoreBreakdown(
        relevance=relevance_value,
        recency=rec,
        importance=importance_value,
        over_recall_penalty=pen,
        composite=score,
    )


def normalised_relevance(query_vec: list[float], doc_vec: list[float] | None) -> float:
    """Cosine in [0, 1] (clamped). Returns 0.0 when no embedding is stored."""
    if doc_vec is None:
        return 0.0
    cos = cosine(query_vec, doc_vec)
    # Cosine on L2-normalised vectors is in [-1, 1]; map to [0, 1].
    return max(0.0, min(1.0, (cos + 1.0) / 2.0))


def topk(items: Iterable[tuple[object, float]], k: int) -> list[tuple[object, float]]:
    """Selects top-k by score. Streaming-friendly thin wrapper."""
    return sorted(items, key=lambda kv: kv[1], reverse=True)[:k]
