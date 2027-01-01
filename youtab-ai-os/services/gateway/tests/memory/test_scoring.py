"""Unit tests for ``app.memory.scoring``.

Pure-function tests — no DB, no embedder, no network. They lock in the
composite-score behavior so retrieval cannot silently regress.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.memory.config import MemoryConfig
from app.memory.scoring import composite, cosine, normalised_relevance, recency
from app.memory.types import MemoryKind


def _now() -> datetime:
    return datetime.now(timezone.utc)


def test_cosine_orthogonal_is_zero():
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_identical_is_one():
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_cosine_zero_vector_is_zero():
    assert cosine([0.0, 0.0], [1.0, 1.0]) == pytest.approx(0.0)


def test_normalised_relevance_maps_to_unit_interval():
    assert 0.0 <= normalised_relevance([1.0, 0.0], [-1.0, 0.0]) <= 1.0
    assert normalised_relevance([1.0, 0.0], None) == 0.0


def test_recency_decays_per_kind_half_life():
    cfg = MemoryConfig()
    fresh = _now()
    one_day_ago = fresh - timedelta(hours=24)

    fresh_score = recency(fresh, MemoryKind.EPISODIC, cfg)
    aged_score = recency(one_day_ago, MemoryKind.EPISODIC, cfg)
    assert fresh_score > aged_score
    # Episodic τ ≈ 72h, so 24h ≈ 0.71. Tolerate noise.
    assert 0.5 < aged_score < 0.9


def test_recency_for_working_collapses_quickly():
    """Working memory τ = 0.5h, so a 4-hour-old item is essentially forgotten."""
    cfg = MemoryConfig()
    aged = _now() - timedelta(hours=4)
    assert recency(aged, MemoryKind.WORKING, cfg) < 0.001


def test_composite_respects_alpha_beta_gamma():
    cfg = MemoryConfig()
    score, breakdown = composite(
        relevance_value=0.8,
        occurred_at=_now(),
        last_accessed_at=None,
        importance_value=0.6,
        access_count_recent=0,
        kind=MemoryKind.EPISODIC,
        cfg=cfg,
    )
    # α·1.0 + β·~1.0 + γ·0.6 − δ·0 ≈ 2.4 with defaults.
    assert score == pytest.approx(breakdown.composite)
    assert score > 1.0
    assert breakdown.relevance == 0.8
    assert breakdown.importance == 0.6


def test_composite_over_recall_penalty_lowers_score():
    cfg = MemoryConfig()
    base, _ = composite(
        relevance_value=0.8,
        occurred_at=_now(),
        last_accessed_at=None,
        importance_value=0.6,
        access_count_recent=0,
        kind=MemoryKind.EPISODIC,
        cfg=cfg,
    )
    spammed, _ = composite(
        relevance_value=0.8,
        occurred_at=_now(),
        last_accessed_at=None,
        importance_value=0.6,
        access_count_recent=20,
        kind=MemoryKind.EPISODIC,
        cfg=cfg,
    )
    assert spammed < base
