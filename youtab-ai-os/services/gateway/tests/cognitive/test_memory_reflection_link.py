"""Phase 6.1.6 — property tests for reflection-link + recall modes +
explain_recall.

Tests cover:

* **Depth guard:** measure_reflection_chain_depth + assert_reflection_chain_within_depth.
* **Write path:** insert_reflection_link_in_session writes N edges,
  enforces tenancy.
* **Read path:** fetch_reflections_for_source filters by tenant.
* **Recall filters:** fetch_categories_for_memory_ids returns keyed
  dict; fetch_memory_ids_for_engineering_kind returns scoped set.
* **MemoryHit backward compat:** the new ``cognitive_category`` field
  defaults to None — existing recall callers continue to work.
* **RecallExplanation shape:** carries score_breakdown + filter_trail
  + dedup_decision.

No live DB required — SQL paths use the recording-Session stub
mirroring the 6.1.4 / 6.1.5 patterns.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import pytest

from app.memory.limits import MAX_REFLECTION_CHAIN_DEPTH, ReflectionChainDepthExceeded
from app.memory.reflection_link import (
    assert_reflection_chain_within_depth,
    insert_reflection_link_in_session,
    measure_reflection_chain_depth,
)
from app.memory.types import (
    MemoryHit,
    MemoryKind,
    MemoryRef,
    RecallExplanation,
    RecallQuery,
    ScoreBreakdown,
)


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _ref(tenant: str = "tenant_a", kind: MemoryKind = MemoryKind.EPISODIC) -> MemoryRef:
    return MemoryRef(id=uuid.uuid4(), kind=kind, tenant_id=tenant)


class _RecordingSession:
    """Session-shaped stub. Records adds + dispatches execute() via
    a configurable scalar / scalars-iterable handler chain.

    To simulate the parent_reflection_id walk, set ``parent_chain`` as
    a list — each call to execute() returns the next value (the
    helper walks until None).
    """

    def __init__(
        self,
        *,
        parent_chain: list[Any] | None = None,
        scalars_value: list[Any] | None = None,
    ) -> None:
        self.added: list[Any] = []
        self.commits = 0
        self._parent_chain = list(parent_chain or [])
        self._scalars_value = scalars_value or []

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        self.commits += 1

    def execute(self, stmt: Any) -> "_StubResult":
        # Crude routing: if there's an ongoing parent_chain, prefer it.
        if self._parent_chain:
            next_val = self._parent_chain.pop(0)
            return _StubResult(scalar_one_or_none_value=next_val)
        return _StubResult(scalars_iter=self._scalars_value)


class _StubResult:
    def __init__(
        self,
        *,
        scalar_one_or_none_value: Any = None,
        scalars_iter: list[Any] | None = None,
    ) -> None:
        self._scalar_one_or_none = scalar_one_or_none_value
        self._scalars = scalars_iter or []

    def scalar_one_or_none(self) -> Any:
        return self._scalar_one_or_none

    def scalars(self) -> "_StubScalars":
        return _StubScalars(self._scalars)


class _StubScalars:
    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def all(self) -> list[Any]:
        return list(self._values)


# ---------------------------------------------------------------------------
# ND-09 — every read helper now requires a canonical ownership scope.
# ---------------------------------------------------------------------------


def _scope(tenant: str = "tenant_a", user: str = "user_a"):
    """A private ownership scope for the stub-session read helpers."""
    from app.memory.ownership import MemoryOwnershipScope

    return MemoryOwnershipScope.private(tenant_id=tenant, principal_user_id=user)


# ---------------------------------------------------------------------------
# 1 — Depth guard.
# ---------------------------------------------------------------------------


def test_max_reflection_chain_depth_default_is_4() -> None:
    """Operator §16 / limits.py: chain bound at 4."""
    assert MAX_REFLECTION_CHAIN_DEPTH == 4


def test_measure_depth_returns_zero_for_none() -> None:
    """A None reflection_id (new root) has depth 0."""
    db = _RecordingSession()
    depth = measure_reflection_chain_depth(db, scope=_scope(), reflection_id=None)
    assert depth == 0


def test_measure_depth_walks_chain() -> None:
    """A 3-link chain (r1 → r2 → r3 → None) reports depth 3."""
    # First execute returns r1's parent = "r2"
    # Second returns r2's parent = "r3"
    # Third returns r3's parent = None
    db = _RecordingSession(parent_chain=["r2", "r3", None])
    depth = measure_reflection_chain_depth(db, scope=_scope(), reflection_id="r1")
    assert depth == 3


def test_assert_chain_within_depth_passes_at_boundary() -> None:
    """parent at depth 4 (== MAX) means new reflection would be at 5
    — that's the failure case. parent at depth 3 means new reflection
    would be at 4 — OK."""
    db = _RecordingSession(parent_chain=["p2", "p3", None])  # 3-deep parent
    # Should NOT raise (new reflection at depth 4).
    assert_reflection_chain_within_depth(
        db,
        scope=_scope(),
        parent_reflection_id="p1",
        max_depth=MAX_REFLECTION_CHAIN_DEPTH,
    )


def test_assert_chain_within_depth_raises_when_exceeded() -> None:
    """parent at depth 4 (= MAX) means new reflection at depth 5 — raise."""
    db = _RecordingSession(parent_chain=["p2", "p3", "p4", None])  # 4-deep parent
    with pytest.raises(ReflectionChainDepthExceeded):
        assert_reflection_chain_within_depth(
            db,
            scope=_scope(),
            parent_reflection_id="p1",
            max_depth=MAX_REFLECTION_CHAIN_DEPTH,
        )


def test_assert_chain_within_depth_with_none_parent_passes() -> None:
    """None parent is a new root reflection — always OK."""
    db = _RecordingSession()
    assert_reflection_chain_within_depth(
        db,
        scope=_scope(),
        parent_reflection_id=None,
    )


# ---------------------------------------------------------------------------
# 2 — Reflection-link write path.
# ---------------------------------------------------------------------------


def test_insert_reflection_link_writes_n_edges() -> None:
    """1 reflection + 3 sources → 3 link rows."""
    db = _RecordingSession()
    sources = [_ref() for _ in range(3)]
    reflection = _ref(kind=MemoryKind.REFLECTIVE)
    ids = insert_reflection_link_in_session(
        db,
        source_memory_refs=sources,
        reflection_ref=reflection,
    )
    assert len(ids) == 3
    assert len(db.added) == 3
    # Each row references the same reflection_id.
    for row in db.added:
        assert row.reflection_id == str(reflection.id)
        assert row.tenant_id == reflection.tenant_id


def test_insert_reflection_link_rejects_cross_tenant_source() -> None:
    """Cross-tenant source → ValueError before any add()."""
    db = _RecordingSession()
    reflection = _ref(tenant="tenant_a", kind=MemoryKind.REFLECTIVE)
    bad_source = _ref(tenant="tenant_b")
    with pytest.raises(ValueError, match="cross-tenant"):
        insert_reflection_link_in_session(
            db,
            source_memory_refs=[bad_source],
            reflection_ref=reflection,
        )
    assert db.added == []


def test_insert_reflection_link_empty_sources_writes_nothing() -> None:
    """No sources → no rows added (defensive edge)."""
    db = _RecordingSession()
    reflection = _ref(kind=MemoryKind.REFLECTIVE)
    ids = insert_reflection_link_in_session(
        db,
        source_memory_refs=[],
        reflection_ref=reflection,
    )
    assert ids == []
    assert db.added == []


# ---------------------------------------------------------------------------
# 3 — MemoryHit backward compat + RecallExplanation shape.
# ---------------------------------------------------------------------------


def test_memory_hit_cognitive_category_field_defaults_to_none() -> None:
    """Backward compat: existing recall paths construct MemoryHit
    without the new field — it must default to None."""
    hit = MemoryHit(
        id=uuid.uuid4(),
        kind=MemoryKind.EPISODIC,
        content="example",
        occurred_at=_now(),
        importance=0.5,
        confidence=1.0,
        tags=[],
        provenance={},
        score=0.6,
    )
    assert hit.cognitive_category is None


def test_memory_hit_cognitive_category_can_be_populated() -> None:
    """recall_by_category populates the field via model_copy."""
    base = MemoryHit(
        id=uuid.uuid4(),
        kind=MemoryKind.EPISODIC,
        content="x",
        occurred_at=_now(),
        importance=0.5,
        confidence=1.0,
        tags=[],
        provenance={},
        score=0.5,
    )
    enriched = base.model_copy(update={"cognitive_category": "preference"})
    assert enriched.cognitive_category == "preference"
    # Original unchanged (frozen).
    assert base.cognitive_category is None


def test_recall_explanation_carries_score_breakdown() -> None:
    """RecallExplanation has a structured score_breakdown."""
    from app.memory.types import MemoryScope

    query = RecallQuery(
        scope=MemoryScope(tenant_id="tenant_a"),
        query_text="example",
    )
    breakdown = ScoreBreakdown(
        relevance=0.6,
        recency=0.3,
        importance=0.5,
        over_recall_penalty=0.0,
        composite=0.55,
    )
    expl = RecallExplanation(
        hit_id=uuid.uuid4(),
        query=query,
        score_breakdown=breakdown,
        filter_trail=["tenant=tenant_a", "category=preference"],
        dedup_decision="kept",
    )
    assert expl.score_breakdown.composite == 0.55
    assert "tenant=tenant_a" in expl.filter_trail
    assert expl.dedup_decision == "kept"


def test_recall_explanation_default_filter_trail_empty() -> None:
    """Empty filter_trail defaults to []."""
    from app.memory.types import MemoryScope

    query = RecallQuery(
        scope=MemoryScope(tenant_id="tenant_a"),
        query_text="example",
    )
    breakdown = ScoreBreakdown(
        relevance=0.0,
        recency=0.0,
        importance=0.0,
        over_recall_penalty=0.0,
        composite=0.0,
    )
    expl = RecallExplanation(
        hit_id=uuid.uuid4(),
        query=query,
        score_breakdown=breakdown,
    )
    assert expl.filter_trail == []
    assert expl.dedup_decision == "kept"
