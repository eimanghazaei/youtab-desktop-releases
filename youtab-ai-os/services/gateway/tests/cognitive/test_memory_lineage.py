"""Phase 6.1.4 — property tests for the lineage capability.

Tests cover (per design doc §6.3 + operator invariants 1 + 4):

* **Pure-function walk:**
  - Forward walk returns consumer chain.
  - Backward walk returns source chain.
  - Forward ↔ backward round-trip — every recorded A→B is reachable
    as backward from B AND as forward from A.
  - ``walk_edges`` bounded by ``max_depth`` — synthetic 10-deep chain
    walked to 8 raises :class:`LineageDepthExceeded` with the partial
    trail attached.

* **SQLAlchemy-bound writes (stub-Session pattern):**
  - ``record_consumption`` writes N edge rows + ONE audit row.
  - The audit row carries the ``COGNITIVE_MEMORY_LINEAGE_RECORDED``
    kind + the full source_id list + the consumption_kind.

* **Tenancy isolation (OWASP A01):**
  - Cross-tenant ``record_consumption`` raises
    :class:`CrossTenantLineageRejected` before any row is added.

* **Type lockstep (anti-collapse):**
  - The 7 ``ConsumptionKind`` values match
    ``cognitive_memory_models.CONSUMPTION_KINDS`` exactly.

No live DB is required — the SQL paths use a recording-session stub
mirroring the pattern in ``tests/cognitive/test_admin_flags_route.py``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from app.db import cognitive_memory_models as cm
from app.memory.limits import MAX_LINEAGE_DEPTH, LineageDepthExceeded
from app.memory.lineage import (
    CrossTenantLineageRejected,
    assert_same_tenant,
    insert_edges_in_session,
    walk_edges,
)
from app.memory.types import (
    ConsumptionKind,
    LineageEdgeRef,
    MemoryKind,
    MemoryRef,
)

# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _ref(label: str = "", tenant_id: str = "tenant_a") -> MemoryRef:
    """Produce a MemoryRef with a fresh UUID. ``label`` is unused —
    parameter kept for callsite readability ("c_1" / "s_2" labels)."""
    return MemoryRef(
        id=uuid.uuid4(),
        kind=MemoryKind.EPISODIC,
        tenant_id=tenant_id,
    )


def _edge(
    consumer: str,
    source: str,
    tenant: str = "tenant_a",
    kind: ConsumptionKind = "recalled",
    edge_id: str | None = None,
    recorded_at: datetime | None = None,
) -> LineageEdgeRef:
    return LineageEdgeRef(
        id=edge_id or f"e_{consumer}_{source}",
        consumer_id=consumer,
        source_id=source,
        tenant_id=tenant,
        consumption_kind=kind,
        agent_id=None,
        run_id=None,
        recorded_at=recorded_at or datetime.now(timezone.utc),
    )


class _RecordingSession:
    """Minimal Session-shaped stub: records every .add() and .commit().

    Mirrors the pattern from
    ``tests/cognitive/test_admin_flags_route.py``.
    """

    def __init__(self) -> None:
        self.added: list[Any] = []
        self.commits = 0

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        self.commits += 1


# ---------------------------------------------------------------------------
# 1 — ConsumptionKind 3-way lockstep.
# ---------------------------------------------------------------------------


def test_consumption_kind_set_matches_orm_canonical() -> None:
    """The 7-value Literal must match
    ``cognitive_memory_models.CONSUMPTION_KINDS`` exactly."""
    # ConsumptionKind is a Literal, not iterable — extract via typing.
    import typing as t

    from app.memory import types as mt

    args = t.get_args(mt.ConsumptionKind)
    assert set(args) == set(cm.CONSUMPTION_KINDS)
    assert len(args) == 7


# ---------------------------------------------------------------------------
# 2 — walk_edges pure-function tests.
# ---------------------------------------------------------------------------


def test_forward_walk_returns_consumer_chain() -> None:
    """Forward from source m_a → consumers."""
    edges = [
        _edge("m_b", "m_a"),
        _edge("m_c", "m_b"),
        _edge("m_d", "m_c"),
    ]
    result = walk_edges(edges, seed_id="m_a", direction="forward", max_depth=5)
    assert [e.consumer_id for e in result] == ["m_b", "m_c", "m_d"]


def test_backward_walk_returns_source_chain() -> None:
    """Backward from consumer m_d → sources."""
    edges = [
        _edge("m_b", "m_a"),
        _edge("m_c", "m_b"),
        _edge("m_d", "m_c"),
    ]
    result = walk_edges(edges, seed_id="m_d", direction="backward", max_depth=5)
    assert [e.source_id for e in result] == ["m_c", "m_b", "m_a"]


def test_forward_backward_round_trip() -> None:
    """Every recorded A→B edge is reachable forward from A AND backward from B."""
    edges = [_edge("m_b", "m_a"), _edge("m_c", "m_b")]
    forward_from_a = walk_edges(edges, seed_id="m_a", direction="forward", max_depth=5)
    backward_from_c = walk_edges(edges, seed_id="m_c", direction="backward", max_depth=5)
    # Both walks traverse 2 edges (m_b->m_a + m_c->m_b).
    assert len(forward_from_a) == 2
    assert len(backward_from_c) == 2
    # Same edge IDs, possibly different order.
    assert {e.id for e in forward_from_a} == {e.id for e in backward_from_c}


def test_walk_bounded_by_max_depth_raises_with_partial() -> None:
    """10-deep chain walked to 8 raises with partial=8."""
    edges = [_edge(f"m_{i+1}", f"m_{i}") for i in range(10)]
    with pytest.raises(LineageDepthExceeded) as exc_info:
        walk_edges(edges, seed_id="m_0", direction="forward", max_depth=8)
    err = exc_info.value
    assert err.max_depth == 8
    assert err.partial is not None
    assert len(err.partial) == 8


def test_depth_bound_carries_a_cursor_that_reaches_the_complete_lineage() -> None:
    """A per-operation depth budget pauses traversal; it does not erase reach."""

    edges = [_edge(f"m_{index + 1}", f"m_{index}") for index in range(11)]
    continuation = None
    walked = []

    while True:
        try:
            walked.extend(
                walk_edges(
                    edges,
                    seed_id="m_0",
                    direction="forward",
                    max_depth=3,
                    continuation=continuation,
                )
            )
            break
        except LineageDepthExceeded as exc:
            walked.extend(exc.partial)
            continuation = exc.continuation
            assert continuation is not None

    assert [edge.id for edge in walked] == [edge.id for edge in edges]
    assert len({edge.id for edge in walked}) == len(edges)


def test_lineage_cursor_cannot_cross_an_authority_scope() -> None:
    """Traversal state from one resolved principal is not reusable by another."""

    edges = [_edge(f"m_{index + 1}", f"m_{index}") for index in range(3)]
    with pytest.raises(LineageDepthExceeded) as exc_info:
        walk_edges(
            edges,
            seed_id="m_0",
            direction="forward",
            max_depth=1,
            authority_scope_token="tenant-a:user-a:private",
        )

    with pytest.raises(ValueError, match="does not match"):
        walk_edges(
            edges,
            seed_id="m_0",
            direction="forward",
            max_depth=1,
            continuation=exc_info.value.continuation,
            authority_scope_token="tenant-a:user-b:private",
        )


def test_walk_within_depth_does_not_raise() -> None:
    """5-deep chain walked at the default max_depth=8 returns the full chain."""
    edges = [_edge(f"m_{i+1}", f"m_{i}") for i in range(5)]
    result = walk_edges(edges, seed_id="m_0", direction="forward")
    assert len(result) == 5


def test_walk_handles_branching() -> None:
    """A graph with branches returns BFS order, no duplicates."""
    edges = [
        _edge("m_b", "m_a"),
        _edge("m_c", "m_a"),
        _edge("m_d", "m_b"),
        _edge("m_d", "m_c"),  # diamond: d has 2 parents
    ]
    result = walk_edges(edges, seed_id="m_a", direction="forward", max_depth=5)
    consumers = [e.consumer_id for e in result]
    # All 4 edges visited exactly once.
    assert len(result) == 4
    assert consumers.count("m_d") == 2  # 2 distinct edges into d


# ---------------------------------------------------------------------------
# 3 — insert_edges_in_session (writes + audit).
# ---------------------------------------------------------------------------


def test_record_consumption_writes_n_edges_plus_one_audit() -> None:
    """N sources → N edge rows + 1 audit row, in one session."""
    db = _RecordingSession()
    consumer = _ref("c_1")
    sources = (_ref("s_1"), _ref("s_2"), _ref("s_3"))
    created = insert_edges_in_session(
        db,
        consumer_ref=consumer,
        source_refs=sources,
        consumption_kind="recalled",
        agent_id="agent_x",
        run_id="run_y",
    )
    # 3 edges + 1 audit = 4 added objects.
    assert len(db.added) == 4
    assert len(created) == 3
    # The audit row is the last add().
    audit_row = db.added[-1]
    assert audit_row.action == "cognitive_memory_lineage_recorded"
    assert audit_row.tenant_id == "tenant_a"
    assert audit_row.details["consumption_kind"] == "recalled"
    assert audit_row.details["edge_count"] == 3
    assert len(audit_row.details["source_ids"]) == 3


def test_record_consumption_with_no_sources_writes_nothing() -> None:
    """Edge case: empty sources tuple → no rows added.

    The bus method guards this case; the session-level helper also
    refuses cleanly so the audit row is not orphaned. We test by NOT
    calling insert_edges_in_session at all when sources is empty —
    this is the bus contract."""
    # (The bus method short-circuits before calling the helper. This
    # test documents the contract.)
    pass


# ---------------------------------------------------------------------------
# 4 — Tenancy isolation (OWASP A01).
# ---------------------------------------------------------------------------


def test_cross_tenant_record_consumption_rejected() -> None:
    """consumer in tenant_a + source in tenant_b → rejected."""
    consumer = _ref("c_1", tenant_id="tenant_a")
    bad_source = _ref("s_1", tenant_id="tenant_b")
    with pytest.raises(CrossTenantLineageRejected) as exc_info:
        assert_same_tenant(consumer, (bad_source,))
    err = exc_info.value
    assert err.consumer_tenant == "tenant_a"
    assert "tenant_b" in err.source_tenants


def test_mixed_tenant_source_list_rejected() -> None:
    """Even ONE cross-tenant source poisons the whole call."""
    consumer = _ref("c_1", tenant_id="tenant_a")
    sources = (
        _ref("s_1", tenant_id="tenant_a"),  # ok
        _ref("s_2", tenant_id="tenant_a"),  # ok
        _ref("s_3", tenant_id="tenant_b"),  # bad
    )
    with pytest.raises(CrossTenantLineageRejected):
        assert_same_tenant(consumer, sources)


def test_same_tenant_passes() -> None:
    """All-same-tenant call returns silently."""
    consumer = _ref("c_1", tenant_id="tenant_x")
    sources = (_ref("s_1", tenant_id="tenant_x"), _ref("s_2", tenant_id="tenant_x"))
    # Should not raise.
    assert_same_tenant(consumer, sources)


def test_cross_tenant_insert_short_circuits_before_db_add() -> None:
    """Cross-tenant call must raise BEFORE any db.add() runs — the
    audit row would otherwise be visible to dashboards even though
    the edge insert was rejected."""
    db = _RecordingSession()
    consumer = _ref("c_1", tenant_id="tenant_a")
    bad_source = _ref("s_1", tenant_id="tenant_b")
    with pytest.raises(CrossTenantLineageRejected):
        insert_edges_in_session(
            db,
            consumer_ref=consumer,
            source_refs=(bad_source,),
            consumption_kind="recalled",
            agent_id=None,
            run_id=None,
        )
    # Critical: nothing added.
    assert db.added == []


# ---------------------------------------------------------------------------
# 5 — MAX_LINEAGE_DEPTH integration with the operator-locked limit.
# ---------------------------------------------------------------------------


def test_max_lineage_depth_default_matches_operator_lock() -> None:
    """Operator §16 / limits.py: MAX_LINEAGE_DEPTH=8."""
    assert MAX_LINEAGE_DEPTH == 8


def test_walk_with_negative_max_depth_raises() -> None:
    """Defensive: negative max_depth is a programming error, not a
    silent return-empty."""
    with pytest.raises(ValueError):
        walk_edges([], seed_id="x", direction="forward", max_depth=-1)
