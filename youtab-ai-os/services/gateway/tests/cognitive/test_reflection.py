"""Tests for ``app.cognitive.reflection``.

The reflection sibling has more behaviour than timeline/concepts (it
delegates to MemoryBus for write + retrieve). Tests use a fake
MemoryBus fixture for write-path behaviour and the standard
phase-pointer pattern for per-role policies.
"""

from __future__ import annotations

import pytest
from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    phase_pointer_raises,
    scope_for_tenant,
)
from app.cognitive.reflection import (
    ReflectionOutcome,
    ReflectionQuery,
    ReflectionRetrievalKey,
    ReflectionRetriever,
    ReflectionRow,
    ReflectionRowInvalid,
    ReflectionWriter,
)
from app.cognitive.reflection.protocols import (
    DefaultReflectionRetriever,
    DefaultReflectionWriter,
)

# ---------------------------------------------------------------------------
# Protocol conformance.
# ---------------------------------------------------------------------------


def test_default_writer_conforms():
    assert_protocol_conforms(DefaultReflectionWriter(), ReflectionWriter)


def test_default_retriever_conforms():
    assert_protocol_conforms(DefaultReflectionRetriever(), ReflectionRetriever)


# ---------------------------------------------------------------------------
# ReflectionRow ownership (Option A): the row is importable from
# cognitive.reflection (this sibling), not from learning.
# ---------------------------------------------------------------------------


def test_reflection_row_owned_by_reflection_sibling():
    """ReflectionRow must be importable from cognitive.reflection per
    addendum 6.0.1.1 Option A."""
    from app.cognitive.reflection import ReflectionRow as RowFromReflection

    assert RowFromReflection is ReflectionRow


# ---------------------------------------------------------------------------
# Tenant-boundary check at the writer (a precursor to the structural
# precondition Phase 6.0.3's ReflectionSink will enforce).
# ---------------------------------------------------------------------------


def _row(tenant_id="tenant_a", **overrides) -> ReflectionRow:
    base = dict(
        tenant_id=tenant_id,
        action_class="code_edit",
        outcome=ReflectionOutcome.SUCCESS,
        would_repeat=True,
    )
    base.update(overrides)
    return ReflectionRow(**base)


@pytest.mark.asyncio
async def test_writer_refuses_cross_tenant_row():
    """Writer must refuse a row whose tenant_id does not match the scope.

    This is the cognitive-layer precursor to the structural
    TenantLearningBoundary check that ReflectionSink will enforce.
    """
    scope = scope_for_tenant("tenant_a")
    row = _row(tenant_id="tenant_b")
    with pytest.raises(ReflectionRowInvalid) as exc:
        await DefaultReflectionWriter().write(row, scope)
    assert exc.value.error_code == "cognitive_reflection_row_invalid"


# ---------------------------------------------------------------------------
# Phase-pointer for unwired retriever paths.
# ---------------------------------------------------------------------------


def test_retriever_get_by_key_phase_pointer():
    scope = scope_for_tenant("tenant_a")
    key = ReflectionRetrievalKey(key="m_123", action_class="code_edit", tenant_id="tenant_a")
    phase_pointer_raises(
        lambda: DefaultReflectionRetriever().get_by_key(key, scope),
        phase="6.1",
    )


# ---------------------------------------------------------------------------
# Shape validation.
# ---------------------------------------------------------------------------


def test_row_frozen():
    row = _row()
    with pytest.raises(Exception):
        row.would_repeat = False


def test_row_outcome_is_enum():
    row = _row(outcome=ReflectionOutcome.FAILURE)
    assert row.outcome == ReflectionOutcome.FAILURE


def test_outcome_filter_in_query():
    """ReflectionQuery accepts a tuple of outcomes; empty = all."""
    q = ReflectionQuery(outcomes=(ReflectionOutcome.FAILURE,))
    assert q.outcomes == (ReflectionOutcome.FAILURE,)
    q2 = ReflectionQuery()
    assert q2.outcomes == ()


def test_retrieval_key_immutable():
    key = ReflectionRetrievalKey(key="m_1", action_class="code_edit", tenant_id="tenant_a")
    with pytest.raises(Exception):
        key.key = "mutated"
