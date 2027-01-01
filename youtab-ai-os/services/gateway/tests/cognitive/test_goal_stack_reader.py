"""Phase 6.3.2 — GoalStackReader tests."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from app.cognitive.concepts.reader import (
    current_goals_in_session,
    get_goal_in_session,
    goal_lineage_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "t-a", user: str = "u-1") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _row(
    *,
    goal_id: str,
    tenant_id: str = "t-a",
    status: str = "active",
    parent_goal_id: str | None = None,
    priority: int = 50,
) -> MagicMock:
    row = MagicMock()
    row.goal_id = goal_id
    row.tenant_id = tenant_id
    row.user_id = "u-1"
    row.statement = "some goal"
    row.status = status
    row.provenance = "user_asserted"
    row.parent_goal_id = parent_goal_id
    row.priority = priority
    now = datetime.now(timezone.utc)
    row.declared_at = now
    row.last_touched_at = now
    row.deadline_id = None
    row.metadata_ = {}
    return row


# ---------------------------------------------------------------------------
# current_goals_in_session.
# ---------------------------------------------------------------------------


def test_current_goals_returns_active_and_blocked() -> None:
    db = MagicMock()
    rows = [_row(goal_id=f"g-{i}", priority=100 - i) for i in range(3)]
    db.query.return_value.filter.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = rows
    # No user filter — second .filter() call uses scope.tenant_id+status.
    db.query.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = rows
    goals = current_goals_in_session(db, scope=_scope())
    assert len(goals) == 3
    assert goals[0].goal_id == "g-0"


def test_current_goals_with_user_id_filter() -> None:
    """When user_id is passed, the helper applies an additional filter."""
    db = MagicMock()
    rows = [_row(goal_id="g-x")]
    # Mock the chained .filter().filter().order_by().limit().all() call.
    chain = db.query.return_value.filter.return_value
    chain.filter.return_value.order_by.return_value.limit.return_value.all.return_value = rows
    goals = current_goals_in_session(db, scope=_scope(), user_id="u-1")
    assert len(goals) == 1
    assert goals[0].goal_id == "g-x"


# ---------------------------------------------------------------------------
# get_goal_in_session.
# ---------------------------------------------------------------------------


def test_get_goal_returns_goal_when_found() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = _row(goal_id="g-found")
    g = get_goal_in_session(db, scope=_scope(), goal_id="g-found")
    assert g is not None
    assert g.goal_id == "g-found"


def test_get_goal_returns_none_when_missing() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    g = get_goal_in_session(db, scope=_scope(), goal_id="g-missing")
    assert g is None


# ---------------------------------------------------------------------------
# goal_lineage_in_session.
# ---------------------------------------------------------------------------


def test_goal_lineage_walks_parent_chain() -> None:
    """Walks child -> mid -> root via successive one_or_none() calls.

    The reader issues one query per chain step; each .one_or_none()
    returns the next row in sequence. MagicMock's side_effect
    iterates the sequence per invocation."""
    db = MagicMock()
    rows = [
        _row(goal_id="child", parent_goal_id="mid"),
        _row(goal_id="mid", parent_goal_id="root"),
        _row(goal_id="root", parent_goal_id=None),
    ]
    db.query.return_value.filter.return_value.one_or_none.side_effect = rows
    chain = goal_lineage_in_session(db, scope=_scope(), goal_id="child")
    assert len(chain) == 3
    assert chain[0].goal_id == "child"
    assert chain[-1].goal_id == "root"


def test_goal_lineage_stops_at_missing_row() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    chain = goal_lineage_in_session(db, scope=_scope(), goal_id="g-missing")
    assert chain == []


def test_goal_lineage_bounded_by_max_depth() -> None:
    """Lineage walk stops at MAX_GOAL_LINEAGE_DEPTH (=8) iterations
    even if the parent chain is deeper."""
    from app.cognitive.concepts.limits import MAX_GOAL_LINEAGE_DEPTH

    db = MagicMock()
    # Generate 20 levels of parent chain, each pointing to "parent_N"
    rows = [_row(goal_id=f"g-{i}", parent_goal_id=f"g-{i+1}") for i in range(20)]
    seq_iter = iter(rows)

    def _next():
        try:
            return next(seq_iter)
        except StopIteration:
            return None

    db.query.return_value.filter.return_value.one_or_none.side_effect = _next
    chain = goal_lineage_in_session(db, scope=_scope(), goal_id="g-0")
    assert len(chain) <= MAX_GOAL_LINEAGE_DEPTH


# ---------------------------------------------------------------------------
# Default delegation — flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_reader_flag_off_returns_empty() -> None:
    from app.cognitive.concepts.protocols import DefaultGoalStackReader

    reader = DefaultGoalStackReader()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        with patch("app.db.database.SessionLocal") as mock_session_local:
            goals = reader.current_goals(_scope())
            single = reader.get_goal("g-1", _scope())
            lineage = reader.goal_lineage("g-1", _scope())
    assert goals == []
    assert single is None
    assert lineage == []
    mock_session_local.assert_not_called()
