"""Phase 6.3.2 — GoalStackWriter tests (session-mocked)."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.cognitive.concepts.errors import (
    CrossTenantConceptRejected,
    GoalNotFound,
)
from app.cognitive.concepts.models import (
    Goal,
    GoalProvenance,
    GoalStatus,
)
from app.cognitive.concepts.writer import (
    assert_concept_tenant_match,
    insert_goal_in_session,
    link_goal_to_deadline_in_session,
    update_goal_status_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "t-a", user: str = "u-1") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _goal(
    *,
    goal_id: str = "g-1",
    tenant_id: str = "t-a",
    status: GoalStatus = GoalStatus.ACTIVE,
    provenance: GoalProvenance = GoalProvenance.USER_ASSERTED,
    deadline_id: str | None = None,
) -> Goal:
    now = datetime.now(timezone.utc)
    return Goal(
        goal_id=goal_id,
        tenant_id=tenant_id,
        user_id="u-1",
        statement="ship the feature",
        status=status,
        provenance=provenance,
        priority=70,
        declared_at=now,
        last_touched_at=now,
        deadline_id=deadline_id,
    )


# ---------------------------------------------------------------------------
# Tenancy guard.
# ---------------------------------------------------------------------------


def test_assert_concept_tenant_match_passes_on_match() -> None:
    assert_concept_tenant_match("t-a", "t-a")  # no raise


def test_assert_concept_tenant_match_raises_on_mismatch() -> None:
    with pytest.raises(CrossTenantConceptRejected) as exc_info:
        assert_concept_tenant_match("t-a", "t-b")
    assert exc_info.value.scope_tenant == "t-a"
    assert exc_info.value.row_tenant == "t-b"
    assert exc_info.value.http_status == 403


# ---------------------------------------------------------------------------
# insert_goal_in_session — happy path + tenancy.
# ---------------------------------------------------------------------------


def test_insert_goal_adds_row_and_audit() -> None:
    db = MagicMock()
    insert_goal_in_session(db, scope=_scope(), goal=_goal())
    assert db.add.call_count == 2
    row_call = db.add.call_args_list[0].args[0]
    audit_call = db.add.call_args_list[1].args[0]
    assert row_call.__class__.__name__ == "ConceptGoalRow"
    assert row_call.goal_id == "g-1"
    assert audit_call.__class__.__name__ == "MemoryAudit"
    assert audit_call.action == "cognitive_concept_goal_declared"


def test_insert_goal_cross_tenant_rejected_before_add() -> None:
    db = MagicMock()
    with pytest.raises(CrossTenantConceptRejected):
        insert_goal_in_session(db, scope=_scope("t-a"), goal=_goal(tenant_id="t-other"))
    db.add.assert_not_called()


# ---------------------------------------------------------------------------
# update_goal_status_in_session — happy path + missing + cross-tenant.
# ---------------------------------------------------------------------------


def _existing_row(tenant_id: str = "t-a", status: str = "active") -> MagicMock:
    row = MagicMock()
    row.goal_id = "g-1"
    row.tenant_id = tenant_id
    row.user_id = "u-1"
    row.status = status
    row.deadline_id = None
    return row


def test_update_status_happy_path_updates_row_and_emits_audit() -> None:
    db = MagicMock()
    row = _existing_row(tenant_id="t-a", status="active")
    db.query.return_value.filter.return_value.one_or_none.return_value = row
    update_goal_status_in_session(db, scope=_scope(), goal_id="g-1", new_status="blocked")
    assert row.status == "blocked"
    db.add.assert_called_once()
    audit = db.add.call_args.args[0]
    assert audit.action == "cognitive_concept_goal_status_changed"
    assert audit.details["old_status"] == "active"
    assert audit.details["new_status"] == "blocked"


def test_update_status_missing_goal_raises() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    with pytest.raises(GoalNotFound):
        update_goal_status_in_session(db, scope=_scope(), goal_id="g-missing", new_status="blocked")
    db.add.assert_not_called()


def test_update_status_cross_tenant_rejected() -> None:
    db = MagicMock()
    row = _existing_row(tenant_id="t-other")
    db.query.return_value.filter.return_value.one_or_none.return_value = row
    with pytest.raises(CrossTenantConceptRejected):
        update_goal_status_in_session(db, scope=_scope("t-a"), goal_id="g-1", new_status="blocked")
    db.add.assert_not_called()


# ---------------------------------------------------------------------------
# link_goal_to_deadline_in_session — happy path + missing + cross-tenant.
# ---------------------------------------------------------------------------


def test_link_to_deadline_happy_path() -> None:
    db = MagicMock()
    row = _existing_row()
    db.query.return_value.filter.return_value.one_or_none.return_value = row
    link_goal_to_deadline_in_session(db, scope=_scope(), goal_id="g-1", deadline_id="d-99")
    assert row.deadline_id == "d-99"
    db.add.assert_called_once()
    audit = db.add.call_args.args[0]
    assert audit.details["transition"] == "deadline_link"
    assert audit.details["new_deadline_id"] == "d-99"


def test_link_to_deadline_cross_tenant_rejected() -> None:
    db = MagicMock()
    row = _existing_row(tenant_id="t-other")
    db.query.return_value.filter.return_value.one_or_none.return_value = row
    with pytest.raises(CrossTenantConceptRejected):
        link_goal_to_deadline_in_session(db, scope=_scope("t-a"), goal_id="g-1", deadline_id="d-99")
    db.add.assert_not_called()


# ---------------------------------------------------------------------------
# Default delegation — flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_writer_flag_off_skips_write() -> None:
    from app.cognitive.concepts.protocols import DefaultGoalStackWriter

    writer = DefaultGoalStackWriter()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        with patch("app.db.database.SessionLocal") as mock_session_local:
            result = writer.declare_goal(_goal(), _scope())
    assert result is None
    mock_session_local.assert_not_called()
