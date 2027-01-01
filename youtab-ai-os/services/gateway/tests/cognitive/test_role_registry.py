"""Phase 6.5.2 — RoleRegistry tests (session-mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.cognitive.agents.errors import CrossTenantRoleRejected
from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
)
from app.cognitive.agents.seed_roles import build_canonical_seed_roles
from app.cognitive.agents.writer import (
    assert_role_tenant_match,
    ensure_canonical_seed_in_session,
    insert_role_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "t-a", user: str = "u-1") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _proposer_definition(tenant_id: str = "t-a") -> AgentRoleDefinition:
    seeds = build_canonical_seed_roles(tenant_id)
    return next(s for s in seeds if s.kind == AgentRoleKind.PROPOSER)


# ---------------------------------------------------------------------------
# Tenancy guard.
# ---------------------------------------------------------------------------


def test_assert_role_tenant_match_passes_on_match() -> None:
    assert_role_tenant_match("t-a", "t-a")  # no raise


def test_assert_role_tenant_match_raises_on_mismatch() -> None:
    with pytest.raises(CrossTenantRoleRejected) as exc_info:
        assert_role_tenant_match("t-a", "t-b")
    assert exc_info.value.scope_tenant == "t-a"
    assert exc_info.value.row_tenant == "t-b"
    assert exc_info.value.http_status == 403


# ---------------------------------------------------------------------------
# insert_role_in_session — happy path + tenancy.
# ---------------------------------------------------------------------------


def test_insert_role_adds_row_and_audit() -> None:
    db = MagicMock()
    insert_role_in_session(db, scope=_scope(), definition=_proposer_definition())
    assert db.add.call_count == 2
    row_call = db.add.call_args_list[0].args[0]
    audit_call = db.add.call_args_list[1].args[0]
    assert row_call.__class__.__name__ == "AgentRoleDefinitionRow"
    assert row_call.kind == "proposer"
    assert audit_call.__class__.__name__ == "MemoryAudit"
    assert audit_call.action == "cognitive_role_declared"


def test_insert_role_cross_tenant_rejected_before_add() -> None:
    db = MagicMock()
    other_tenant_def = _proposer_definition(tenant_id="t-other")
    with pytest.raises(CrossTenantRoleRejected):
        insert_role_in_session(db, scope=_scope("t-a"), definition=other_tenant_def)
    db.add.assert_not_called()


# ---------------------------------------------------------------------------
# ensure_canonical_seed_in_session — first call seeds; second skips.
# ---------------------------------------------------------------------------


def test_ensure_canonical_seed_inserts_11_on_first_call() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.count.return_value = 0
    inserted = ensure_canonical_seed_in_session(db, scope=_scope())
    assert inserted == 11
    # 11 roles x (1 ConceptGoalRow + 1 audit row) + 1 seeded audit = 23 adds.
    # But actually: each insert_role_in_session adds 2 (row + audit),
    # plus 1 final auto_seeded audit.
    assert db.add.call_count == 11 * 2 + 1


def test_ensure_canonical_seed_skips_when_rows_exist() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.count.return_value = 1  # non-zero
    inserted = ensure_canonical_seed_in_session(db, scope=_scope())
    assert inserted == 0
    db.add.assert_not_called()


def test_ensure_canonical_seed_emits_auto_seeded_audit() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.count.return_value = 0
    ensure_canonical_seed_in_session(db, scope=_scope())
    audit_actions = [
        call.args[0].action for call in db.add.call_args_list if hasattr(call.args[0], "action")
    ]
    assert "cognitive_role_auto_seeded" in audit_actions


# ---------------------------------------------------------------------------
# Default delegation — flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_registry_flag_off_skip() -> None:
    from app.cognitive.agents.protocols import DefaultRoleRegistry

    registry = DefaultRoleRegistry()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        with patch("app.db.database.SessionLocal") as mock_session:
            registry.declare_role(_proposer_definition(), _scope())
            single = registry.get_role(MagicMock(), _scope())
            all_ = registry.list_roles(_scope())
    assert single is None
    assert all_ == []
    mock_session.assert_not_called()
