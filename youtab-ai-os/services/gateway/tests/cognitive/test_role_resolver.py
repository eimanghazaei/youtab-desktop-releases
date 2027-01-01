"""Phase 6.5.2 — RoleResolver tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.cognitive.agents.limits import WorkflowChainDepthExceeded
from app.cognitive.agents.models import AgentRoleKind
from app.cognitive.agents.resolver import RoleResolverImpl
from app.cognitive.agents.resolver_mappings import (
    ACTION_TO_ROLE,
    WORKFLOW_CHAINS,
    resolve_chain_or_none,
    resolve_role_or_none,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope() -> TenantScope:
    return TenantScope(tenant_id="t-a", user_id="u-1")


# ---------------------------------------------------------------------------
# Pure mappings.
# ---------------------------------------------------------------------------


def test_action_to_role_covers_11_action_classes() -> None:
    """ACTION_TO_ROLE covers the 11 v1 action classes."""
    assert len(ACTION_TO_ROLE) == 11


def test_workflow_chains_covers_5_workflows() -> None:
    assert len(WORKFLOW_CHAINS) == 5
    assert set(WORKFLOW_CHAINS.keys()) == {
        "code_change_workflow",
        "refactor_workflow",
        "debug_workflow",
        "research_workflow",
        "approval_workflow",
    }


def test_code_change_workflow_chain() -> None:
    chain = resolve_chain_or_none("code_change_workflow")
    assert chain == (
        AgentRoleKind.UNDERSTANDER,
        AgentRoleKind.PROPOSER,
        AgentRoleKind.REVIEWER,
        AgentRoleKind.TESTER,
    )


def test_unknown_action_resolves_to_none() -> None:
    assert resolve_role_or_none("nonexistent_action") is None


def test_unknown_workflow_resolves_to_empty_tuple() -> None:
    assert resolve_chain_or_none("nonexistent_workflow") == ()


# ---------------------------------------------------------------------------
# RoleResolverImpl behaviour.
# ---------------------------------------------------------------------------


def test_resolve_role_for_action_known() -> None:
    with patch("app.db.database.SessionLocal"):
        ref = RoleResolverImpl().resolve_role_for_action("code_edit", _scope())
    assert ref is not None
    assert ref.role_id == "role_proposer_default"
    assert ref.tenant_id == "t-a"


def test_resolve_role_for_action_unknown_returns_none() -> None:
    with patch("app.db.database.SessionLocal"):
        ref = RoleResolverImpl().resolve_role_for_action("xyz_unknown", _scope())
    assert ref is None


def test_resolve_chain_for_workflow_returns_refs() -> None:
    chain = RoleResolverImpl().resolve_chain_for_workflow("code_change_workflow", _scope())
    assert len(chain) == 4
    assert chain[0].role_id == "role_understander_default"
    assert chain[-1].role_id == "role_tester_default"
    for ref in chain:
        assert ref.tenant_id == "t-a"


def test_resolve_chain_for_unknown_workflow_returns_empty() -> None:
    chain = RoleResolverImpl().resolve_chain_for_workflow("xyz_unknown", _scope())
    assert chain == []


# ---------------------------------------------------------------------------
# Bounded-chain check (defensive — v1 chains all <= 4).
# ---------------------------------------------------------------------------


def test_resolve_chain_or_none_enforces_max_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cognitive.agents import resolver_mappings

    monkeypatch.setattr(resolver_mappings, "MAX_WORKFLOW_CHAIN_DEPTH", 2)
    # code_change_workflow has 4 roles; with limit=2 it should raise.
    with pytest.raises(WorkflowChainDepthExceeded):
        resolve_chain_or_none("code_change_workflow")


# ---------------------------------------------------------------------------
# Default delegation — flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_resolver_flag_off_returns_none_and_empty() -> None:
    from app.cognitive.agents.protocols import DefaultRoleResolver

    resolver = DefaultRoleResolver()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        single = resolver.resolve_role_for_action("code_edit", _scope())
        chain = resolver.resolve_chain_for_workflow("code_change_workflow", _scope())
    assert single is None
    assert chain == []
