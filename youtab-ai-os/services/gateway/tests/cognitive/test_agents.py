"""Tests for ``app.cognitive.agents``."""

from __future__ import annotations

import pytest

from app.cognitive.agents import (
    AgentRoleContract,
    AgentRoleDefinition,
    AgentRoleKind,
    AgentRoleRef,
    DefaultAgentRoleContract,
    DefaultRoleRegistry,
    DefaultRoleResolver,
    MemoryScopePolicy,
    ReflectionFrequency,
    ReflectionPolicy,
    RoleRegistry,
    RoleResolver,
    ToolACL,
)
from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    scope_for_tenant,
)


SCOPE = scope_for_tenant("tenant_a")


def _role() -> AgentRoleDefinition:
    return AgentRoleDefinition(
        role_id="r_proposer",
        tenant_id="tenant_a",
        kind=AgentRoleKind.PROPOSER,
        name="Code proposer",
        description="Drafts code diffs for human review",
    )


# ---------------------------------------------------------------------------
# Protocol conformance.
# ---------------------------------------------------------------------------


def test_role_registry_conforms():
    assert_protocol_conforms(DefaultRoleRegistry(), RoleRegistry)


def test_role_resolver_conforms():
    assert_protocol_conforms(DefaultRoleResolver(), RoleResolver)


def test_agent_role_contract_conforms():
    assert_protocol_conforms(DefaultAgentRoleContract(), AgentRoleContract)


# ---------------------------------------------------------------------------
# Canonical role taxonomy — 12 kinds day-one.
# ---------------------------------------------------------------------------


EXPECTED_ROLE_KINDS: tuple[str, ...] = (
    "planner",
    "researcher",
    "proposer",
    "reviewer",
    "tester",
    "debugger",
    "refactorer",
    "understander",
    "curator",
    "approver",
    "safety_reviewer",
)


def test_role_kind_enumeration():
    """All canonical role kinds present per COGNITION_DIRECTION §3.9 +
    CODING_INTELLIGENCE_DIRECTION §3."""
    actual = {k.value for k in AgentRoleKind}
    for expected in EXPECTED_ROLE_KINDS:
        assert expected in actual, f"AgentRoleKind missing canonical role {expected!r}"


def test_coding_split_roles_present():
    """CODING_INTELLIGENCE_DIRECTION §3 — proposer / reviewer / tester
    / debugger / understander are the differentiated coding split."""
    actual = {k.value for k in AgentRoleKind}
    for split in (
        "proposer",
        "reviewer",
        "tester",
        "debugger",
        "understander",
    ):
        assert split in actual


def test_safety_reviewer_present():
    """Phase 6.7 approval workflow consumes the safety_reviewer role."""
    assert AgentRoleKind.SAFETY_REVIEWER.value == "safety_reviewer"


# ---------------------------------------------------------------------------
# ToolACL — sandbox + egress defaults.
# ---------------------------------------------------------------------------


def test_tool_acl_sandbox_default_true():
    """Per ADR 0003 §6: tools default to sandbox_required=True."""
    acl = ToolACL()
    assert acl.sandbox_required is True


def test_tool_acl_egress_default_false():
    """Per Operating Principle 2 + ADR 0003: network egress is
    default-deny."""
    acl = ToolACL()
    assert acl.network_egress_allowed is False


def test_tool_acl_deny_overrides_allow():
    """Shape verifies both lists co-exist; runtime precedence is the
    protocol contract."""
    acl = ToolACL(
        allowed_tools=("rag.search",),
        denied_tools=("rag.search",),
    )
    assert "rag.search" in acl.allowed_tools
    assert "rag.search" in acl.denied_tools


# ---------------------------------------------------------------------------
# ReflectionPolicy — 4-tier frequency.
# ---------------------------------------------------------------------------


def test_reflection_frequency_four_tiers():
    actual = {f.value for f in ReflectionFrequency}
    assert actual == {
        "never",
        "on_failure_only",
        "on_approval_transition",
        "every_action",
    }


# ---------------------------------------------------------------------------
# AgentRoleDefinition shape.
# ---------------------------------------------------------------------------


def test_role_definition_default_subobjects():
    """Default ToolACL / MemoryScopePolicy / ReflectionPolicy are
    populated — empty ACL but typed."""
    role = _role()
    assert isinstance(role.tool_acl, ToolACL)
    assert isinstance(role.memory_scope, MemoryScopePolicy)
    assert isinstance(role.reflection_policy, ReflectionPolicy)


def test_role_ref_tenant_required():
    with pytest.raises(Exception):
        AgentRoleRef(role_id="r_1")  # missing tenant_id


def test_memory_scope_default_recall_limit():
    scope = MemoryScopePolicy()
    assert scope.recall_limit == 10
    assert scope.cross_user is False
