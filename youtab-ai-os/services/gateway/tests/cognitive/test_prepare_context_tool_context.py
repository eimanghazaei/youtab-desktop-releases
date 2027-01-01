"""Phase 6.5.4 — PrepareContextStepImpl x Phase 6.5 tool registry integration."""

from __future__ import annotations

from unittest.mock import patch

from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
    MemoryScopePolicy,
    ReflectionFrequency,
    ReflectionPolicy,
    ToolACL,
    ToolCategory,
    ToolRegistration,
    ToolRiskClass,
)
from app.cognitive.loop.models import LoopContext, LoopStepStatus
from app.cognitive.loop.steps.prepare_context import PrepareContextStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope() -> TenantScope:
    return TenantScope(tenant_id="t-tool", user_id="u-1")


def _ctx(*, role_id: str | None = None) -> LoopContext:
    return LoopContext(
        iteration_id="iter-tool-001",
        tenant_id="t-tool",
        goal_summary="exercise tool context",
        role_id=role_id,
    )


def _canned_proposer_role() -> AgentRoleDefinition:
    return AgentRoleDefinition(
        role_id="role_proposer_default",
        tenant_id="t-tool",
        kind=AgentRoleKind.PROPOSER,
        name="Proposer",
        description="Drafts diffs.",
        tool_acl=ToolACL(
            allowed_tools=("memory.recall", "code_edit_proposer"),
            sandbox_required=True,
            network_egress_allowed=False,
        ),
        memory_scope=MemoryScopePolicy(),
        reflection_policy=ReflectionPolicy(frequency=ReflectionFrequency.ON_APPROVAL_TRANSITION),
    )


def _canned_tools() -> list[ToolRegistration]:
    return [
        ToolRegistration(
            tool_id="t1",
            tenant_id="t-tool",
            tool_name="memory.recall",
            category=ToolCategory.MEMORY_OP,
            sandbox_default=False,
            risk_class=ToolRiskClass.LOW,
            description="x",
        ),
        ToolRegistration(
            tool_id="t2",
            tenant_id="t-tool",
            tool_name="code_edit_proposer",
            category=ToolCategory.FILE_OP,
            sandbox_default=True,
            risk_class=ToolRiskClass.HIGH,
            description="x",
        ),
        ToolRegistration(
            tool_id="t3",
            tenant_id="t-tool",
            tool_name="web_search",
            category=ToolCategory.NETWORK,
            sandbox_default=True,
            risk_class=ToolRiskClass.LOW,
            description="x",
        ),
    ]


def _flag_router(enabled_for_roles: bool = True, enabled_for_concepts: bool = True):
    """Returns an is_flag_enabled mock that distinguishes by flag name."""

    def _fake(tenant_id: str, flag: str) -> bool:
        if flag == "cognitive_roles_enabled":
            return enabled_for_roles
        if flag == "cognitive_concepts_enabled":
            return enabled_for_concepts
        return False

    return _fake


# ---------------------------------------------------------------------------
# Flag OFF — tool_context stays empty + pending_6_5 marker preserved.
# ---------------------------------------------------------------------------


def test_roles_flag_off_keeps_tool_context_empty() -> None:
    step = PrepareContextStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        side_effect=_flag_router(enabled_for_roles=False, enabled_for_concepts=False),
    ):
        result = step.execute(_ctx(), _scope())
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.metadata["tool_context"] == {}
    assert result.metadata["roles_enabled"] is False
    assert result.metadata.get("tool_context_populator_pending_6_5") is True


# ---------------------------------------------------------------------------
# Flag ON + no role_id -> available_tools (non-sandboxed public catalog).
# ---------------------------------------------------------------------------


def test_roles_on_no_role_id_returns_public_catalog() -> None:
    step = PrepareContextStepImpl()
    with (
        patch(
            "app.cognitive.feature_flags.is_flag_enabled",
            side_effect=_flag_router(enabled_for_roles=True, enabled_for_concepts=False),
        ),
        patch(
            "app.cognitive.agents.protocols.DefaultToolRegistry.list_tools",
            return_value=_canned_tools(),
        ),
    ):
        result = step.execute(_ctx(role_id=None), _scope())
    tc = result.metadata["tool_context"]
    assert tc["role_id"] is None
    # Only memory.recall is sandbox_default=False; others are sandboxed.
    assert tc["available_count"] == 1
    assert tc["available_tools"][0]["tool_name"] == "memory.recall"


# ---------------------------------------------------------------------------
# Flag ON + role_id resolvable -> filtered by ToolACL.
# ---------------------------------------------------------------------------


def test_roles_on_with_role_filters_tools_by_acl() -> None:
    step = PrepareContextStepImpl()
    with (
        patch(
            "app.cognitive.feature_flags.is_flag_enabled",
            side_effect=_flag_router(enabled_for_roles=True, enabled_for_concepts=False),
        ),
        patch(
            "app.cognitive.agents.protocols.DefaultToolRegistry.list_tools",
            return_value=_canned_tools(),
        ),
        patch(
            "app.cognitive.agents.protocols.DefaultRoleRegistry.get_role",
            return_value=_canned_proposer_role(),
        ),
    ):
        result = step.execute(_ctx(role_id="role_proposer_default"), _scope())
    tc = result.metadata["tool_context"]
    assert tc["role_id"] == "role_proposer_default"
    assert tc["role_kind"] == "proposer"
    # Proposer's ACL allows memory.recall + code_edit_proposer
    # (web_search not in ACL -> filtered out).
    tool_names = {t["tool_name"] for t in tc["tools"]}
    assert tool_names == {"memory.recall", "code_edit_proposer"}
    assert tc["tool_count"] == 2
    assert tc["sandbox_required"] is True
    assert tc["network_egress_allowed"] is False


# ---------------------------------------------------------------------------
# Flag ON + role_id NOT in registry -> role_not_found marker.
# ---------------------------------------------------------------------------


def test_roles_on_with_missing_role_returns_role_not_found() -> None:
    step = PrepareContextStepImpl()
    with (
        patch(
            "app.cognitive.feature_flags.is_flag_enabled",
            side_effect=_flag_router(enabled_for_roles=True, enabled_for_concepts=False),
        ),
        patch(
            "app.cognitive.agents.protocols.DefaultRoleRegistry.get_role",
            return_value=None,
        ),
    ):
        result = step.execute(_ctx(role_id="role_nonexistent"), _scope())
    tc = result.metadata["tool_context"]
    assert tc["role_id"] == "role_nonexistent"
    assert tc["tools"] == []
    assert tc.get("role_not_found") is True


# ---------------------------------------------------------------------------
# pending_6_5 marker no longer set when roles flag is on.
# ---------------------------------------------------------------------------


def test_roles_on_drops_pending_6_5_marker() -> None:
    step = PrepareContextStepImpl()
    with (
        patch(
            "app.cognitive.feature_flags.is_flag_enabled",
            side_effect=_flag_router(enabled_for_roles=True, enabled_for_concepts=False),
        ),
        patch(
            "app.cognitive.agents.protocols.DefaultToolRegistry.list_tools",
            return_value=_canned_tools(),
        ),
    ):
        result = step.execute(_ctx(), _scope())
    assert (
        result.metadata.get("tool_context_populator_pending_6_5") is None
        or result.metadata.get("tool_context_populator_pending_6_5") is False
    )


# ---------------------------------------------------------------------------
# Output summary integrates tools count.
# ---------------------------------------------------------------------------


def test_output_summary_includes_tools_count() -> None:
    step = PrepareContextStepImpl()
    with (
        patch(
            "app.cognitive.feature_flags.is_flag_enabled",
            side_effect=_flag_router(enabled_for_roles=True, enabled_for_concepts=False),
        ),
        patch(
            "app.cognitive.agents.protocols.DefaultToolRegistry.list_tools",
            return_value=_canned_tools(),
        ),
        patch(
            "app.cognitive.agents.protocols.DefaultRoleRegistry.get_role",
            return_value=_canned_proposer_role(),
        ),
    ):
        result = step.execute(_ctx(role_id="role_proposer_default"), _scope())
    s = result.output_summary
    assert "roles_enabled=True" in s
    assert "tools=2" in s
