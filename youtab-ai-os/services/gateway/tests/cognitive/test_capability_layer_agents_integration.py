"""Phase 6.5.6 — capability-layer integration matrix for Multi-agent roles.

Per PHASE_06_5_DESIGN.md section 11.1 + ADR 0012. Exercises all 6
capability layers' role/tool consumption patterns through the
adapter. Mock-driven — asserts the adapter routes requests to the
correct Default* method.

Mirrors Phase 6.2.5 + 6.3.6 + 6.4.6 capability-layer integration
matrix discipline.

| Capability layer | Role/tool consumption tested |
|---|---|
| Chatbot system | resolve_role_for_action("research_query") -> RESEARCHER |
| Multi-agent orchestration | resolve_chain_for_workflow("code_change_workflow") |
| Autonomous agent | get_role + ToolACL allowed_tools |
| Workflow automation | list_roles -> available role kinds |
| IDE copilot | resolve UNDERSTANDER for read-only browse |
| Code intelligence | list_tools filtered by low risk_class |
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.cognitive.agents import adapter
from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
    AgentRoleRef,
    MemoryScopePolicy,
    ReflectionFrequency,
    ReflectionPolicy,
    ToolACL,
    ToolCategory,
    ToolRegistration,
    ToolRiskClass,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "tenant_a", user: str = "user_x") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _canned_role(
    *,
    kind: AgentRoleKind = AgentRoleKind.PROPOSER,
    allowed_tools: tuple[str, ...] = (),
) -> AgentRoleDefinition:
    return AgentRoleDefinition(
        role_id=f"role_{kind.value}_default",
        tenant_id="tenant_a",
        kind=kind,
        name=f"Test {kind.value}",
        description="test role",
        tool_acl=ToolACL(allowed_tools=allowed_tools),
        memory_scope=MemoryScopePolicy(),
        reflection_policy=ReflectionPolicy(frequency=ReflectionFrequency.ON_FAILURE_ONLY),
    )


def _canned_tool(
    *,
    name: str = "memory.recall",
    category: ToolCategory = ToolCategory.MEMORY_OP,
    risk: ToolRiskClass = ToolRiskClass.LOW,
) -> ToolRegistration:
    return ToolRegistration(
        tool_id=f"tool_{name.replace('.', '_')}_default",
        tenant_id="tenant_a",
        tool_name=name,
        category=category,
        sandbox_default=False,
        risk_class=risk,
        description="test",
    )


# ---------------------------------------------------------------------------
# 1. Chatbot — resolve_role_for_action for research query.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chatbot_resolves_research_query_to_researcher() -> None:
    with patch("app.cognitive.agents.adapter._role_resolver") as mock_resolver:
        mock_resolver.return_value.resolve_role_for_action.return_value = AgentRoleRef(
            role_id="role_researcher_default", tenant_id="tenant_a"
        )
        ref = await adapter.resolve_role_for_action(action_class="research_query", scope=_scope())
    assert ref is not None
    assert ref.role_id == "role_researcher_default"


# ---------------------------------------------------------------------------
# 2. Multi-agent — resolve_chain_for_workflow for code change.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_agent_resolves_code_change_chain() -> None:
    with patch("app.cognitive.agents.adapter._role_resolver") as mock_resolver:
        mock_resolver.return_value.resolve_chain_for_workflow.return_value = [
            AgentRoleRef(role_id="role_understander_default", tenant_id="tenant_a"),
            AgentRoleRef(role_id="role_proposer_default", tenant_id="tenant_a"),
            AgentRoleRef(role_id="role_reviewer_default", tenant_id="tenant_a"),
            AgentRoleRef(role_id="role_tester_default", tenant_id="tenant_a"),
        ]
        chain = await adapter.resolve_chain_for_workflow(
            workflow_kind="code_change_workflow", scope=_scope()
        )
    assert len(chain) == 4
    assert chain[0].role_id == "role_understander_default"
    assert chain[-1].role_id == "role_tester_default"


# ---------------------------------------------------------------------------
# 3. Autonomous agent — get_role + read ToolACL.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_autonomous_agent_reads_role_and_tool_acl() -> None:
    role = _canned_role(
        kind=AgentRoleKind.PROPOSER,
        allowed_tools=("memory.recall", "code_edit_proposer"),
    )
    with patch("app.cognitive.agents.adapter._role_registry") as mock_registry:
        mock_registry.return_value.get_role.return_value = role
        result = await adapter.get_role(
            role_ref=AgentRoleRef(role_id="role_proposer_default", tenant_id="tenant_a"),
            scope=_scope(),
        )
    assert result is not None
    assert "code_edit_proposer" in result.tool_acl.allowed_tools


# ---------------------------------------------------------------------------
# 4. Workflow automation — list_roles available role kinds.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_reads_available_roles() -> None:
    roles = [
        _canned_role(kind=AgentRoleKind.PLANNER),
        _canned_role(kind=AgentRoleKind.PROPOSER),
        _canned_role(kind=AgentRoleKind.REVIEWER),
    ]
    with patch("app.cognitive.agents.adapter._role_registry") as mock_registry:
        mock_registry.return_value.list_roles.return_value = roles
        result = await adapter.list_roles(scope=_scope())
    assert len(result) == 3
    assert {r.kind for r in result} == {
        AgentRoleKind.PLANNER,
        AgentRoleKind.PROPOSER,
        AgentRoleKind.REVIEWER,
    }


# ---------------------------------------------------------------------------
# 5. IDE copilot — UNDERSTANDER for read-only browse.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ide_copilot_resolves_build_context_to_understander() -> None:
    with patch("app.cognitive.agents.adapter._role_resolver") as mock_resolver:
        mock_resolver.return_value.resolve_role_for_action.return_value = AgentRoleRef(
            role_id="role_understander_default", tenant_id="tenant_a"
        )
        ref = await adapter.resolve_role_for_action(action_class="build_context", scope=_scope())
    assert ref is not None
    assert ref.role_id == "role_understander_default"


# ---------------------------------------------------------------------------
# 6. Code intelligence — list_tools + filter by risk_class.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_code_intelligence_reads_tool_catalog() -> None:
    tools = [
        _canned_tool(name="memory.recall", risk=ToolRiskClass.LOW),
        _canned_tool(
            name="code_edit_proposer",
            category=ToolCategory.FILE_OP,
            risk=ToolRiskClass.HIGH,
        ),
        _canned_tool(
            name="code_inspector",
            category=ToolCategory.FILE_OP,
            risk=ToolRiskClass.LOW,
        ),
    ]
    with patch("app.cognitive.agents.adapter._tool_registry") as mock_registry:
        mock_registry.return_value.list_tools.return_value = tools
        result = await adapter.list_tools(scope=_scope())
    assert len(result) == 3
    # Capability layer can filter by risk_class downstream.
    low_risk = [t for t in result if t.risk_class == ToolRiskClass.LOW]
    assert len(low_risk) == 2


# ---------------------------------------------------------------------------
# get_tool routes to registry.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_tool_routes_to_registry() -> None:
    with patch("app.cognitive.agents.adapter._tool_registry") as mock_registry:
        mock_registry.return_value.get_tool.return_value = _canned_tool()
        result = await adapter.get_tool(tool_name="memory.recall", scope=_scope())
    assert result is not None
    assert result.tool_name == "memory.recall"


# ---------------------------------------------------------------------------
# declare_role + register_tool — admin-only write surfaces route correctly.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_declare_role_routes_to_registry() -> None:
    role = _canned_role()
    with patch("app.cognitive.agents.adapter._role_registry") as mock_registry:
        await adapter.declare_role(definition=role, scope=_scope())
    mock_registry.return_value.declare_role.assert_called_once_with(role, _scope())


@pytest.mark.asyncio
async def test_register_tool_routes_to_registry() -> None:
    tool = _canned_tool()
    with patch("app.cognitive.agents.adapter._tool_registry") as mock_registry:
        await adapter.register_tool(tool=tool, scope=_scope())
    mock_registry.return_value.register_tool.assert_called_once_with(tool, _scope())


# ---------------------------------------------------------------------------
# Phase 6.6.5 — capability-layer additions (3 new entry points).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_approval_workflow_resolves_role_acl_via_contract() -> None:
    """Phase 6.7 approval workflow surface — read ToolACL via
    resolve_role_acl_async without instantiating DefaultAgentRoleContract.
    """
    canned_acl = ToolACL(
        allowed_tools=("memory.recall", "web_search"),
        sandbox_required=True,
        network_egress_allowed=True,
    )
    with patch("app.cognitive.agents.adapter._agent_role_contract") as mock_contract:
        mock_contract.return_value.tool_acl_for.return_value = canned_acl
        result = await adapter.resolve_role_acl_async(
            role_ref=AgentRoleRef(role_id="role_researcher_default", tenant_id="tenant_a"),
            scope=_scope(),
        )
    assert result is not None
    assert result.allowed_tools == ("memory.recall", "web_search")
    assert result.network_egress_allowed is True


@pytest.mark.asyncio
async def test_capability_layer_enforce_tool_acl_returns_none_when_allowed() -> None:
    """Cost-aware router / approval-queue — structural ACL gate
    outside the cognitive loop. Tool in allowed_tools → ``None``."""
    canned_acl = ToolACL(
        allowed_tools=("memory.recall", "web_search"),
        sandbox_required=True,
        network_egress_allowed=True,
    )
    with patch("app.cognitive.agents.adapter._agent_role_contract") as mock_contract:
        mock_contract.return_value.tool_acl_for.return_value = canned_acl
        marker = await adapter.enforce_tool_acl_async(
            role_id="role_researcher_default",
            tool_id="memory.recall",
            scope=_scope(),
        )
    assert marker is None


@pytest.mark.asyncio
async def test_capability_layer_enforce_tool_acl_returns_marker_when_denied() -> None:
    """Tool NOT in allowed_tools → populated FailClosedMarker per
    ADR 0014 + Operating Principle 11."""
    from app.cognitive.loop.models import FailClosedMarker

    canned_acl = ToolACL(
        allowed_tools=("memory.recall",),
        sandbox_required=True,
    )
    with patch("app.cognitive.agents.adapter._agent_role_contract") as mock_contract:
        mock_contract.return_value.tool_acl_for.return_value = canned_acl
        marker = await adapter.enforce_tool_acl_async(
            role_id="role_researcher_default",
            tool_id="shell.exec",
            scope=_scope(),
        )
    assert isinstance(marker, FailClosedMarker)
    assert marker.trigger == "tool_acl_denied"
    assert marker.role_id == "role_researcher_default"
    assert marker.subject_id == "shell.exec"
    assert marker.reservation_phase == "6.6"


@pytest.mark.asyncio
async def test_capability_layer_enforce_tool_acl_dormant_when_flag_off() -> None:
    """Flag off / role unresolved → ``None`` (no enforcement)."""
    with patch("app.cognitive.agents.adapter._agent_role_contract") as mock_contract:
        mock_contract.return_value.tool_acl_for.return_value = None
        marker = await adapter.enforce_tool_acl_async(
            role_id="role_researcher_default",
            tool_id="shell.exec",
            scope=_scope(),
        )
    assert marker is None


@pytest.mark.asyncio
async def test_capability_layer_mines_patterns_per_role_bridge() -> None:
    """Phase 6.6.3 per-role pattern filter — capability-layer
    cross-sibling bridge from agents.adapter to concepts.adapter."""
    from datetime import datetime, timezone

    from app.cognitive.concepts.models import DecisionPattern

    canned = [
        DecisionPattern(
            pattern_id="dp-1",
            tenant_id="tenant_a",
            user_id="user_x",
            dimension="presentation_style",
            value="terse_preferred",
            confidence=0.7,
            sample_size=4,
            last_updated_at=datetime.now(timezone.utc),
        ),
    ]
    with patch(
        "app.cognitive.concepts.adapter.patterns_for",
        autospec=True,
    ) as mock_patterns:
        mock_patterns.return_value = canned
        result = await adapter.mine_patterns_for_role_async(
            user_id="user_x",
            scope=_scope(),
            role_id="role_researcher_default",
        )
    assert len(result) == 1
    assert result[0].dimension == "presentation_style"
    mock_patterns.assert_awaited_once_with(
        user_id="user_x",
        scope=_scope(),
        role_id="role_researcher_default",
    )


# ---------------------------------------------------------------------------
# Adapter surface inventory — anti-shrink.
# ---------------------------------------------------------------------------


def test_adapter_exports_11_entry_points() -> None:
    """Adapter MUST export AT LEAST these 11 public functions
    (8 from Phase 6.5.6 + 3 from Phase 6.6.5). Adding more is
    fine; removing requires a paired PHASE_06_5_DESIGN.md or
    PHASE_06_6_DESIGN.md scope-reduction note."""
    expected = {
        # Phase 6.5.6 baseline.
        "declare_role",
        "get_role",
        "list_roles",
        "resolve_role_for_action",
        "resolve_chain_for_workflow",
        "register_tool",
        "get_tool",
        "list_tools",
        # Phase 6.6.5 additions.
        "resolve_role_acl_async",
        "enforce_tool_acl_async",
        "mine_patterns_for_role_async",
    }
    assert expected.issubset(set(adapter.__all__))


def test_adapter_does_not_eagerly_import_protocols() -> None:
    """Lazy _<protocol>() accessor pattern preserves the import
    graph discipline."""
    import inspect

    source = inspect.getsource(adapter)
    top_level_lines = []
    in_function = False
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("def ", "async def ")):
            in_function = True
            continue
        if in_function and not line.startswith(" ") and stripped:
            in_function = False
        if not in_function:
            top_level_lines.append(line)
    top_level = "\n".join(top_level_lines)
    assert (
        "from app.cognitive.agents.protocols import Default" not in top_level
    ), "adapter must lazy-import Default* classes via _<protocol>() helpers"
