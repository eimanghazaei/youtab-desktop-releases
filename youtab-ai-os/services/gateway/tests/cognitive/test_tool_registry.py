"""Phase 6.5.3 — ToolRegistry + canonical seed tests."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.cognitive.agents.errors import CrossTenantRoleRejected
from app.cognitive.agents.models import (
    ToolCategory,
    ToolRegistration,
    ToolRiskClass,
)
from app.cognitive.agents.seed_tools import (
    CANONICAL_TOOL_COUNT,
    build_canonical_seed_tools,
)
from app.cognitive.agents.tool_registry import (
    ensure_canonical_tool_seed_in_session,
    get_tool_in_session,
    insert_tool_in_session,
    list_tools_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "t-a") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id="u-1")


def _tool(tenant_id: str = "t-a") -> ToolRegistration:
    return ToolRegistration(
        tool_id="tool_memory_recall_default",
        tenant_id=tenant_id,
        tool_name="memory.recall",
        category=ToolCategory.MEMORY_OP,
        sandbox_default=False,
        risk_class=ToolRiskClass.LOW,
        description="Read-only memory recall.",
    )


# ---------------------------------------------------------------------------
# Canonical seed catalog.
# ---------------------------------------------------------------------------


def test_canonical_tool_count_is_15() -> None:
    assert CANONICAL_TOOL_COUNT == 15


def test_build_returns_15_tools() -> None:
    tools = build_canonical_seed_tools("t-a")
    assert len(tools) == 15


def test_seed_tools_cover_6_categories() -> None:
    """v1 catalog covers 6 of 7 categories (model_call empty)."""
    tools = build_canonical_seed_tools("t-a")
    seen_categories = {t.category for t in tools}
    assert ToolCategory.MEMORY_OP in seen_categories
    assert ToolCategory.TIMELINE_OP in seen_categories
    assert ToolCategory.DB_OP in seen_categories
    assert ToolCategory.FILE_OP in seen_categories
    assert ToolCategory.SHELL in seen_categories
    assert ToolCategory.NETWORK in seen_categories
    # model_call not in v1 catalog.
    assert ToolCategory.MODEL_CALL not in seen_categories


def test_code_edit_proposer_is_high_risk_sandboxed() -> None:
    tools = build_canonical_seed_tools("t-a")
    proposer = next(t for t in tools if t.tool_name == "code_edit_proposer")
    assert proposer.risk_class == ToolRiskClass.HIGH
    assert proposer.sandbox_default is True


def test_read_only_tools_are_not_sandboxed() -> None:
    """Read-only catalog rows skip sandbox_default per design doc."""
    tools = build_canonical_seed_tools("t-a")
    read_only_names = {
        "memory.recall",
        "timeline.query_events",
        "concept.detect_intent",
        "code_inspector",
        "code_review",
    }
    for t in tools:
        if t.tool_name in read_only_names:
            assert t.sandbox_default is False, f"{t.tool_name} should be non-sandboxed (read-only)"


def test_web_search_is_network_category() -> None:
    tools = build_canonical_seed_tools("t-a")
    web = next(t for t in tools if t.tool_name == "web_search")
    assert web.category == ToolCategory.NETWORK


def test_all_seeds_carry_passed_tenant_id() -> None:
    tools = build_canonical_seed_tools("custom-tenant")
    for t in tools:
        assert t.tenant_id == "custom-tenant"


# ---------------------------------------------------------------------------
# insert_tool_in_session.
# ---------------------------------------------------------------------------


def test_insert_tool_adds_row_and_audit() -> None:
    db = MagicMock()
    insert_tool_in_session(db, scope=_scope(), tool=_tool())
    assert db.add.call_count == 2
    row_call = db.add.call_args_list[0].args[0]
    audit_call = db.add.call_args_list[1].args[0]
    assert row_call.__class__.__name__ == "AgentToolRegistryRow"
    assert row_call.tool_name == "memory.recall"
    assert audit_call.action == "cognitive_tool_registered"


def test_insert_tool_cross_tenant_rejected() -> None:
    db = MagicMock()
    with pytest.raises(CrossTenantRoleRejected):
        insert_tool_in_session(
            db,
            scope=_scope("t-a"),
            tool=_tool(tenant_id="t-other"),
        )
    db.add.assert_not_called()


# ---------------------------------------------------------------------------
# ensure_canonical_tool_seed_in_session.
# ---------------------------------------------------------------------------


def test_ensure_seed_inserts_15_on_first_call() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.count.return_value = 0
    inserted = ensure_canonical_tool_seed_in_session(db, scope=_scope())
    assert inserted == 15
    # 15 tools x (row + audit) + 1 auto_seeded audit = 31.
    assert db.add.call_count == 15 * 2 + 1


def test_ensure_seed_skips_when_rows_exist() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.count.return_value = 1
    inserted = ensure_canonical_tool_seed_in_session(db, scope=_scope())
    assert inserted == 0
    db.add.assert_not_called()


# ---------------------------------------------------------------------------
# list_tools_in_session + get_tool_in_session.
# ---------------------------------------------------------------------------


def test_list_tools_returns_rehydrated_objects() -> None:
    db = MagicMock()
    row = MagicMock()
    row.tool_id = "tool_memory_recall_default"
    row.tenant_id = "t-a"
    row.tool_name = "memory.recall"
    row.category = "memory_op"
    row.sandbox_default = False
    row.risk_class = "low"
    row.description = "Read-only memory recall."
    row.metadata_ = {}
    db.query.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = [
        row
    ]
    tools = list_tools_in_session(db, scope=_scope())
    assert len(tools) == 1
    assert tools[0].tool_name == "memory.recall"
    assert tools[0].category == ToolCategory.MEMORY_OP


def test_get_tool_returns_none_when_missing() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    t = get_tool_in_session(db, scope=_scope(), tool_name="nonexistent")
    assert t is None


# ---------------------------------------------------------------------------
# DefaultToolRegistry flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_registry_flag_off_returns_empty() -> None:
    from app.cognitive.agents.protocols import DefaultToolRegistry

    registry = DefaultToolRegistry()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        with patch("app.db.database.SessionLocal") as mock_session:
            single = registry.get_tool("memory.recall", _scope())
            tools = registry.list_tools(_scope())
            registry.register_tool(_tool(), _scope())
    assert single is None
    assert tools == []
    mock_session.assert_not_called()
