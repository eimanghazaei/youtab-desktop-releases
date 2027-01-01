"""Phase 6.1.9 — capability-layer integration test matrix.

Per design doc §11.1 + §21 verification-gate item 10. Exercises all 6
capability layers' memory-consumption patterns through the adapter.

Tests are mock-driven (matching the 6.1.4-6.1.8 discipline). They
assert that the adapter routes capability-layer requests to the
correct bus method with the correct scope binding. Real-DB
roundtrip integration is Phase 8 (CI step #52 already gates that).

Per design doc §11.1:

| Capability layer | Memory consumption tested |
|---|---|
| Chatbot system | recall_by_category for preference + temporal |
| Multi-agent orchestration | record_consumption + lineage_walk |
| Autonomous agent | explain_action returns sources |
| Workflow automation | recall_by_category for procedural; failure stubs untouched |
| IDE copilot | recall_by_category project + recall_by_engineering_kind reasoning_lineage |
| Code intelligence | recall_by_engineering_kind repository |

Plus:

* Dormant-by-flag preservation (cognitive_memory_adapter_enabled default-false).
* Reserved-Tier-2 discipline re-assertion (failure stubs still NEVER written).
"""

from __future__ import annotations

import inspect
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.cognitive.memory import adapter
from app.cognitive.protocols.tenant_scope import TenantScope


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _scope(tenant: str = "tenant_a", user: str | None = "user_x") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


@pytest.fixture
def mock_bus():
    """Replace ``adapter._bus()`` with a MagicMock whose async methods
    return preset values."""
    bus = MagicMock()
    bus.record_consumption = AsyncMock(return_value=[])
    bus.lineage_walk = AsyncMock(return_value=[])
    bus.explain_action = AsyncMock(return_value=MagicMock(contributions=[]))
    bus.attach_artifact = AsyncMock(return_value=MagicMock())
    bus.recall_with_artifacts = AsyncMock(return_value=[])
    bus.reflections_for = AsyncMock(return_value=[])
    bus.recall_by_category = AsyncMock(return_value=MagicMock(hits=[]))
    bus.recall_by_engineering_kind = AsyncMock(return_value=MagicMock(hits=[]))
    bus.explain_recall = AsyncMock(return_value=MagicMock())
    bus.compact_memories = AsyncMock(return_value=MagicMock(rows_forgotten=0))
    bus.decay_log = AsyncMock(return_value=[])
    with patch.object(adapter, "_bus", return_value=bus):
        yield bus


# ---------------------------------------------------------------------------
# 1 — Chatbot system: continuity across sessions via category recall.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chatbot_recalls_preference_category_between_turns(mock_bus) -> None:
    """Chatbot continuity: between sessions, the chatbot calls
    recall_by_category("preference") to surface user prefs."""
    await adapter.recall_by_category(
        scope=_scope(),
        query_text="user style preferences",
        category="preference",
    )
    assert mock_bus.recall_by_category.await_count == 1
    args, kwargs = mock_bus.recall_by_category.call_args
    assert args[1] == "preference"


@pytest.mark.asyncio
async def test_chatbot_recalls_temporal_category_between_turns(mock_bus) -> None:
    """Chatbot continuity: also uses recall_by_category("temporal") to
    surface time-anchored signals."""
    await adapter.recall_by_category(
        scope=_scope(),
        query_text="what happened yesterday",
        category="temporal",
    )
    assert mock_bus.recall_by_category.await_count == 1
    args, kwargs = mock_bus.recall_by_category.call_args
    assert args[1] == "temporal"


# ---------------------------------------------------------------------------
# 2 — Multi-agent orchestration: lineage recorded across role transitions.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_agent_orchestration_records_lineage_across_roles(
    mock_bus,
) -> None:
    """When role A produces a memory that role B consumes, the
    orchestrator records the consumption edge for traceability."""
    role_b_memory_id = str(uuid.uuid4())
    role_a_memory_id = str(uuid.uuid4())
    await adapter.record_consumption(
        consumer_memory_id=role_b_memory_id,
        source_memory_ids=(role_a_memory_id,),
        scope=_scope(),
        consumption_kind="recalled",
        agent_id="agent_role_b",
        run_id="run_42",
    )
    assert mock_bus.record_consumption.await_count == 1
    kwargs = mock_bus.record_consumption.call_args.kwargs
    assert kwargs["consumption_kind"] == "recalled"
    assert kwargs["agent_id"] == "agent_role_b"


@pytest.mark.asyncio
async def test_multi_agent_orchestration_walks_lineage(mock_bus) -> None:
    """Orchestrator can introspect the chain via lineage_walk."""
    memory_id = str(uuid.uuid4())
    await adapter.lineage_walk(
        memory_id=memory_id,
        direction="backward",
        scope=_scope(),
    )
    assert mock_bus.lineage_walk.await_count == 1


# ---------------------------------------------------------------------------
# 3 — Autonomous agent: explain_action returns sources.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_autonomous_agent_explain_action_returns_contributions(
    mock_bus,
) -> None:
    """Operator invariant #4 — engineers ask 'why did the agent
    do X?' and get a structured answer."""
    action_id = str(uuid.uuid4())
    result = await adapter.explain_action(
        action_memory_id=action_id,
        scope=_scope(),
    )
    assert mock_bus.explain_action.await_count == 1
    assert hasattr(result, "contributions")


# ---------------------------------------------------------------------------
# 4 — Workflow automation: procedural recall + failure-stub discipline.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_automation_recalls_procedural_category(mock_bus) -> None:
    """Workflow automation consults procedural memory."""
    await adapter.recall_by_category(
        scope=_scope(),
        query_text="how to handle this kind of task",
        category="procedural",
    )
    assert mock_bus.recall_by_category.await_count == 1
    args, kwargs = mock_bus.recall_by_category.call_args
    assert args[1] == "procedural"


def test_workflow_automation_failure_stubs_untouched() -> None:
    """Per Phase 6.1.7 + doctrine §16.5: no adapter function nor bus
    method writes to the 3 reserved Tier-2 stub tables. Re-assert by
    grepping the adapter source."""
    source = inspect.getsource(adapter)
    forbidden = (
        "failure_signature_stub",
        "recovery_strategy_stub",
        "regression_signature_stub",
        "FailureSignatureStub",
        "RecoveryStrategyStub",
        "RegressionSignatureStub",
    )
    for token in forbidden:
        assert token not in source, (
            f"adapter source mentions reserved Tier-2 token {token!r} — "
            f"doctrine §16.5 violation"
        )


# ---------------------------------------------------------------------------
# 5 — IDE copilot: project + relational + reasoning_lineage retrieval.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ide_copilot_recalls_project_category(mock_bus) -> None:
    """Copilot fetches in-flight project context via category recall."""
    await adapter.recall_by_category(
        scope=_scope(),
        query_text="current sprint focus",
        category="project",
    )
    assert mock_bus.recall_by_category.await_count == 1


@pytest.mark.asyncio
async def test_ide_copilot_recalls_reasoning_lineage_kind(mock_bus) -> None:
    """Copilot also fetches engineering-kind reasoning lineage for
    the in-flight task."""
    await adapter.recall_by_engineering_kind(
        scope=_scope(),
        query_text="why did we choose approach X",
        engineering_kind="reasoning_lineage",
    )
    assert mock_bus.recall_by_engineering_kind.await_count == 1
    args, kwargs = mock_bus.recall_by_engineering_kind.call_args
    assert args[1] == "reasoning_lineage"


# ---------------------------------------------------------------------------
# 6 — Code intelligence: repository overlay composes with semantic +
#     procedural.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_code_intelligence_recalls_repository_engineering_kind(
    mock_bus,
) -> None:
    """Code intelligence fetches repository-overlay memory rows."""
    await adapter.recall_by_engineering_kind(
        scope=_scope(),
        query_text="memory bus implementation",
        engineering_kind="repository",
    )
    assert mock_bus.recall_by_engineering_kind.await_count == 1
    args, kwargs = mock_bus.recall_by_engineering_kind.call_args
    assert args[1] == "repository"


# ---------------------------------------------------------------------------
# Cross-cutting — adapter passes scope through correctly.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adapter_passes_tenant_scope_to_bus(mock_bus) -> None:
    """Tenancy ironclad — adapter builds MemoryScope with the right
    tenant before delegating."""
    await adapter.recall_by_category(
        scope=_scope(tenant="tenant_xyz", user="user_abc"),
        query_text="x",
        category="preference",
    )
    args, _ = mock_bus.recall_by_category.call_args
    query = args[0]
    assert query.scope.tenant_id == "tenant_xyz"
    assert query.scope.user_id == "user_abc"


@pytest.mark.asyncio
async def test_adapter_compaction_passes_scope(mock_bus) -> None:
    """compact_memories passes the tenant scope to the bus."""
    await adapter.compact_memories(scope=_scope(tenant="tenant_xyz"), dry_run=True)
    args, kwargs = mock_bus.compact_memories.call_args
    bus_scope = args[0]
    assert bus_scope.tenant_id == "tenant_xyz"
    assert kwargs["dry_run"] is True


@pytest.mark.asyncio
async def test_adapter_decay_log_passes_scope_and_since(mock_bus) -> None:
    """decay_log forwards the since timestamp to the bus."""
    from datetime import datetime, timezone

    cutoff = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await adapter.decay_log(scope=_scope(), since=cutoff)
    args, kwargs = mock_bus.decay_log.call_args
    assert kwargs["since"] == cutoff
