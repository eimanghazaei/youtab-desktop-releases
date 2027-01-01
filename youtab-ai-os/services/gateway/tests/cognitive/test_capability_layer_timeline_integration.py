"""Phase 6.2.5 — capability-layer integration test matrix for Timeline.

Per design doc §11.1 + ADR 0009. Exercises all 6 capability layers'
timeline-consumption patterns through the adapter. Tests are
mock-driven — they assert that the adapter routes capability-layer
requests to the correct Default* method.

Mirrors the 6.1.9 capability-layer integration matrix discipline:

| Capability layer | Timeline consumption tested |
|---|---|
| Chatbot system | upcoming_deadlines for follow-up suggestions |
| Multi-agent orchestration | append_event records role-transition events |
| Autonomous agent | infer_new_causal_links triggers causal walks |
| Workflow automation | mark_unresolved + unresolved_items ageing |
| IDE copilot | query_events filtered by project_id |
| Code intelligence | parent_event_id chains via resolve_causal_links_for |

Plus:

* **Failure-stub source-grep re-assertion** — the adapter source
  references no Tier-2 stub tokens (continues Phase 6.1.7 doctrine
  §16.5 discipline at the timeline boundary).
"""

from __future__ import annotations

import inspect
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.timeline import adapter
from app.cognitive.timeline.models import (
    TimelineDeadline,
    TimelineEvent,
    TimelineEventKind,
    TimelineQuery,
    TimelineUnresolvedItem,
)


def _scope(tenant: str = "tenant_a", user: str = "user_x") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _event(tenant: str = "tenant_a") -> TimelineEvent:
    return TimelineEvent(
        event_id=str(uuid.uuid4()),
        tenant_id=tenant,
        kind=TimelineEventKind.USER_ACTION,
        occurred_at=_now(),
    )


def _deadline(tenant: str = "tenant_a") -> TimelineDeadline:
    return TimelineDeadline(
        deadline_id=str(uuid.uuid4()),
        tenant_id=tenant,
        title="Ship Phase 6.2",
        due_at=_now() + timedelta(hours=1),
    )


def _unresolved(tenant: str = "tenant_a") -> TimelineUnresolvedItem:
    return TimelineUnresolvedItem(
        item_id=str(uuid.uuid4()),
        tenant_id=tenant,
        kind="open_question",
        raised_at=_now() - timedelta(days=1),
        last_touched_at=_now(),
        age_score=0.5,
        summary="Should we pin this?",
    )


@pytest.fixture
def mock_writer():
    w = MagicMock()
    w.append = MagicMock(return_value=None)
    w.declare_deadline = MagicMock(return_value=None)
    w.mark_unresolved = MagicMock(return_value=None)
    with patch.object(adapter, "_writer", return_value=w):
        yield w


@pytest.fixture
def mock_reader():
    r = MagicMock()
    r.query_events = MagicMock(return_value=[])
    r.upcoming_deadlines = MagicMock(return_value=[])
    r.unresolved_items = MagicMock(return_value=[])
    with patch.object(adapter, "_reader", return_value=r):
        yield r


@pytest.fixture
def mock_causal():
    c = MagicMock()
    c.resolve_for = MagicMock(return_value=[])
    c.infer_new_links = MagicMock(return_value=[])
    with patch.object(adapter, "_causal", return_value=c):
        yield c


# ---------------------------------------------------------------------------
# 1 — Chatbot system: upcoming_deadlines for follow-up suggestions.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chatbot_consults_upcoming_deadlines(mock_reader) -> None:
    """Chatbot lookahead: consults upcoming_deadlines (default 24h
    window) before suggesting follow-ups."""
    await adapter.upcoming_deadlines(scope=_scope())
    assert mock_reader.upcoming_deadlines.call_count == 1


# ---------------------------------------------------------------------------
# 2 — Multi-agent orchestration: append_event for role-transitions.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_agent_orchestration_appends_event(mock_writer) -> None:
    """When orchestrator transitions roles, append a timeline event."""
    event = _event()
    await adapter.append_event(scope=_scope(), event=event)
    assert mock_writer.append.call_count == 1
    args, kwargs = mock_writer.append.call_args
    assert args[0] == event


# ---------------------------------------------------------------------------
# 3 — Autonomous agent: infer_new_causal_links for context.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_autonomous_agent_infers_new_causal_links(mock_causal) -> None:
    """Autonomous agent occasionally runs inference to update its
    causal-context model."""
    result = await adapter.infer_new_causal_links(scope=_scope())
    assert mock_causal.infer_new_links.call_count == 1
    assert result == []


# ---------------------------------------------------------------------------
# 4 — Workflow automation: mark_unresolved + unresolved_items ageing.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_marks_unresolved(mock_writer) -> None:
    """Workflow flags a blocked task as unresolved."""
    item = _unresolved()
    await adapter.mark_unresolved(scope=_scope(), item=item)
    assert mock_writer.mark_unresolved.call_count == 1


@pytest.mark.asyncio
async def test_workflow_queries_unresolved_items(mock_reader) -> None:
    """Workflow asks 'what's still open and ageing?'"""
    await adapter.unresolved_items(scope=_scope(), min_age_score=0.5)
    assert mock_reader.unresolved_items.call_count == 1
    args, kwargs = mock_reader.unresolved_items.call_args
    assert kwargs["min_age_score"] == 0.5


# ---------------------------------------------------------------------------
# 5 — IDE copilot: query_events filtered by project_id.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ide_copilot_queries_events_by_project(mock_reader) -> None:
    """Copilot fetches recent events for the in-flight project."""
    query = TimelineQuery(tenant_id="tenant_a", project_id="proj_x", limit=20)
    await adapter.query_events(scope=_scope(), query=query)
    assert mock_reader.query_events.call_count == 1
    args, kwargs = mock_reader.query_events.call_args
    assert args[0].project_id == "proj_x"


# ---------------------------------------------------------------------------
# 6 — Code intelligence: parent_event_id chains via resolve_causal_links_for.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_code_intelligence_resolves_causal_links(mock_causal) -> None:
    """Code intelligence walks parent_event_id chains for refactor
    lineage."""
    await adapter.resolve_causal_links_for(scope=_scope(), event_id="ev_x")
    assert mock_causal.resolve_for.call_count == 1
    args, kwargs = mock_causal.resolve_for.call_args
    assert args[0] == "ev_x"


# ---------------------------------------------------------------------------
# Cross-cutting — scope passes through correctly.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adapter_passes_scope_to_writer(mock_writer) -> None:
    """Tenancy ironclad — adapter delegates scope as-is."""
    scope = _scope(tenant="tenant_xyz", user="user_abc")
    await adapter.append_event(scope=scope, event=_event(tenant="tenant_xyz"))
    args, kwargs = mock_writer.append.call_args
    # 2nd positional arg is scope.
    assert args[1].tenant_id == "tenant_xyz"


@pytest.mark.asyncio
async def test_adapter_passes_scope_to_reader(mock_reader) -> None:
    scope = _scope(tenant="tenant_xyz")
    query = TimelineQuery(tenant_id="tenant_xyz", limit=10)
    await adapter.query_events(scope=scope, query=query)
    args, kwargs = mock_reader.query_events.call_args
    assert args[1].tenant_id == "tenant_xyz"


# ---------------------------------------------------------------------------
# Reserved-Tier-2 discipline re-assertion at the timeline boundary.
# ---------------------------------------------------------------------------


def test_timeline_adapter_does_not_reference_failure_stub_tokens() -> None:
    """Per Phase 6.1.7 + doctrine §16.5: adapter source must not
    mention reserved Tier-2 stub tokens."""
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
            f"timeline adapter mentions reserved Tier-2 token "
            f"{token!r} — doctrine §16.5 violation"
        )
