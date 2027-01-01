"""Regression proofs that cognitive Memory adapters report real Bus outcomes.

These tests deliberately use ``AsyncMock.assert_awaited_*``.  Merely receiving a
coroutine object used to look like a successful Memory operation, so checking
only the returned shape would allow the original fake-success defect back in.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from app.cognitive.contracts_test_helpers import scope_for_tenant
from app.cognitive.memory.models import CognitiveMemoryQuery, CognitiveMemoryWriteRequest
from app.cognitive.memory.protocols import (
    DefaultMemoryReader,
    DefaultMemoryReflector,
    DefaultMemoryWriter,
)
from app.cognitive.reflection import (
    ReflectionOutcome,
    ReflectionQuery,
    ReflectionRow,
    ReflectionRowInvalid,
)
from app.cognitive.reflection.protocols import DefaultReflectionRetriever, DefaultReflectionWriter
from app.memory.bus import MemoryAuthorityRefusedError
from app.memory.types import MemoryKind, MemoryRef, RedactionState, RememberResult


def _receipt(*, memory_id: UUID | None = None, dropped: bool = False) -> RememberResult:
    return RememberResult(
        ref=MemoryRef(
            id=memory_id or uuid4(),
            kind=MemoryKind.EPISODIC,
            tenant_id="tenant-a",
        ),
        redaction_state=RedactionState.NONE,
        importance=1.0,
        embedded=False,
        dropped=dropped,
    )


def _install_bus(monkeypatch, **methods):
    bus = SimpleNamespace(**methods)
    monkeypatch.setattr("app.memory.bus.get_memory_bus", lambda: bus)
    return bus


@pytest.mark.asyncio
async def test_cognitive_reader_awaits_the_real_recall(monkeypatch):
    recall = AsyncMock(return_value=SimpleNamespace(hits=[]))
    _install_bus(monkeypatch, recall=recall)

    rows = await DefaultMemoryReader().recall(
        CognitiveMemoryQuery(query="evidence", limit=7),
        scope_for_tenant("tenant-a", user_id="user-a"),
    )

    assert rows == []
    recall.assert_awaited_once()
    assert recall.await_args.args[0].query_text == "evidence"


@pytest.mark.asyncio
async def test_cognitive_writer_awaits_and_preserves_a_dropped_receipt(monkeypatch):
    remember = AsyncMock(return_value=_receipt(dropped=True))
    _install_bus(monkeypatch, remember=remember)

    result = await DefaultMemoryWriter().remember(
        CognitiveMemoryWriteRequest(
            content="low-value observation",
            kind="episodic",
            source="observation",
        ),
        scope_for_tenant("tenant-a", user_id="user-a", request_trace_id="trace-a"),
    )

    remember.assert_awaited_once()
    assert result["dropped"] is True
    assert result.get("stored") is not True
    assert result.get("ok") is not True


@pytest.mark.asyncio
async def test_cognitive_writer_propagates_the_real_memory_id(monkeypatch):
    memory_id = uuid4()
    remember = AsyncMock(return_value=_receipt(memory_id=memory_id))
    _install_bus(monkeypatch, remember=remember)

    result = await DefaultMemoryWriter().remember(
        CognitiveMemoryWriteRequest(
            content="durable observation",
            kind="episodic",
            source="observation",
        ),
        scope_for_tenant("tenant-a", user_id="user-a", request_trace_id="trace-b"),
    )

    remember.assert_awaited_once()
    assert result["ref"]["id"] == memory_id
    assert str(result["ref"]["id"]) != "unknown"


@pytest.mark.asyncio
async def test_cognitive_forget_refuses_to_manufacture_lifecycle_authority(monkeypatch):
    forget = AsyncMock()
    _install_bus(monkeypatch, forget=forget)

    with pytest.raises(MemoryAuthorityRefusedError, match="no admitted lifecycle authority"):
        await DefaultMemoryWriter().forget(
            str(uuid4()),
            "subject request",
            scope_for_tenant("tenant-a", user_id="user-a", request_trace_id="trace-delete"),
        )

    forget.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope",
    [
        scope_for_tenant("tenant-a", request_trace_id="trace-delete"),
        scope_for_tenant("tenant-a", user_id="user-a"),
    ],
)
async def test_cognitive_forget_refuses_missing_authenticated_action_identity(monkeypatch, scope):
    forget = AsyncMock()
    _install_bus(monkeypatch, forget=forget)

    with pytest.raises(MemoryAuthorityRefusedError, match="no admitted lifecycle authority"):
        await DefaultMemoryWriter().forget(str(uuid4()), "subject request", scope)

    forget.assert_not_awaited()


@pytest.mark.asyncio
async def test_cognitive_reflector_awaits_the_bus(monkeypatch):
    reflect = AsyncMock(return_value=SimpleNamespace(model_dump=lambda: {"outcome": "persisted"}))
    _install_bus(monkeypatch, reflect=reflect)

    result = await DefaultMemoryReflector().reflect(
        scope_for_tenant("tenant-a", user_id="user-a", request_trace_id="trace-c")
    )

    reflect.assert_awaited_once()
    assert result == {"outcome": "persisted"}


@pytest.mark.asyncio
async def test_reflection_writer_refuses_a_dropped_receipt(monkeypatch):
    remember = AsyncMock(return_value=_receipt(dropped=True))
    _install_bus(monkeypatch, remember=remember)
    row = ReflectionRow(
        tenant_id="tenant-a",
        action_class="security_review",
        outcome=ReflectionOutcome.SUCCESS,
        would_repeat=True,
    )

    with pytest.raises(ReflectionRowInvalid, match="not durably persisted"):
        await DefaultReflectionWriter().write(row, scope_for_tenant("tenant-a", user_id="user-a"))

    remember.assert_awaited_once()


@pytest.mark.asyncio
async def test_reflection_writer_returns_the_persisted_id_not_unknown(monkeypatch):
    memory_id = uuid4()
    remember = AsyncMock(return_value=_receipt(memory_id=memory_id))
    _install_bus(monkeypatch, remember=remember)
    row = ReflectionRow(
        tenant_id="tenant-a",
        action_class="security_review",
        outcome=ReflectionOutcome.SUCCESS,
        would_repeat=True,
    )

    key = await DefaultReflectionWriter().write(row, scope_for_tenant("tenant-a", user_id="user-a"))

    remember.assert_awaited_once()
    assert key.key == str(memory_id)
    assert key.key != "unknown"


@pytest.mark.asyncio
async def test_reflection_retriever_awaits_recall(monkeypatch):
    recall = AsyncMock(return_value=SimpleNamespace(hits=[]))
    _install_bus(monkeypatch, recall=recall)

    result = await DefaultReflectionRetriever().get(
        ReflectionQuery(text_match="lesson"),
        scope_for_tenant("tenant-a", user_id="user-a"),
    )

    recall.assert_awaited_once()
    assert result.rows == []
