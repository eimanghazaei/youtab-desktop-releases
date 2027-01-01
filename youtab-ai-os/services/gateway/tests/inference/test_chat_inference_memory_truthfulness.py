"""Chat and inference must expose the Memory receipt they actually received."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


def _legacy_shadow_must_not_run(*_args, **_kwargs):
    raise AssertionError("legacy Qdrant/MemoryRecord shadow write was attempted")


@pytest.mark.asyncio
async def test_chat_awaits_memory_and_propagates_a_dropped_disposition(monkeypatch):
    from app import main

    dropped = {"stored": False, "disposition": "skipped_by_policy", "memory_id": None}
    governed_chat = AsyncMock(return_value={"provider": "engine-a", "message": "answer"})
    store_interaction = AsyncMock(return_value=dropped)
    monkeypatch.setattr(main, "governed_chat", governed_chat)
    monkeypatch.setattr(main.memory, "store_interaction", store_interaction)
    monkeypatch.setattr(main, "store_memory", _legacy_shadow_must_not_run, raising=False)
    monkeypatch.setattr(main, "MemoryRecord", _legacy_shadow_must_not_run, raising=False)
    monkeypatch.setattr(main, "write_audit_log", lambda **_kwargs: None)
    monkeypatch.setattr(main, "write_log", lambda **_kwargs: None)
    workspace = SimpleNamespace(workspace_id="workspace-a")
    monkeypatch.setattr(main, "require_private_memory_workspace_http", lambda **_kwargs: workspace)

    result = await main.chat(
        main.ChatRequest(message="question"),
        api_key=SimpleNamespace(
            org_id="tenant-a",
            user_id="user-a",
            scopes="chat:write",
        ),
    )

    store_interaction.assert_awaited_once_with(
        tenant_id="tenant-a",
        user_id="user-a",
        message="question",
        response="answer",
        workspace=workspace,
    )
    assert result["memory"] == dropped
    assert result["memory"]["stored"] is False
    assert result["memory"].get("ok") is not True


@pytest.mark.asyncio
async def test_inference_awaits_memory_and_propagates_the_real_id(monkeypatch):
    from app.inference import service

    persisted = {
        "stored": True,
        "disposition": "persisted",
        "memory_id": "memory-real-123",
    }
    monkeypatch.setattr(service, "get_production_model", lambda **_kwargs: (None, None))
    monkeypatch.setattr(service, "select_provider", lambda **_kwargs: "engine-a")
    monkeypatch.setattr(
        service,
        "governed_chat",
        AsyncMock(return_value={"provider": "engine-a", "message": "answer"}),
    )
    store_interaction = AsyncMock(return_value=persisted)
    monkeypatch.setattr(service.memory, "store_interaction", store_interaction)
    monkeypatch.setattr(service, "store_memory", _legacy_shadow_must_not_run, raising=False)
    monkeypatch.setattr(service, "MemoryRecord", _legacy_shadow_must_not_run, raising=False)

    result = await service.run_inference(
        SimpleNamespace(product_id="product-a", message="question"),
        tenant_id="tenant-a",
        user_id="user-a",
    )

    store_interaction.assert_awaited_once_with(
        tenant_id="tenant-a",
        user_id="user-a",
        message="question",
        response="answer",
        workspace=None,
    )
    assert result["memory"] == persisted
    assert result["memory"]["memory_id"] == "memory-real-123"
    assert result["memory"]["memory_id"] != "unknown"


@pytest.mark.asyncio
async def test_inference_does_not_turn_a_dropped_receipt_into_memory_success(monkeypatch):
    from app.inference import service

    dropped = {"stored": False, "disposition": "skipped_by_policy", "memory_id": None}
    monkeypatch.setattr(service, "get_production_model", lambda **_kwargs: (None, None))
    monkeypatch.setattr(service, "select_provider", lambda **_kwargs: "engine-a")
    monkeypatch.setattr(
        service,
        "governed_chat",
        AsyncMock(return_value={"provider": "engine-a", "message": "answer"}),
    )
    store_interaction = AsyncMock(return_value=dropped)
    monkeypatch.setattr(service.memory, "store_interaction", store_interaction)
    monkeypatch.setattr(service, "store_memory", _legacy_shadow_must_not_run, raising=False)
    monkeypatch.setattr(service, "MemoryRecord", _legacy_shadow_must_not_run, raising=False)

    result = await service.run_inference(
        SimpleNamespace(product_id="product-a", message="question"),
        tenant_id="tenant-a",
        user_id="user-a",
    )

    store_interaction.assert_awaited_once()
    assert result["memory"] == dropped
    assert result["memory"]["stored"] is False
    assert result["memory"].get("ok") is not True
