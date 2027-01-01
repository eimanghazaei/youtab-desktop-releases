"""Truthful execution contract for the legacy Memory compatibility facade."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from app.core.memory import MemoryEngine
from app.memory.types import MemoryKind, MemoryRef, RedactionState, RememberResult
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope


def _receipt(*, dropped: bool):
    return RememberResult(
        ref=MemoryRef(id=uuid4(), kind=MemoryKind.EPISODIC, tenant_id="tenant-a"),
        redaction_state=RedactionState.NONE,
        importance=1.0,
        embedded=False,
        dropped=dropped,
    )


def _legacy_shadow_must_not_run(*_args, **_kwargs):
    raise AssertionError("legacy MemoryRecord/Qdrant shadow write was attempted")


def _workspace() -> WorkspaceScope:
    return WorkspaceScope(
        tenant_id="tenant-a",
        workspace_id="workspace-a",
        user_id="user-a",
        membership_id="membership-a",
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=frozenset(
            {WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT}
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dropped", "expected_stored", "expected_disposition"),
    [(True, False, "skipped_by_policy"), (False, True, "persisted")],
)
async def test_memory_engine_awaits_bus_and_reports_its_true_disposition(
    monkeypatch, dropped, expected_stored, expected_disposition
):
    receipt = _receipt(dropped=dropped)
    remember = AsyncMock(return_value=receipt)
    monkeypatch.setattr(
        "app.core.memory.get_memory_bus", lambda: SimpleNamespace(remember=remember)
    )
    monkeypatch.setattr(
        "app.core.memory.resolve_private_memory_workspace", lambda **_kwargs: _workspace()
    )

    # These names are intentionally planted on the compatibility module.  If a
    # legacy SQL or Qdrant shadow write is reintroduced, the test fails at the
    # attempted side effect instead of accepting a second source of truth.
    monkeypatch.setattr("app.core.memory.SessionLocal", _legacy_shadow_must_not_run, raising=False)
    monkeypatch.setattr("app.core.memory.MemoryRecord", _legacy_shadow_must_not_run, raising=False)
    monkeypatch.setattr("app.core.memory.store_memory", _legacy_shadow_must_not_run, raising=False)

    result = await MemoryEngine().store_interaction(
        tenant_id="tenant-a",
        user_id="user-a",
        message="question",
        response="answer",
    )

    remember.assert_awaited_once()
    assert result["stored"] is expected_stored
    assert result["disposition"] == expected_disposition
    assert result["memory_id"] == (None if dropped else str(receipt.ref.id))
    assert result["memory_id"] != "unknown"
