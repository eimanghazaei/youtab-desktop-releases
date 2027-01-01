"""Phase 6.1.9 — adapter wire-through tests.

Asserts that:

* The Phase 6.0.2 ``NotImplementedYet(phase="6.1")`` stub on
  ``DefaultMemoryInspector.inspect_lineage`` is replaced with real
  delegation to ``bus.lineage_walk``.
* ``DefaultMemoryCategoryRegistry`` now returns the 8 foundational
  cognitive categories (was: 7 storage-layer kinds at Phase 6.0).
* The 11 new adapter functions in ``app.cognitive.memory.adapter``
  are wired (importable + signature-correct).
* The adapter constructs ``MemoryScope`` correctly from
  ``TenantScope`` (tenancy isolation at the boundary).
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from app.cognitive.memory import adapter
from app.cognitive.memory.protocols import (
    DefaultMemoryCategoryRegistry,
    DefaultMemoryInspector,
    DefaultMemoryWriter,
)

# ---------------------------------------------------------------------------
# 1 — DefaultMemoryCategoryRegistry now returns 8 cognitive categories.
# ---------------------------------------------------------------------------


def test_default_memory_category_registry_returns_8_cognitive_categories() -> None:
    """Phase 6.1.9 wire-through: was 7 MemoryKind values at Phase 6.0;
    now 8 MemoryCategory values from Phase 6.1.2."""
    registry = DefaultMemoryCategoryRegistry()
    categories = registry.categories()
    assert len(categories) == 8
    expected = {
        "semantic",
        "episodic",
        "procedural",
        "project",
        "preference",
        "temporal",
        "relational",
        "emotional_contextual",
    }
    assert set(categories) == expected


def test_default_memory_category_registry_storage_kinds_still_available() -> None:
    """The 7-value storage-layer enumeration is preserved via
    ``storage_kinds()`` for callers that need it."""
    registry = DefaultMemoryCategoryRegistry()
    storage = registry.storage_kinds()
    assert len(storage) == 7
    assert "episodic" in storage
    assert "sensory" in storage  # storage-only kind, NOT in cognitive categories


def test_default_memory_category_registry_is_category_known_uses_8() -> None:
    """``is_category_known`` checks against the 8 cognitive categories."""
    registry = DefaultMemoryCategoryRegistry()
    assert registry.is_category_known("preference") is True
    assert registry.is_category_known("emotional_contextual") is True
    assert registry.is_category_known("sensory") is False  # storage-only
    assert registry.is_category_known("totally_not_real") is False


# ---------------------------------------------------------------------------
# 2 — DefaultMemoryInspector.inspect_lineage no longer raises
#     NotImplementedYet (it now delegates to bus.lineage_walk).
# ---------------------------------------------------------------------------


def test_inspect_lineage_method_source_no_longer_raises_not_implemented_yet() -> None:
    """Phase 6.1.9 wire-through: the method body no longer contains
    ``NotImplementedYet`` — it delegates to bus.lineage_walk."""
    source = inspect.getsource(DefaultMemoryInspector.inspect_lineage)
    assert "NotImplementedYet" not in source
    assert "lineage_walk" in source


# ---------------------------------------------------------------------------
# 3 — Adapter function inventory.
# ---------------------------------------------------------------------------


_EXPECTED_ADAPTER_FUNCS: tuple[str, ...] = (
    "record_consumption",
    "lineage_walk",
    "explain_action",
    "attach_artifact",
    "recall_with_artifacts",
    "reflections_for",
    "recall_by_category",
    "recall_by_engineering_kind",
    "explain_recall",
    "compact_memories",
    "decay_log",
)


@pytest.mark.parametrize("name", _EXPECTED_ADAPTER_FUNCS)
def test_adapter_function_exported(name: str) -> None:
    """Each of the 11 capability functions is exported via __all__."""
    assert hasattr(adapter, name), f"adapter missing function: {name}"
    assert name in adapter.__all__


@pytest.mark.parametrize("name", _EXPECTED_ADAPTER_FUNCS)
def test_adapter_function_is_async(name: str) -> None:
    """All adapter functions are async (the bus contract is async)."""
    fn = getattr(adapter, name)
    assert inspect.iscoroutinefunction(
        fn
    ), f"adapter function {name!r} must be async to match the bus contract"


@pytest.mark.parametrize("name", _EXPECTED_ADAPTER_FUNCS)
def test_adapter_function_accepts_scope_kwarg(name: str) -> None:
    """Every adapter function takes a ``scope`` keyword-only argument
    so the tenancy envelope is explicit at every callsite."""
    fn = getattr(adapter, name)
    sig = inspect.signature(fn)
    assert "scope" in sig.parameters, f"adapter function {name!r} must accept ``scope`` keyword"


def test_adapter_function_count_is_11() -> None:
    """Anti-shrink: exactly 11 capability functions exported.

    If a future commit adds a new bus capability that should be
    exposed through the adapter, update this test + the __all__ list
    atomically."""
    assert len(_EXPECTED_ADAPTER_FUNCS) == 11
    exported = [name for name in adapter.__all__ if not name.startswith("_")]
    assert len(exported) == 11


# ---------------------------------------------------------------------------
# 4 — TenantScope → MemoryScope conversion sanity.
# ---------------------------------------------------------------------------


def test_to_memory_scope_constructs_with_tenant_and_user() -> None:
    """The internal helper builds the correct MemoryScope envelope."""
    from app.cognitive.protocols.tenant_scope import TenantScope

    scope = TenantScope(tenant_id="tenant_x", user_id="user_y")
    bus_scope = adapter._to_memory_scope(scope)
    assert bus_scope.tenant_id == "tenant_x"
    assert bus_scope.user_id == "user_y"


def test_to_memory_scope_handles_no_user_id() -> None:
    """``user_id=None`` flows through cleanly."""
    from app.cognitive.protocols.tenant_scope import TenantScope

    scope = TenantScope(tenant_id="tenant_x", user_id=None)
    bus_scope = adapter._to_memory_scope(scope)
    assert bus_scope.tenant_id == "tenant_x"


@pytest.mark.asyncio
async def test_pin_propagates_authenticated_agent_and_workspace(monkeypatch) -> None:
    """RLS coordinates must survive the cognitive lifecycle adapter."""
    from app.cognitive.protocols.tenant_scope import TenantScope
    from app.memory import bus as bus_module
    from app.office.enums import WorkspaceCapability, WorkspaceKind
    from app.office.scope import WorkspaceScope

    workspace = WorkspaceScope(
        tenant_id="tenant_x",
        workspace_id="workspace_x",
        user_id="user_y",
        membership_id="membership_x",
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )

    class RecordingBus:
        call: dict[str, Any] | None = None

        async def pin(self, ref, **kwargs) -> None:
            self.call = {"ref": ref, **kwargs}

    recording_bus = RecordingBus()
    monkeypatch.setattr(bus_module, "get_memory_bus", lambda: recording_bus)
    scope = TenantScope(
        tenant_id="tenant_x",
        user_id="user_y",
        agent_id="agent_z",
        workspace=workspace,
    )

    await DefaultMemoryWriter().pin("d73e4585-6ec3-4d79-ae62-c1e7ca9055d1", 0.75, scope)

    assert recording_bus.call is not None
    assert recording_bus.call["user_id"] == "user_y"
    assert recording_bus.call["agent_id"] == "agent_z"
    assert recording_bus.call["workspace_id"] == "workspace_x"
