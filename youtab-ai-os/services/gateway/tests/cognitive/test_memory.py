"""Tests for ``app.cognitive.memory`` adapter."""

from __future__ import annotations

import pytest
from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    phase_pointer_raises,
    scope_for_tenant,
)
from app.cognitive.memory import (
    CognitiveMemoryQuery,
    CognitiveMemoryWriteRequest,
    MemoryCategoryRegistry,
    MemoryCategoryUnknown,
    MemoryDecayPolicy,
    MemoryInspector,
    MemoryReader,
    MemoryReflector,
    MemoryWriter,
)
from app.cognitive.memory.protocols import (
    DefaultMemoryCategoryRegistry,
    DefaultMemoryInspector,
    DefaultMemoryReader,
    DefaultMemoryReflector,
    DefaultMemoryWriter,
)

# ---------------------------------------------------------------------------
# Protocol conformance (defaults vs Protocol shapes).
# ---------------------------------------------------------------------------


def test_default_reader_conforms():
    assert_protocol_conforms(DefaultMemoryReader(), MemoryReader)


def test_default_writer_conforms():
    assert_protocol_conforms(DefaultMemoryWriter(), MemoryWriter)


def test_default_reflector_conforms():
    assert_protocol_conforms(DefaultMemoryReflector(), MemoryReflector)


def test_default_inspector_conforms():
    assert_protocol_conforms(DefaultMemoryInspector(), MemoryInspector)


def test_default_category_registry_conforms():
    assert_protocol_conforms(DefaultMemoryCategoryRegistry(), MemoryCategoryRegistry)


# ---------------------------------------------------------------------------
# Phase-pointer raises on unwired surfaces.
# ---------------------------------------------------------------------------


def test_reader_get_by_id_phase_pointer():
    scope = scope_for_tenant("tenant_a")
    phase_pointer_raises(
        lambda: DefaultMemoryReader().get_by_id("m_1", scope),
        phase="6.1",
    )


# REMOVED: test_inspector_inspect_lineage_phase_pointer
# Phase 6.1.9 (task #102) wired the ``inspect_lineage`` production body;
# it now delegates to ``MemoryBus.lineage_walk`` and parses the input
# ``memory_id`` via ``uuid.UUID(...)``. The pre-6.1.9 skeleton
# ``NotImplementedYet(phase="6.1")`` raise this test asserted no longer
# occurs. Coverage for the production path lives in the
# ``app.memory.bus`` test surface.


def test_inspector_list_by_user_phase_pointer():
    scope = scope_for_tenant("tenant_a")
    phase_pointer_raises(
        lambda: DefaultMemoryInspector().list_by_user("u_1", scope),
        phase="6.1",
    )


def test_inspector_delete_by_user_phase_pointer():
    scope = scope_for_tenant("tenant_a")
    phase_pointer_raises(
        lambda: DefaultMemoryInspector().delete_by_user("u_1", "GDPR Art. 17", scope),
        phase="7.M",
    )


def test_inspector_set_decay_policy_phase_pointer():
    scope = scope_for_tenant("tenant_a")
    policy = MemoryDecayPolicy(half_life_seconds=3600.0)
    phase_pointer_raises(
        lambda: DefaultMemoryInspector().set_decay_policy("m_1", policy, scope),
        phase="6.1",
    )


# ---------------------------------------------------------------------------
# MemoryCategoryUnknown.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recall_by_kind_unknown_raises():
    scope = scope_for_tenant("tenant_a")
    with pytest.raises(MemoryCategoryUnknown) as exc:
        await DefaultMemoryReader().recall_by_kind("not_a_category", scope)
    assert exc.value.category == "not_a_category"
    assert exc.value.error_code == "cognitive_memory_category_unknown"


@pytest.mark.asyncio
async def test_remember_unknown_kind_raises():
    scope = scope_for_tenant("tenant_a")
    req = CognitiveMemoryWriteRequest(content="hello", kind="not_a_category", source="chat_turn")
    with pytest.raises(MemoryCategoryUnknown):
        await DefaultMemoryWriter().remember(req, scope)


# ---------------------------------------------------------------------------
# Category registry mirrors MemoryKind.
# ---------------------------------------------------------------------------


def test_category_registry_mirrors_memory_category():
    """Per ADR 0008 anti-collapse invariant, the cognitive ``categories()``
    surface mirrors the 8-value ``MemoryCategory`` (foundational cognitive
    layer), NOT the 7-value ``MemoryKind`` (storage-layer hierarchy).
    Production exposes ``storage_kinds()`` separately for the MemoryKind
    surface. Test renamed + retargeted to match the production contract
    (Phase 6.1.2 split that landed after this test was originally written).
    """
    from app.memory.types import MemoryCategory

    reg = DefaultMemoryCategoryRegistry()
    expected = tuple(c.value for c in MemoryCategory)
    assert reg.categories() == expected


def test_category_registry_storage_kinds_mirrors_memory_kind():
    """Sibling assertion: ``storage_kinds()`` mirrors ``MemoryKind``
    (preserves the original test intent against the actual storage-layer
    surface)."""
    from app.memory.types import MemoryKind

    reg = DefaultMemoryCategoryRegistry()
    expected = tuple(k.value for k in MemoryKind)
    assert reg.storage_kinds() == expected


def test_category_registry_is_category_known():
    reg = DefaultMemoryCategoryRegistry()
    assert reg.is_category_known("episodic")
    assert not reg.is_category_known("definitely_not_a_kind")


# ---------------------------------------------------------------------------
# Shape validation.
# ---------------------------------------------------------------------------


def test_cognitive_memory_query_frozen():
    q = CognitiveMemoryQuery(query="hello")
    with pytest.raises(Exception):
        q.query = "mutated"


def test_memory_decay_policy_clamped():
    with pytest.raises(Exception):
        MemoryDecayPolicy(half_life_seconds=-1.0)
    with pytest.raises(Exception):
        MemoryDecayPolicy(half_life_seconds=3600.0, floor=2.0)
