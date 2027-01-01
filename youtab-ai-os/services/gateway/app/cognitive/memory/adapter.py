"""Phase 6.1.9 — capability-layer adapter.

Wraps the Phase 6.1.4-6.1.8 :class:`app.memory.bus.MemoryBus`
capabilities behind plain async functions that take a
:class:`app.cognitive.protocols.tenant_scope.TenantScope` envelope.

**Purpose:** the cognitive substrate's downstream consumers (Phase
6.4 cognitive loop, Phase 7.M memory inspector, the 6 capability
layers from design doc §11.1) need a stable adapter that
(a) accepts cognitive-layer tenancy envelopes,
(b) constructs the appropriate ``MemoryScope`` for the bus, and
(c) routes the call to the production MemoryBus singleton.

**Per-capability surface** (operator-locked 2026-05-16, Q2):
each adapter function corresponds to one of the bus methods. Callers
import the function directly rather than going through a protocol.
This mirrors the per-capability style of the integration test matrix.

**Tenancy ironclad:** every adapter function takes ``TenantScope``;
the function constructs ``MemoryScope`` from the scope's ``tenant_id``
+ ``user_id`` before invoking the bus. Cross-tenant requests cannot
sneak through because the adapter never accepts a free-form
``tenant_id`` argument.

**No new functionality.** This module is a wire-through — the bus
methods are unchanged. After Phase 6.1.9 lands, downstream cognitive
phases (6.4 loop, 7.M UI) consume this adapter rather than importing
``app.memory.bus`` directly.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from app.cognitive.protocols.tenant_scope import TenantScope

# ---------------------------------------------------------------------------
# Internal helpers — keep bus imports lazy so test fixtures can stub the
# bus without triggering its full dependency chain (embeddings + pii +
# importance) at import time.
# ---------------------------------------------------------------------------


def _to_memory_scope(scope: TenantScope) -> Any:
    """Convert a cognitive-layer :class:`TenantScope` to a bus-layer
    :class:`app.memory.types.MemoryScope`."""
    from app.memory.types import MemoryScope

    return MemoryScope(
        tenant_id=scope.tenant_id,
        user_id=scope.user_id,
        agent_id=scope.agent_id,
        workspace=scope.workspace,
    )


def _bus() -> Any:
    """Return the bus singleton — late import so tests can monkeypatch."""
    from app.memory.bus import get_memory_bus

    return get_memory_bus()


def _memory_ref(memory_id: str, scope: TenantScope) -> Any:
    """Build a :class:`MemoryRef` envelope from an ID + scope.

    Defaults to ``MemoryKind.EPISODIC`` — most cognitive consumers
    operate on episodic memories. Callers needing a different kind
    construct the ref themselves and pass it to the bus directly.
    """
    from app.memory.types import MemoryKind, MemoryRef

    return MemoryRef(
        id=uuid.UUID(memory_id),
        kind=MemoryKind.EPISODIC,
        tenant_id=scope.tenant_id,
    )


# ---------------------------------------------------------------------------
# 1 — Lineage capability (Phase 6.1.4).
# ---------------------------------------------------------------------------


async def record_consumption(
    *,
    consumer_memory_id: str,
    source_memory_ids: tuple[str, ...],
    scope: TenantScope,
    consumption_kind: str,
    agent_id: str | None = None,
    run_id: str | None = None,
) -> list[Any]:
    """Record N lineage edges + 1 audit row.

    Returns the list of :class:`LineageEdgeRef` produced. Tenancy
    rejection raises :class:`CrossTenantLineageRejected` upstream.
    """
    from app.memory.types import ConsumptionKind  # noqa: F401 — validates Literal

    consumer_ref = _memory_ref(consumer_memory_id, scope)
    source_refs = tuple(_memory_ref(sid, scope) for sid in source_memory_ids)
    return await _bus().record_consumption(
        consumer_ref=consumer_ref,
        source_refs=source_refs,
        consumption_kind=consumption_kind,  # type: ignore[arg-type]
        agent_id=agent_id,
        run_id=run_id,
    )


async def lineage_walk(
    *,
    memory_id: str,
    direction: str,
    scope: TenantScope,
    max_depth: int | None = None,
) -> list[Any]:
    """Iterative BFS over the lineage graph from the given memory."""
    from app.memory.limits import MAX_LINEAGE_DEPTH

    ref = _memory_ref(memory_id, scope)
    return await _bus().lineage_walk(
        ref,
        scope=_to_memory_scope(scope),
        direction=direction,  # type: ignore[arg-type]
        max_depth=max_depth if max_depth is not None else MAX_LINEAGE_DEPTH,
    )


async def explain_action(
    *,
    action_memory_id: str,
    scope: TenantScope,
) -> Any:
    """Return the structured ActionExplanation for the given memory."""
    ref = _memory_ref(action_memory_id, scope)
    return await _bus().explain_action(ref, scope=_to_memory_scope(scope))


# ---------------------------------------------------------------------------
# 2 — Multimodal artifact capability (Phase 6.1.5).
# ---------------------------------------------------------------------------


async def attach_artifact(
    *,
    memory_id: str,
    scope: TenantScope,
    artifact_kind: str,
    storage_ref: str,
    mime_type: str | None = None,
    size_bytes: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Attach one artifact to a memory row + emit audit row."""
    from app.memory.types import ArtifactSpec

    ref = _memory_ref(memory_id, scope)
    spec = ArtifactSpec(
        artifact_kind=artifact_kind,  # type: ignore[arg-type]
        storage_ref=storage_ref,
        mime_type=mime_type,
        size_bytes=size_bytes,
        metadata=metadata or {},
    )
    return await _bus().attach_artifact(ref, spec, scope=_to_memory_scope(scope))


async def recall_with_artifacts(
    *,
    scope: TenantScope,
    query_text: str,
    limit: int = 8,
) -> list[Any]:
    """Run recall + enrich each hit with its attached artifacts."""
    from app.memory.types import RecallQuery

    query = RecallQuery(
        scope=_to_memory_scope(scope),
        query_text=query_text,
        limit=limit,
    )
    return await _bus().recall_with_artifacts(query)


# ---------------------------------------------------------------------------
# 3 — Reflection-link + recall modes + explain_recall (Phase 6.1.6).
# ---------------------------------------------------------------------------


async def reflections_for(
    *,
    memory_id: str,
    scope: TenantScope,
) -> list[Any]:
    """Return the reflections that cite ``memory_id`` as a source."""
    ref = _memory_ref(memory_id, scope)
    return await _bus().reflections_for(ref, scope=_to_memory_scope(scope))


async def recall_by_category(
    *,
    scope: TenantScope,
    query_text: str,
    category: str,
    limit: int = 8,
) -> Any:
    """Filtered recall — only hits whose foundational
    ``cognitive_category`` matches the given category."""
    from app.memory.types import RecallQuery

    query = RecallQuery(
        scope=_to_memory_scope(scope),
        query_text=query_text,
        limit=limit,
    )
    return await _bus().recall_by_category(query, category)


async def recall_by_engineering_kind(
    *,
    scope: TenantScope,
    query_text: str,
    engineering_kind: str,
    limit: int = 8,
) -> Any:
    """Filtered recall — only hits whose memory_id has an
    overlay row of the given engineering kind."""
    from app.memory.types import RecallQuery

    query = RecallQuery(
        scope=_to_memory_scope(scope),
        query_text=query_text,
        limit=limit,
    )
    return await _bus().recall_by_engineering_kind(query, engineering_kind)


async def explain_recall(
    *,
    scope: TenantScope,
    query_text: str,
    hit_id: str,
    limit: int = 8,
) -> Any:
    """Re-run recall + extract the score breakdown for ``hit_id``."""
    from app.memory.types import RecallQuery

    query = RecallQuery(
        scope=_to_memory_scope(scope),
        query_text=query_text,
        limit=limit,
    )
    return await _bus().explain_recall(query, uuid.UUID(hit_id))


# ---------------------------------------------------------------------------
# 4 — Selective-memory + compaction + decay log (Phase 6.1.8).
# ---------------------------------------------------------------------------


async def compact_memories(
    *,
    scope: TenantScope,
    dry_run: bool = False,
) -> Any:
    """Run one compaction pass for the tenant."""
    return await _bus().compact_memories(_to_memory_scope(scope), dry_run=dry_run)


async def decay_log(
    *,
    scope: TenantScope,
    since: datetime | None = None,
) -> list[Any]:
    """Unified decay timeline for the tenant since the given timestamp."""
    return await _bus().decay_log(_to_memory_scope(scope), since=since)


__all__ = [
    "attach_artifact",
    "compact_memories",
    "decay_log",
    "explain_action",
    "explain_recall",
    "lineage_walk",
    "recall_by_category",
    "recall_by_engineering_kind",
    "recall_with_artifacts",
    "record_consumption",
    "reflections_for",
]
