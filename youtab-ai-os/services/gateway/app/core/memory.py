"""Legacy ``MemoryEngine`` — preserved as a thin compatibility shim.

The real memory subsystem lives in ``app.memory`` (Phase 1). This file
remains for two reasons:

1. The ``/v1/memory/{user_id}`` endpoint and the chat-completion path in
   ``app.main`` import it directly.
2. Customers using the v3.x SDK depend on the ``MemoryEngine`` symbol.

Both call sites are funneled through ``app.memory.bus.MemoryBus`` so the
new architecture is the only durable storage path. This shim is on the
deprecation track; remove after the v4 SDK ships (Phase 9).
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import get_memory_bus
from app.memory.types import EventSource, MemoryEvent, MemoryKind, MemoryScope
from app.memory.workspace_authority import resolve_private_memory_workspace
from app.office.enums import WorkspaceCapability
from app.office.scope import WorkspaceScope


class MemoryEngine:
    """Backwards-compatible facade over ``app.memory.MemoryBus``.

    ``store_interaction`` writes only through the governed episodic store.
    The legacy ``memory_records`` shadow is read-only history: continuing to
    populate it would bypass tenant authority, lifecycle and truthful receipts.
    ``retrieve_context`` returns the legacy-shaped payload but its source
    of truth is the new episodic table.
    """

    async def store_interaction(
        self,
        tenant_id: str,
        user_id: str,
        message: str,
        response: str,
        *,
        workspace: WorkspaceScope | None = None,
    ) -> dict:
        # Authoritative storage — through the bus, with PII detection,
        # importance scoring, and embedding.
        workspace = workspace or resolve_private_memory_workspace(
            principal_user_id=user_id,
            required_capabilities={WorkspaceCapability.WRITE_CONTENT},
        )
        bus = get_memory_bus()
        scope = MemoryScope(tenant_id=tenant_id, user_id=user_id, workspace=workspace)
        receipt = await bus.remember(
            MemoryEvent(
                scope=scope,
                authority=personal_write_authority(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    agent_id=None,
                    operation=MemoryOperation.WRITE,
                    purpose=MemoryPurpose.CONVERSATION_CONTINUITY,
                    consent_basis=MemoryConsentBasis.AUTHENTICATED_INTERACTION,
                    retention_class=MemoryRetentionClass.STANDARD,
                    source_surface="legacy_memory_engine",
                    correlation_id=str(uuid4()),
                    workspace=workspace,
                ),
                kind=MemoryKind.EPISODIC,
                source=EventSource.CHAT_TURN,
                content=f"User: {message}\nAssistant: {response}",
                occurred_at=datetime.now(UTC),
                tags=["chat"],
                provenance={"channel": "legacy_memory_engine"},
            )
        )
        if receipt.dropped:
            return {
                "stored": False,
                "disposition": "skipped_by_policy",
                "memory_id": None,
            }
        return {
            "stored": True,
            "disposition": "persisted",
            "memory_id": str(receipt.ref.id),
        }

    async def retrieve_context(
        self,
        tenant_id: str,
        user_id: str,
        *,
        workspace: WorkspaceScope | None = None,
    ) -> dict:
        from app.memory.types import RecallQuery

        workspace = workspace or resolve_private_memory_workspace(
            principal_user_id=user_id,
            required_capabilities={WorkspaceCapability.READ_CONTENT},
        )
        bus = get_memory_bus()
        scope = MemoryScope(tenant_id=tenant_id, user_id=user_id, workspace=workspace)
        result = await bus.recall(
            RecallQuery(
                scope=scope,
                query_text=" ",  # the legacy endpoint passes no query
                limit=20,
                kinds=[MemoryKind.EPISODIC, MemoryKind.REFLECTIVE],
            )
        )
        return {
            "user_id": user_id,
            "count": len(result.hits),
            "records": [
                {"message": h.content, "kind": h.kind.value, "importance": h.importance}
                for h in result.hits
            ],
        }
