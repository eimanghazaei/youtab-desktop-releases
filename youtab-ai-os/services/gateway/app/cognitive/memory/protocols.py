"""Cognitive-memory protocol surface.

Six protocols that downstream cognitive phases (6.1 memory expansion,
6.4 cognitive loop, 7.M memory inspector UI) consume in type hints.

Phase 6.0 ships default skeleton implementations of
:class:`MemoryReader` + :class:`MemoryWriter` + :class:`MemoryReflector`
that delegate to ``get_memory_bus()``. Methods that require 8-category
schema (lineage, decay admin) raise :class:`NotImplementedYet` with
``phase="6.1"``.
"""

from __future__ import annotations

from typing import Any, Protocol

from app.cognitive.memory.models import (
    CognitiveMemoryQuery,
    CognitiveMemoryWriteRequest,
    MemoryDecayPolicy,
    MemoryLineageNode,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope


class MemoryReader(Protocol):
    """Read side of the cognitive memory adapter."""

    async def recall(
        self,
        query: CognitiveMemoryQuery,
        scope: TenantScope,
    ) -> list[dict[str, Any]]:
        """Return hits ordered by composite score. Default impl
        delegates to :meth:`app.memory.bus.MemoryBus.recall`."""
        ...

    async def recall_by_kind(
        self,
        kind: str,
        scope: TenantScope,
        *,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Return rows of a single memory category."""
        ...

    def get_by_id(
        self,
        memory_id: str,
        scope: TenantScope,
    ) -> dict[str, Any] | None:
        """Fetch a single row by id; returns None if not found."""
        ...


class MemoryWriter(Protocol):
    """Write side of the cognitive memory adapter."""

    async def remember(
        self,
        event: CognitiveMemoryWriteRequest,
        scope: TenantScope,
    ) -> dict[str, Any]:
        """Persist a memory row through the bus. Returns a structured
        result with the new ``memory_id`` and PII redaction status."""
        ...

    async def forget(
        self,
        memory_id: str,
        reason: str,
        scope: TenantScope,
    ) -> dict[str, Any]:
        """Erase a memory row (delegates to :meth:`MemoryBus.forget`).

        Returns the :class:`~app.memory.tombstone.ForgetOutcome` shape.
        Implementations MUST report the disposition they achieved: the
        ``disposition`` key is ``"forgotten"`` only when the memory is
        unrecallable through every read path. There is no cadence to defer to
        — the previous contract promised that "the forgetting sweep archives
        on its own cadence", and no such sweep exists."""
        ...

    async def pin(
        self,
        memory_id: str,
        decay_floor: float,
        scope: TenantScope,
    ) -> None:
        """Protect a memory from forgetting until manually unpinned."""
        ...


class MemoryReflector(Protocol):
    """Reflection write surface — produces higher-order beliefs from
    the recent memory window. Phase 6.0 default delegates to
    :meth:`MemoryBus.reflect`; structured reflection rows live in
    :mod:`app.cognitive.reflection` and are wired into the cognitive
    loop in Phase 6.4."""

    async def reflect(self, scope: TenantScope) -> dict[str, Any]:
        """Trigger a reflection cycle; return the produced reflection
        row's metadata."""
        ...


class MemoryInspector(Protocol):
    """User-facing inspection + editing surface.

    Phase 7.M consumes this for the GDPR Art. 17 memory inspector UI
    (Operating Principle 7 sub-rule 3: user agency over memory).
    Phase 6.0 ships the protocol; all methods raise
    :class:`NotImplementedYet` with ``phase="6.1"`` because the
    lineage + decay schema lands in Phase 6.1.
    """

    def inspect_lineage(
        self,
        memory_id: str,
        scope: TenantScope,
    ) -> list[MemoryLineageNode]:
        """Walk the provenance chain for a memory row."""
        ...

    def list_by_user(
        self,
        user_id: str,
        scope: TenantScope,
        *,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return memory rows associated with ``user_id``."""
        ...

    def delete_by_user(
        self,
        user_id: str,
        reason: str,
        scope: TenantScope,
    ) -> int:
        """GDPR Art. 17 erasure path. Returns the count of rows
        deleted."""
        ...

    def set_decay_policy(
        self,
        memory_id: str,
        policy: MemoryDecayPolicy,
        scope: TenantScope,
    ) -> None:
        """Replace the per-row decay policy."""
        ...


class MemoryCategoryRegistry(Protocol):
    """Registry of known memory categories.

    Phase 6.0 mirrors :class:`app.memory.types.MemoryKind` (7 kinds).
    Phase 6.1 expands to 8 categories (adds emotional/contextual and
    splits a few existing ones). Adding a category is a registry
    update — not a schema change at the cognitive-layer protocol
    level.
    """

    def categories(self) -> tuple[str, ...]:
        """Return the tuple of registered category names."""
        ...

    def is_category_known(self, name: str) -> bool:
        """True iff ``name`` is currently registered."""
        ...


# ---------------------------------------------------------------------------
# Default implementations — delegate to MemoryBus where the substrate exists,
# raise NotImplementedYet where Phase 6.1 has to fill in.
# ---------------------------------------------------------------------------


class DefaultMemoryReader:
    """Delegates :meth:`recall` and :meth:`recall_by_kind` to
    :class:`MemoryBus`. ``get_by_id`` raises ``NotImplementedYet``
    (Phase 6.1) because the bus does not currently expose a direct
    by-id lookup; downstream callers either use recall or wait for 6.1."""

    async def recall(
        self,
        query: CognitiveMemoryQuery,
        scope: TenantScope,
    ) -> list[dict[str, Any]]:
        from app.memory.bus import get_memory_bus
        from app.memory.types import MemoryScope, RecallQuery

        bus = get_memory_bus()
        bus_scope = MemoryScope(
            tenant_id=scope.tenant_id,
            # NOT ``or ""``. An empty string is a real user id to the
            # scoped query and matches neither this caller's rows nor the
            # unowned (``user_id IS NULL``) ones, so it would silently
            # return nothing. ``None`` is the explicit unowned scope.
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            workspace=scope.workspace,
        )
        result = await bus.recall(
            RecallQuery(
                scope=bus_scope,
                query_text=query.query,
                limit=query.limit,
            )
        )
        return [hit.model_dump() for hit in result.hits]

    async def recall_by_kind(
        self,
        kind: str,
        scope: TenantScope,
        *,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        from app.memory.bus import get_memory_bus
        from app.memory.types import MemoryKind, MemoryScope, RecallQuery

        try:
            kind_enum = MemoryKind(kind)
        except ValueError as exc:
            from app.cognitive.memory.errors import MemoryCategoryUnknown

            raise MemoryCategoryUnknown(kind) from exc

        bus = get_memory_bus()
        bus_scope = MemoryScope(
            tenant_id=scope.tenant_id,
            # NOT ``or ""``. An empty string is a real user id to the
            # scoped query and matches neither this caller's rows nor the
            # unowned (``user_id IS NULL``) ones, so it would silently
            # return nothing. ``None`` is the explicit unowned scope.
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            workspace=scope.workspace,
        )
        result = await bus.recall(
            RecallQuery(
                scope=bus_scope,
                query_text=" ",
                kinds=(kind_enum,),
                limit=limit,
            )
        )
        return [hit.model_dump() for hit in result.hits]

    def get_by_id(
        self,
        memory_id: str,
        scope: TenantScope,
    ) -> dict[str, Any] | None:
        raise NotImplementedYet(
            "MemoryReader.get_by_id requires the lineage schema",
            phase="6.1",
        )


class DefaultMemoryWriter:
    """Delegates to :class:`MemoryBus` for the basic write/forget/pin
    paths."""

    async def remember(
        self,
        event: CognitiveMemoryWriteRequest,
        scope: TenantScope,
    ) -> dict[str, Any]:
        from app.memory.authority import (
            MemoryConsentBasis,
            MemoryOperation,
            MemoryPurpose,
            MemoryRetentionClass,
            personal_write_authority,
        )
        from app.memory.bus import get_memory_bus
        from app.memory.types import (
            EventSource,
            MemoryEvent,
            MemoryKind,
            MemoryScope,
        )

        try:
            kind_enum = MemoryKind(event.kind)
        except ValueError as exc:
            from app.cognitive.memory.errors import MemoryCategoryUnknown

            raise MemoryCategoryUnknown(event.kind) from exc

        try:
            source_enum = EventSource(event.source)
        except ValueError as exc:
            from app.memory.bus import MemoryAuthorityRefusedError

            raise MemoryAuthorityRefusedError(
                "cognitive Memory writer source is not a trusted server source"
            ) from exc

        authority_by_source = {
            EventSource.OBSERVATION: (
                MemoryPurpose.CONSOLIDATION,
                MemoryConsentBasis.GOVERNED_MAINTENANCE,
            ),
            EventSource.SYSTEM: (
                MemoryPurpose.CONSOLIDATION,
                MemoryConsentBasis.GOVERNED_MAINTENANCE,
            ),
            EventSource.TOOL_RESULT: (
                MemoryPurpose.CONSOLIDATION,
                MemoryConsentBasis.GOVERNED_MAINTENANCE,
            ),
            EventSource.AGENT_PLAN: (
                MemoryPurpose.CONSOLIDATION,
                MemoryConsentBasis.GOVERNED_MAINTENANCE,
            ),
            EventSource.REFLECTION: (
                MemoryPurpose.REFLECTION,
                MemoryConsentBasis.INHERITED_SOURCE_GRANT,
            ),
        }
        authority_values = authority_by_source.get(source_enum)
        if authority_values is None:
            from app.memory.bus import MemoryAuthorityRefusedError

            raise MemoryAuthorityRefusedError(
                "cognitive Memory writer has no trusted grant for this source"
            )

        bus = get_memory_bus()
        bus_scope = MemoryScope(
            tenant_id=scope.tenant_id,
            # NOT ``or ""``. An empty string is a real user id to the
            # scoped query and matches neither this caller's rows nor the
            # unowned (``user_id IS NULL``) ones, so it would silently
            # return nothing. ``None`` is the explicit unowned scope.
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            workspace=scope.workspace,
        )
        correlation_id = scope.request_trace_id or scope.session_id
        if not correlation_id:
            from app.memory.bus import MemoryAuthorityRefusedError

            raise MemoryAuthorityRefusedError(
                "cognitive Memory writer requires a server correlation identity"
            )
        result = await bus.remember(
            MemoryEvent(
                scope=bus_scope,
                authority=personal_write_authority(
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    agent_id=scope.agent_id,
                    operation=MemoryOperation.WRITE,
                    purpose=authority_values[0],
                    consent_basis=authority_values[1],
                    retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                    source_surface="cognitive_memory_protocol",
                    correlation_id=correlation_id,
                    workspace=scope.workspace,
                ),
                kind=kind_enum,
                source=source_enum,
                content=event.content,
                provenance=event.metadata,
            )
        )
        return result.model_dump()

    async def forget(
        self,
        memory_id: str,
        reason: str,
        scope: TenantScope,
    ) -> dict[str, Any]:
        """Refuse until this adapter receives independent lifecycle authority.

        ``TenantScope`` authenticates coordinates but does not prove a delete
        confirmation/grant. This dormant adapter therefore cannot turn an
        ordinary Agent/cognitive invocation into destructive authority.
        """
        from app.memory.bus import MemoryAuthorityRefusedError

        del memory_id, reason, scope
        # TenantScope proves coordinates, not lifecycle consent. Until this
        # adapter receives a separately admitted delete grant, manufacturing
        # EXPLICIT_USER_ACTION from a trace/session id would let an internal
        # Agent self-authorize destructive lifecycle work.
        raise MemoryAuthorityRefusedError(
            "cognitive Memory erasure has no admitted lifecycle authority resolver"
        )

    async def pin(
        self,
        memory_id: str,
        decay_floor: float,
        scope: TenantScope,
    ) -> None:
        import uuid

        from app.memory.bus import get_memory_bus
        from app.memory.types import MemoryKind, MemoryRef

        bus = get_memory_bus()
        await bus.pin(
            MemoryRef(
                id=uuid.UUID(memory_id),
                kind=MemoryKind.EPISODIC,
                tenant_id=scope.tenant_id,
            ),
            decay_floor=decay_floor,
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            workspace_id=scope.workspace.workspace_id if scope.workspace else None,
        )


class DefaultMemoryReflector:
    """Delegates to :meth:`MemoryBus.reflect`."""

    async def reflect(self, scope: TenantScope) -> dict[str, Any]:
        from app.memory.authority import (
            MemoryConsentBasis,
            MemoryOperation,
            MemoryPurpose,
            MemoryRetentionClass,
            personal_write_authority,
        )
        from app.memory.bus import get_memory_bus
        from app.memory.types import MemoryScope, ReflectionScope

        bus = get_memory_bus()
        bus_scope = MemoryScope(
            tenant_id=scope.tenant_id,
            # NOT ``or ""``. An empty string is a real user id to the
            # scoped query and matches neither this caller's rows nor the
            # unowned (``user_id IS NULL``) ones, so it would silently
            # return nothing. ``None`` is the explicit unowned scope.
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            workspace=scope.workspace,
        )
        correlation_id = scope.request_trace_id or scope.session_id
        if not correlation_id:
            from app.memory.bus import MemoryAuthorityRefusedError

            raise MemoryAuthorityRefusedError(
                "cognitive reflection requires a server correlation identity"
            )
        rs = ReflectionScope(
            scope=bus_scope,
            authority=personal_write_authority(
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                agent_id=scope.agent_id,
                operation=MemoryOperation.REFLECT,
                purpose=MemoryPurpose.REFLECTION,
                consent_basis=MemoryConsentBasis.INHERITED_SOURCE_GRANT,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="cognitive_memory_protocol",
                correlation_id=correlation_id,
                workspace=scope.workspace,
            ),
        )
        result = await bus.reflect(rs)
        return result.model_dump()


class DefaultMemoryInspector:
    """All methods raise ``NotImplementedYet(phase="6.1")``. Phase 6.1
    + 7.M wire the real inspector."""

    def inspect_lineage(
        self,
        memory_id: str,
        scope: TenantScope,
    ) -> list[MemoryLineageNode]:
        """Phase 6.1.9 wire-through: delegate to
        :meth:`app.memory.bus.MemoryBus.lineage_walk` and convert the
        edge list to :class:`MemoryLineageNode` rows.

        Walk direction is BACKWARD (consumer → sources) — this is the
        standard "where did this memory come from?" inspector use
        case. Phase 7.M memory-inspector UI wraps this method as an
        HTTP endpoint.

        Bounded by :data:`app.memory.limits.MAX_LINEAGE_DEPTH=8`; a
        chain that exceeds the bound raises
        :class:`app.memory.limits.LineageDepthExceeded` upstream from
        the bus.
        """
        import asyncio
        import uuid

        from app.memory.bus import get_memory_bus
        from app.memory.types import MemoryKind, MemoryRef, MemoryScope

        bus = get_memory_bus()
        ref = MemoryRef(
            id=uuid.UUID(memory_id),
            kind=MemoryKind.EPISODIC,
            tenant_id=scope.tenant_id,
        )
        # ND-09: a lineage walk is a memory read, so it needs the
        # principal, not just the tenant the ref carries.
        edges = asyncio.run(
            bus.lineage_walk(
                ref,
                scope=MemoryScope(
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    agent_id=scope.agent_id,
                    workspace=scope.workspace,
                ),
                direction="backward",
            )
        )

        # Group sources by their consumer; each unique consumer becomes
        # one MemoryLineageNode whose parent_ids is the source list.
        sources_by_consumer: dict[str, list[str]] = {}
        info_by_consumer: dict[str, dict[str, object]] = {}
        for edge in edges:
            sources_by_consumer.setdefault(edge.consumer_id, []).append(edge.source_id)
            # Use the first edge encountered for derivation context; if
            # multiple edges share a consumer, they all sit at the same
            # logical step.
            info_by_consumer.setdefault(
                edge.consumer_id,
                {
                    "derived_by": edge.agent_id or "system",
                    "derived_at": edge.recorded_at,
                    "consolidation_kind": edge.consumption_kind,
                },
            )

        return [
            MemoryLineageNode(
                memory_id=consumer_id,
                parent_ids=tuple(parents),
                derived_by=str(info_by_consumer[consumer_id]["derived_by"]),
                derived_at=info_by_consumer[consumer_id]["derived_at"],  # type: ignore[arg-type]
                consolidation_kind=info_by_consumer[consumer_id]["consolidation_kind"],  # type: ignore[arg-type]
            )
            for consumer_id, parents in sources_by_consumer.items()
        ]

    def list_by_user(
        self,
        user_id: str,
        scope: TenantScope,
        *,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        raise NotImplementedYet(
            "MemoryInspector.list_by_user requires the 6.1 user-scoped index",
            phase="6.1",
        )

    def delete_by_user(
        self,
        user_id: str,
        reason: str,
        scope: TenantScope,
    ) -> int:
        raise NotImplementedYet(
            "MemoryInspector.delete_by_user requires the 7.M GDPR-erasure path",
            phase="7.M",
        )

    def set_decay_policy(
        self,
        memory_id: str,
        policy: MemoryDecayPolicy,
        scope: TenantScope,
    ) -> None:
        raise NotImplementedYet(
            "MemoryInspector.set_decay_policy requires the 6.1 decay-applier",
            phase="6.1",
        )


class DefaultMemoryCategoryRegistry:
    """Phase 6.1.9 wire-through: returns the 8 foundational cognitive
    categories from :class:`app.memory.types.MemoryCategory` (Phase
    6.1.2).

    Per ADR 0008 anti-collapse invariant, the 8-category set is the
    canonical foundational layer for human-compatible cognition. The
    7-value :class:`MemoryKind` (storage-layer hierarchy) remains
    available via ``storage_kinds()`` for callers that need the
    durable-layer enumeration.
    """

    def categories(self) -> tuple[str, ...]:
        from app.memory.types import MemoryCategory

        return tuple(c.value for c in MemoryCategory)

    def is_category_known(self, name: str) -> bool:
        return name in self.categories()

    def storage_kinds(self) -> tuple[str, ...]:
        """Return the 7-value storage-layer hierarchy (memory.md §3)."""
        from app.memory.types import MemoryKind

        return tuple(k.value for k in MemoryKind)


__all__ = [
    "DefaultMemoryCategoryRegistry",
    "DefaultMemoryInspector",
    "DefaultMemoryReader",
    "DefaultMemoryReflector",
    "DefaultMemoryWriter",
    "MemoryCategoryRegistry",
    "MemoryInspector",
    "MemoryReader",
    "MemoryReflector",
    "MemoryWriter",
]
