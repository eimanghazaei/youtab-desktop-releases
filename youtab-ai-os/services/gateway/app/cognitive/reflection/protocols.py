"""Reflection writer + retriever + per-role policy protocols.

Phase 6.0 ships default implementations of writer + retriever that
delegate to :class:`app.memory.bus.MemoryBus`. Per-role
:class:`ReflectionPolicy` instances raise
:class:`NotImplementedYet(phase="6.5")` because per-role reflection
policy lands with the multi-agent role expansion.
"""

from __future__ import annotations

from typing import Any, Protocol

from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.reflection.models import (
    ReflectionQuery,
    ReflectionRetrievalKey,
    ReflectionRetrievalResult,
    ReflectionRow,
)


class ReflectionWriter(Protocol):
    """Writer side. Phase 6.0 default delegates to MemoryBus.reflect
    plus a structured row stamp."""

    async def write(self, row: ReflectionRow, scope: TenantScope) -> ReflectionRetrievalKey: ...


class ReflectionRetriever(Protocol):
    """Reader side. Phase 6.0 default delegates to
    ``MemoryBus.recall(kind=REFLECTIVE)`` and re-hydrates rows into
    :class:`ReflectionRow` shapes."""

    async def get(
        self,
        query: ReflectionQuery,
        scope: TenantScope,
    ) -> ReflectionRetrievalResult: ...

    def get_by_key(
        self,
        key: ReflectionRetrievalKey,
        scope: TenantScope,
    ) -> ReflectionRow | None: ...


class ReflectionPolicy(Protocol):
    """Per-role policy that decides:

    * When to reflect (after every action / on failure only / on
      approval-gate transitions / never).
    * Which fields of the row are mandatory for this role.
    * Whether the reflection retrieval surfaces in the next similar
      action's context.

    Phase 6.0 ships only the protocol shape; concrete policies for the
    differentiated roles (planner / proposer / reviewer / tester /
    debugger / approver / safety-reviewer) ship in Phase 6.0.8's
    runtime-shape batch + Phase 6.5's role expansion.
    """

    def should_reflect(
        self,
        role: str,
        action_class: str,
        outcome_hint: str | None,
        scope: TenantScope,
    ) -> bool: ...

    def mandatory_fields(self, role: str) -> tuple[str, ...]: ...

    def surface_to_next_context(self, role: str) -> bool: ...


# ---------------------------------------------------------------------------
# Default implementations.
# ---------------------------------------------------------------------------


class DefaultReflectionWriter:
    """Delegates to :meth:`MemoryBus.reflect` for the write side, then
    returns a :class:`ReflectionRetrievalKey` derived from the bus
    response.

    Phase 6.0.3's :class:`ReflectionSink` does the same write path
    plus the tenant-boundary precondition check (Amendment §C
    invariant 1). At 6.0.2 the writer here is the unprotected path —
    callers must already be inside their own tenant scope.
    """

    async def write(self, row: ReflectionRow, scope: TenantScope) -> ReflectionRetrievalKey:
        from app.cognitive.reflection.errors import ReflectionRowInvalid

        # Tenancy check — refuse rows that do not match the scope.
        if row.tenant_id != scope.tenant_id:
            raise ReflectionRowInvalid(
                f"row.tenant_id {row.tenant_id!r} does not match scope.tenant_id {scope.tenant_id!r}"
            )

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

        bus = get_memory_bus()
        bus_scope = MemoryScope(
            tenant_id=scope.tenant_id,
            # NOT ``or ""``. An empty string is a real user id to the
            # scoped query and matches neither this caller's rows nor the
            # unowned (``user_id IS NULL``) ones, so it would silently
            # return nothing. ``None`` is the explicit unowned scope.
            user_id=scope.user_id,
            agent_id=row.emitted_by_agent_id,
            run_id=row.emitted_by_run_id,
        )
        # The reflection row's content is serialised into the memory
        # event's content field; the structured fields live in metadata
        # so retrieval can rehydrate them.
        content = row.lessons_pii_redacted or row.intended_outcome or row.action_class
        event = MemoryEvent(
            scope=bus_scope,
            authority=personal_write_authority(
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                agent_id=row.emitted_by_agent_id,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.REFLECTION,
                consent_basis=MemoryConsentBasis.INHERITED_SOURCE_GRANT,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="cognitive_reflection_protocol",
                correlation_id=row.emitted_by_run_id or scope.request_trace_id or row.action_class,
            ),
            kind=MemoryKind.REFLECTIVE,
            source=EventSource.REFLECTION,
            content=content,
            provenance={
                "action_class": row.action_class,
                "outcome": row.outcome.value,
                "intended_outcome": row.intended_outcome,
                "alternative_considered": row.alternative_considered,
                "alternative_rejected_reason": row.alternative_rejected_reason,
                "would_repeat": row.would_repeat,
                "emitted_by_agent_id": row.emitted_by_agent_id,
                "emitted_by_run_id": row.emitted_by_run_id,
                **row.metadata,
            },
        )
        result = await bus.remember(event)
        if result.dropped:
            from app.cognitive.reflection.errors import ReflectionRowInvalid

            raise ReflectionRowInvalid("reflection Memory write was not durably persisted")
        return ReflectionRetrievalKey(
            key=str(result.ref.id),
            action_class=row.action_class,
            tenant_id=scope.tenant_id,
        )


class DefaultReflectionRetriever:
    """Delegates to :meth:`MemoryBus.recall(kinds=(REFLECTIVE,))` and
    rehydrates rows into :class:`ReflectionRow` shapes.

    Some Phase 6.5-era functionality (per-role policy filtering) is
    deferred: this retriever returns all reflection rows matching the
    coarse query; per-role surfacing is the policy's job.
    """

    async def get(
        self,
        query: ReflectionQuery,
        scope: TenantScope,
    ) -> ReflectionRetrievalResult:
        from app.memory.bus import get_memory_bus
        from app.memory.types import MemoryKind, MemoryScope, RecallQuery

        bus = get_memory_bus()
        bus_scope = MemoryScope(
            tenant_id=scope.tenant_id,
            # NOT ``or ""``. An empty string is a real user id to the
            # scoped query and matches neither this caller's rows nor the
            # unowned (``user_id IS NULL``) ones, so it would silently
            # return nothing. ``None`` is the explicit unowned scope.
            user_id=scope.user_id,
        )
        bus_query = RecallQuery(
            scope=bus_scope,
            query_text=query.text_match or " ",
            kinds=(MemoryKind.REFLECTIVE,),
            limit=query.limit,
        )
        try:
            bus_result = await bus.recall(bus_query)
        except Exception as exc:
            from app.cognitive.reflection.errors import ReflectionRetrievalFailed

            raise ReflectionRetrievalFailed(str(exc)) from exc

        rows: list[ReflectionRow] = []
        for hit in bus_result.hits:
            row = _rehydrate_row_from_hit(hit, scope)
            if row is None:
                continue
            if query.action_class and row.action_class != query.action_class:
                continue
            if query.outcomes and row.outcome not in query.outcomes:
                continue
            if query.user_id and row.user_id != query.user_id:
                continue
            rows.append(row)

        return ReflectionRetrievalResult(
            rows=rows,
            total_matched=len(rows),
            truncated=False,
        )

    def get_by_key(
        self,
        key: ReflectionRetrievalKey,
        scope: TenantScope,
    ) -> ReflectionRow | None:
        # The retrieval key is the bus-side memory_id; direct by-id
        # lookup is Phase 6.1 territory (MemoryReader.get_by_id).
        raise NotImplementedYet(
            "ReflectionRetriever.get_by_key requires MemoryReader.get_by_id (Phase 6.1)",
            phase="6.1",
        )


def _rehydrate_row_from_hit(hit: Any, scope: TenantScope) -> ReflectionRow | None:
    """Best-effort rebuild of a :class:`ReflectionRow` from a bus hit's
    metadata. Returns None if the hit is not actually a reflection row
    (e.g. an old free-text reflection from before the structured shape
    landed)."""
    from app.cognitive.reflection.models import ReflectionOutcome

    meta = getattr(hit, "metadata", None) or {}
    action_class = meta.get("action_class")
    outcome_value = meta.get("outcome")
    if not action_class or not outcome_value:
        return None
    try:
        outcome = ReflectionOutcome(outcome_value)
    except ValueError:
        return None
    return ReflectionRow(
        tenant_id=scope.tenant_id,
        user_id=scope.user_id,
        action_class=action_class,
        outcome=outcome,
        intended_outcome=meta.get("intended_outcome"),
        alternative_considered=meta.get("alternative_considered"),
        alternative_rejected_reason=meta.get("alternative_rejected_reason"),
        would_repeat=bool(meta.get("would_repeat", False)),
        lessons_pii_redacted=getattr(hit, "content", None),
        retrieval_key=str(getattr(hit, "memory_id", "")) or None,
        emitted_by_agent_id=meta.get("emitted_by_agent_id"),
        emitted_by_run_id=meta.get("emitted_by_run_id"),
    )


__all__ = [
    "DefaultReflectionRetriever",
    "DefaultReflectionWriter",
    "ReflectionPolicy",
    "ReflectionRetriever",
    "ReflectionWriter",
]
