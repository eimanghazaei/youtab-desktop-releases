"""Consolidation jobs.

These are *skeletons* in Phase 1 — they expose the contract and a working
single-instance implementation, but the durable workflow scheduling lives
in Phase 6 (workflow engine).

Jobs
----
- ``consolidate_run``  — promote short-term memory into episodic + write a
  run-summary reflection.
- ``consolidate_episodic`` — cluster near-duplicate episodic memories.
- ``consolidate_semantic`` — detect contradictions in the entity graph.
- ``reflection_cycle`` — Generative-Agents-style reflection trigger.
- ``forgetting_sweep`` — archive cold memories (importance × recency below floor).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import UTC, datetime

from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import get_memory_bus
from app.memory.ownership import MemoryOwnershipScope
from app.memory.store import get_memory_store
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryScope,
    ReflectionScope,
)

log = logging.getLogger(__name__)


def _write_persisted(receipt: object) -> bool:
    """Return true only when the Memory Bus positively confirms persistence.

    Consolidation must not infer promotion from a coroutine returning normally:
    selective-memory policy can return a dropped receipt without creating a
    durable row.  A missing or malformed receipt is likewise not proof that a
    promotion happened.
    """

    return getattr(receipt, "dropped", None) is False


async def consolidate_run(scope: MemoryScope) -> dict[str, int]:
    """Promote short-term entries for the run into episodic + write a summary reflection."""
    if not scope.run_id:
        return {"promoted": 0, "reflections": 0}

    store = get_memory_store()
    bus = get_memory_bus()

    # ND-09: memory_short_term has no owner column, so the run the caller
    # is consolidating must be declared as one of its own.
    ownership = MemoryOwnershipScope.for_principal(
        tenant_id=scope.tenant_id, user_id=scope.user_id, agent_id=scope.agent_id
    )
    ownership = replace(ownership, authorized_run_ids=frozenset({scope.run_id}))
    short = store.fetch_short_term(scope=ownership, run_id=scope.run_id)
    promoted = 0
    for row in short:
        receipt = await bus.remember(
            MemoryEvent(
                scope=scope,
                authority=personal_write_authority(
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    agent_id=scope.agent_id,
                    operation=MemoryOperation.WRITE,
                    purpose=MemoryPurpose.CONSOLIDATION,
                    consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
                    retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                    source_surface="memory_consolidation",
                    correlation_id=scope.run_id,
                ),
                kind=MemoryKind.EPISODIC,
                source=EventSource.OBSERVATION,
                content=row.content,
                occurred_at=row.occurred_at or datetime.now(UTC),
                tags=["promoted_from_short_term"],
                provenance={"short_term_id": row.id, "role": row.role, "seq": row.seq},
            )
        )
        if _write_persisted(receipt):
            promoted += 1

    reflection = await bus.reflect(
        ReflectionScope(
            scope=scope,
            authority=personal_write_authority(
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                agent_id=scope.agent_id,
                operation=MemoryOperation.REFLECT,
                purpose=MemoryPurpose.REFLECTION,
                consent_basis=MemoryConsentBasis.INHERITED_SOURCE_GRANT,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="memory_consolidation",
                correlation_id=scope.run_id,
            ),
            horizon_hours=24,
            max_questions=3,
        )
    )
    return {"promoted": promoted, "reflections": len(reflection.insights)}


async def reflection_cycle(scope: MemoryScope, horizon_hours: int = 168) -> dict[str, int]:
    bus = get_memory_bus()
    reflection = await bus.reflect(
        ReflectionScope(
            scope=scope,
            authority=personal_write_authority(
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                agent_id=scope.agent_id,
                operation=MemoryOperation.REFLECT,
                purpose=MemoryPurpose.REFLECTION,
                consent_basis=MemoryConsentBasis.INHERITED_SOURCE_GRANT,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="memory_consolidation",
                correlation_id=scope.run_id or "scheduled-reflection",
            ),
            horizon_hours=horizon_hours,
            max_questions=5,
        )
    )
    return {"insights": len(reflection.insights)}


class ForgettingSweepNotImplemented(NotImplementedError):
    """The weekly sweep does not exist, and will not pretend otherwise.

    Raised instead of returning a zero count. ``{"archived": 0}`` is a valid
    result shape — it reads as "the sweep ran and found nothing to archive" —
    so returning it from a function with no implementation reports a completed
    sweep that never happened. That is the same class of defect as the audit
    row ``soft_forget`` used to write: a truthful-looking success over work
    that was not done.
    """


async def forgetting_sweep(scope: MemoryScope) -> dict[str, int]:
    """Refuse: the weekly archival sweep is not implemented.

    What this was supposed to do: walk every durable memory whose composite
    score has stayed below ``forgetting_score_floor`` for
    ``forgetting_check_misses_to_archive`` checks and move it to the archive
    table, weekly, under the workflow engine (docs/architecture/memory.md
    §6.2).

    Why it raises instead of returning ``{"archived": 0}``:

    * The scheduler it was deferred to does not exist. ADR-0023's orchestrator
      has no workflow runtime, no table, and no worker pool, so there is
      nothing that could invoke this on a weekly cadence.
    * It has no caller anywhere in the repository, so raising cannot break a
      live path. ``grep -rn 'forgetting_sweep'`` finds this definition, this
      module's docstring, the ``ConsolidationKind`` literal, and documentation.
    * ``MemoryStore.soft_forget`` used to cite this sweep as the thing that
      would eventually make forgetting real. That deferral is now removed:
      ``soft_forget`` archives the row itself, synchronously, and
      ``MemoryStore.erase`` performs erasure. Nothing depends on this sweep to
      make a memory unrecallable any more.

    A caller that genuinely wants the periodic behaviour should drive
    :meth:`app.memory.compaction.run_compaction_in_session`, which is
    implemented, audited, and has a dry-run mode.
    """
    log.warning(
        "forgetting_sweep is not implemented and refused for tenant=%s; "
        "use run_compaction_in_session instead",
        scope.tenant_id,
    )
    raise ForgettingSweepNotImplemented(
        "forgetting_sweep has no implementation and no scheduler; "
        "use app.memory.compaction.run_compaction_in_session"
    )
