"""Phase 6.1.8 — decay-log read helper.

Powers ``MemoryBus.decay_log(scope, since)`` (design doc §15). Reads
``memory_compaction_audit`` + ``MemoryAudit`` (filtered to
forget-class actions) and returns a unified timeline of
:class:`app.memory.types.DecayEvent` rows.

**Ownership invariant (ND-09):** the two tables here sit on opposite
sides of the ownership boundary, and the old tenant-only filter erased
the distinction.

``memory_audit`` has an owning principal — ``actor``, which
``MemoryStore`` populates from the writing scope — so its rows are
filtered by :func:`audit_actor_scope_clause`. A user's decay log now
shows the forgets *they* caused.

``memory_compaction_audit`` genuinely has no owning principal: a
compaction row describes a sweep over an entire tenant. It is an
organization-level record, so it requires organization or platform
authority via :func:`tenant_wide_record_clause` rather than being
handed to whichever principal happened to ask.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_MEMORY_COMPACTION_COMPLETED,
    COGNITIVE_MEMORY_COMPACTION_REJECTED,
)
from app.db.cognitive_memory_models import MemoryCompactionAudit
from app.memory.models import MemoryAudit
from app.memory.ownership import (
    MemoryOwnershipScope,
    audit_actor_scope_clause,
    tenant_wide_record_clause,
)
from app.memory.types import DecayEvent


DECAY_LOG_DEFAULT_WINDOW_DAYS: int = 7


def _default_since(now: datetime | None = None) -> datetime:
    base = now or datetime.now(timezone.utc)
    return base - timedelta(days=DECAY_LOG_DEFAULT_WINDOW_DAYS)


DECAY_LOG_READ_NAME: str = "memory.decay_log"


def fetch_decay_events_since(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    since: datetime | None,
) -> list[DecayEvent]:
    """Return the decay timeline ``scope`` may read since the given
    timestamp (default: last 7 days).

    Composes:
    * Compaction-audit rows — organization-level, requires organization
      or platform authority.
    * Manual-forget audit rows (action='forget') — owned by ``actor``.

    Result is sorted by ``occurred_at`` descending (newest first).
    """
    tenant_id = scope.tenant_id
    cutoff = since if since is not None else _default_since()
    events: list[DecayEvent] = []

    # 1. Compaction-job rows.
    stmt_compaction = (
        select(MemoryCompactionAudit)
        .where(MemoryCompactionAudit.tenant_id == tenant_id)
        .where(tenant_wide_record_clause(scope, read_name=DECAY_LOG_READ_NAME))
        .where(MemoryCompactionAudit.started_at >= cutoff)
        .order_by(MemoryCompactionAudit.started_at.desc())
    )
    for row in db.execute(stmt_compaction).scalars().all():
        events.append(
            DecayEvent(
                event_kind="compaction_completed",
                tenant_id=tenant_id,
                occurred_at=row.started_at,
                rows_examined=int(row.rows_examined or 0),
                rows_forgotten=int(row.rows_forgotten or 0),
                high_signal_preserved=int(row.high_signal_preserved or 0),
                details=dict(row.summary or {}),
            )
        )

    # 2. Manual-forget rows + compaction-rejected rows from the
    #    generic MemoryAudit table.
    forget_actions = {
        "forget",
        COGNITIVE_MEMORY_COMPACTION_REJECTED,
    }
    stmt_audit = (
        select(MemoryAudit)
        .where(MemoryAudit.tenant_id == tenant_id)
        .where(audit_actor_scope_clause(scope))
        .where(MemoryAudit.action.in_(list(forget_actions)))
        .where(MemoryAudit.occurred_at >= cutoff)
        .order_by(MemoryAudit.occurred_at.desc())
    )
    for row in db.execute(stmt_audit).scalars().all():
        if row.action == COGNITIVE_MEMORY_COMPACTION_REJECTED:
            kind = "compaction_rejected"
        else:
            kind = "manual_forget"
        events.append(
            DecayEvent(
                event_kind=kind,
                tenant_id=tenant_id,
                occurred_at=row.occurred_at,
                details=dict(row.details or {}),
            )
        )

    # Re-sort the unified timeline.
    events.sort(key=lambda e: e.occurred_at, reverse=True)
    return events


__all__ = [
    "DECAY_LOG_DEFAULT_WINDOW_DAYS",
    "DECAY_LOG_READ_NAME",
    "fetch_decay_events_since",
]
