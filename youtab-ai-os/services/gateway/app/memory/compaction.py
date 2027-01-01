"""Phase 6.1.8 — memory compaction job core.

Activates the operator-locked selective-memory discipline (design doc
§13) + the compaction substrate (§10). Pure-function helpers +
session-bound orchestrator that the MemoryBus method
``compact_memories`` delegates to.

**Operator caution 2026-05-16:** "The goal is high-signal memory, not
minimal memory." The current job is therefore a non-mutating candidate
analysis: importance and age may rank future consolidation work, but cannot
authorize making durable Memory unreachable.

* ``force_persist=True`` rows are NEVER swept.
* Cognitive categories ``preference`` and ``project`` are NEVER swept.
* The ``high_signal_preserved`` counter tracks how many rows would have
  matched the sweep criteria but were preserved — dashboards alert if
  this drops, signaling compaction is over-filtering continuity-critical
  signal.

**Selection criteria** (env-var-configurable, defaults from operator
caution 2026-05-16):

* Row age > 30 days (``MEMORY_COMPACTION_AGE_DAYS``)
* Last access > 14 days ago (``MEMORY_COMPACTION_STALE_DAYS``)
* Importance < 0.3 (``MEMORY_COMPACTION_LOW_IMPORTANCE_THRESHOLD``)
* AND NOT force_persist
* AND cognitive_category NOT IN {preference, project}

**Tenancy ironclad (OWASP A01):** every query filters by ``tenant_id``;
cross-tenant rows physically cannot enter the candidate set. Cross-
tenant compaction triggers
:class:`CrossTenantCompactionRejected` + audit emission.

**Concurrency guard:** the bus enforces a per-tenant in-memory mutex
so two compaction runs cannot interleave. Phase 8 hardening replaces
the in-memory mutex with a DB advisory lock (``pg_advisory_lock``).
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timezone
from typing import Protocol

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_MEMORY_COMPACTION_COMPLETED,
    COGNITIVE_MEMORY_COMPACTION_REJECTED,
)
from app.db.cognitive_memory_models import MemoryCompactionAudit
from app.memory.models import MemoryAudit, MemoryEpisodic
from app.memory.ownership import MemoryOwnershipScope, tenant_wide_record_clause
from app.memory.tombstone import recallable
from app.memory.types import CompactionResult, MemoryKind, MemoryRef
from sqlalchemy import select
from sqlalchemy.orm import Session

COMPACTION_READ_NAME: str = "memory.compact_memories"


# ---------------------------------------------------------------------------
# Configurable selection criteria.
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


COMPACTION_AGE_DAYS: int = _env_int("MEMORY_COMPACTION_AGE_DAYS", 30)
COMPACTION_STALE_DAYS: int = _env_int("MEMORY_COMPACTION_STALE_DAYS", 14)
COMPACTION_LOW_IMPORTANCE: float = _env_float("MEMORY_COMPACTION_LOW_IMPORTANCE_THRESHOLD", 0.3)

# Cognitive categories ALWAYS preserved through compaction (operator
# caution 2026-05-16 — continuity-critical).
_HIGH_SIGNAL_CATEGORIES: frozenset[str] = frozenset({"preference", "project"})


# ---------------------------------------------------------------------------
# Exceptions.
# ---------------------------------------------------------------------------


class CrossTenantCompactionRejected(Exception):
    """Cross-tenant compaction attempt — rejected before any row touched.

    OWASP A01 defence. Carries ``attempted_tenant`` for audit context.
    """

    def __init__(self, attempted_tenant: str, caller_tenant: str) -> None:
        super().__init__(
            f"cross-tenant compaction rejected: attempted={attempted_tenant!r} "
            f"caller={caller_tenant!r}"
        )
        self.attempted_tenant = attempted_tenant
        self.caller_tenant = caller_tenant


class CompactionInProgress(Exception):
    """A compaction run is already in flight for this tenant.

    The bus's in-memory mutex raises this defensively before
    delegating to the helper. Phase 8 replaces with DB advisory lock.
    """

    def __init__(self, tenant_id: str) -> None:
        super().__init__(f"compaction already in progress for tenant {tenant_id!r}")
        self.tenant_id = tenant_id


# ---------------------------------------------------------------------------
# Pure-function classifier — testable without DB.
# ---------------------------------------------------------------------------


class _RowLike(Protocol):
    """Duck-type for a memory_episodic row: importance + last_accessed_at +
    created_at + cognitive_category. Used by the pure-function
    classifier so tests can pass synthetic rows."""

    importance: float
    last_accessed_at: datetime | None
    created_at: datetime | None
    cognitive_category: str
    pinned: bool


def classify_high_signal(row: _RowLike) -> bool:
    """Return True if the row is continuity-critical and MUST be
    preserved through compaction.

    A row qualifies as high-signal if ANY of:
    * ``pinned=True`` (existing Phase 1 pin signal)
    * cognitive_category in {preference, project}

    Note: ``force_persist`` is an engineering-overlay column (lives on
    memory_engineering rows, not memory_episodic). For episodic rows,
    pin + category cover the discipline.
    """
    if getattr(row, "pinned", False):
        return True
    cat = getattr(row, "cognitive_category", None)
    if cat in _HIGH_SIGNAL_CATEGORIES:
        return True
    return False


def is_compaction_candidate(
    row: _RowLike,
    *,
    now: datetime,
    age_days: int = COMPACTION_AGE_DAYS,
    stale_days: int = COMPACTION_STALE_DAYS,
    low_importance: float = COMPACTION_LOW_IMPORTANCE,
) -> bool:
    """Pure-function check: does the row match the sweep criteria
    (age + staleness + low importance) — IGNORING high-signal preservation?

    Callers compose this with :func:`classify_high_signal`:
    candidate = is_compaction_candidate(row) AND NOT classify_high_signal(row).
    """
    if row.created_at is None:
        return False
    normalized_now = now if now.tzinfo is not None else now.replace(tzinfo=UTC)
    created_at = (
        row.created_at if row.created_at.tzinfo is not None else row.created_at.replace(tzinfo=UTC)
    )
    age = (normalized_now - created_at).total_seconds() / 86400
    if age < age_days:
        return False
    last_accessed = row.last_accessed_at or row.created_at
    if last_accessed.tzinfo is None:
        last_accessed = last_accessed.replace(tzinfo=UTC)
    staleness = (normalized_now - last_accessed).total_seconds() / 86400
    if staleness < stale_days:
        return False
    if (row.importance or 0.0) >= low_importance:
        return False
    return True


# ---------------------------------------------------------------------------
# Session-bound orchestrator.
# ---------------------------------------------------------------------------


class _StoreLike(Protocol):
    """Marker protocol for the store paired with this read-only scan."""


def run_compaction_in_session(
    db: Session,
    store: _StoreLike,
    *,
    scope: MemoryOwnershipScope,
    actor: str = "system",
    dry_run: bool = False,
    age_days: int = COMPACTION_AGE_DAYS,
    stale_days: int = COMPACTION_STALE_DAYS,
    low_importance: float = COMPACTION_LOW_IMPORTANCE,
    now: datetime | None = None,
) -> CompactionResult:
    """Run one compaction pass over the organization ``scope`` names.

    Compaction is an organization-level sweep by nature — it examines
    every principal's rows — so it requires the scope to hold
    organization or platform authority explicitly
    (:func:`tenant_wide_record_clause`). A plain principal scope selects
    nothing rather than silently sweeping its co-tenants' memory.

    1. Fetch the memory_episodic rows the authority covers (bounded by
       MAX_ACTIVE_MEMORIES_PER_TENANT=10M from limits.py).
    2. Partition into (preserved | candidates):
       - Preserved: high-signal (pin or preference/project category)
         that ALSO matches sweep criteria → counted as
         high_signal_preserved.
       - Candidates: matches sweep criteria + NOT high-signal.
    3. Preserve every candidate as reachable authoritative Memory. The scan is
       evidence for a future provenance-preserving consolidation operation; it
       is not lifecycle authority and therefore cannot archive or erase.
    4. Write memory_compaction_audit row + emit
       COGNITIVE_MEMORY_COMPACTION_COMPLETED audit. (Both in same session.)

    Returns :class:`CompactionResult`. Does NOT raise on normal flow —
    cross-tenant attempts raise upstream in the bus layer.
    """
    tenant_id = scope.tenant_id
    started_at = now or datetime.now(timezone.utc)
    job_run_id = str(uuid.uuid4())

    # ``recallable`` keeps analysis off explicitly archived or erased rows. It
    # composes with the ND-09 ownership predicate: the sweep reads only rows
    # the authority covers, and never changes their lifecycle state.
    stmt = (
        select(MemoryEpisodic)
        .where(MemoryEpisodic.tenant_id == tenant_id)
        .where(tenant_wide_record_clause(scope, read_name=COMPACTION_READ_NAME))
        .where(recallable(MemoryEpisodic))
    )
    rows = db.execute(stmt).scalars().all()

    rows_examined = len(rows)
    rows_forgotten = 0
    high_signal_preserved = 0
    candidates_for_forget: list[MemoryRef] = []

    for row in rows:
        if not is_compaction_candidate(
            row,
            now=started_at,
            age_days=age_days,
            stale_days=stale_days,
            low_importance=low_importance,
        ):
            continue
        if classify_high_signal(row):
            high_signal_preserved += 1
            continue
        candidates_for_forget.append(
            MemoryRef(
                id=uuid.UUID(row.id),
                kind=MemoryKind.EPISODIC,
                tenant_id=tenant_id,
            )
        )

    # Low importance is a ranking signal, not consent to make durable Memory
    # unreachable. A later consolidation implementation may add a derived
    # summary and provenance, but source rows stay active unless the explicit
    # lifecycle/forget contract authorizes otherwise.
    completed_at = datetime.now(timezone.utc)

    db.add(
        MemoryCompactionAudit(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            job_run_id=job_run_id,
            started_at=started_at,
            completed_at=completed_at,
            rows_examined=rows_examined,
            rows_compacted=0,
            rows_forgotten=rows_forgotten,
            high_signal_preserved=high_signal_preserved,
            summary={
                "dry_run": dry_run,
                "age_days": age_days,
                "stale_days": stale_days,
                "low_importance": low_importance,
                "candidates_preserved_count": len(candidates_for_forget),
                "mutation_authorized": False,
            },
        )
    )
    db.add(
        MemoryAudit(
            tenant_id=tenant_id,
            actor=actor,
            action=COGNITIVE_MEMORY_COMPACTION_COMPLETED,
            target_kind="memory_compaction_audit",
            target_id=job_run_id,
            details={
                "job_run_id": job_run_id,
                "rows_examined": rows_examined,
                "rows_forgotten": rows_forgotten,
                "high_signal_preserved": high_signal_preserved,
                "dry_run": dry_run,
                "candidates_preserved": len(candidates_for_forget),
                "mutation_authorized": False,
            },
        )
    )

    return CompactionResult(
        job_run_id=job_run_id,
        tenant_id=tenant_id,
        started_at=started_at,
        completed_at=completed_at,
        rows_examined=rows_examined,
        rows_compacted=0,
        rows_forgotten=rows_forgotten,
        high_signal_preserved=high_signal_preserved,
        dry_run=dry_run,
    )


def emit_compaction_rejected_audit(
    db: Session,
    *,
    tenant_id: str,
    actor: str,
    failure_class: str,
    failure_message: str,
) -> None:
    """Emit a COGNITIVE_MEMORY_COMPACTION_REJECTED audit row.

    Called when the bus refuses a compaction run (cross-tenant attempt,
    concurrent-run conflict, tenant under freeze, etc.).
    """
    db.add(
        MemoryAudit(
            tenant_id=tenant_id,
            actor=actor,
            action=COGNITIVE_MEMORY_COMPACTION_REJECTED,
            target_kind="memory_compaction_audit",
            target_id=None,
            details={
                "failure_class": failure_class,
                "failure_message": failure_message,
            },
        )
    )


__all__ = [
    "COMPACTION_AGE_DAYS",
    "COMPACTION_LOW_IMPORTANCE",
    "COMPACTION_STALE_DAYS",
    "CompactionInProgress",
    "CrossTenantCompactionRejected",
    "classify_high_signal",
    "emit_compaction_rejected_audit",
    "is_compaction_candidate",
    "run_compaction_in_session",
]
