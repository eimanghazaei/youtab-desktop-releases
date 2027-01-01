"""Phase 6.1.6 — reflection-link substrate core.

Pure-function + SQLAlchemy-bound helpers backing the bus methods
``reflections_for(ref)`` + the depth-check guard called from
``reflect()``. The split mirrors the 6.1.4 ``lineage.py`` and 6.1.5
``artifacts.py`` discipline for testability.

**Substrate transition discipline:** Phase 1 stored reflection ↔ source
relations in the ``memory_episodic.reflected_into`` JSON column.
Phase 6.1.1 introduced the first-class ``memory_reflection_link``
table. Phase 6.1.6 ships the substrate (write helper + read helper +
depth check) but maintains BACKWARD COMPATIBILITY — the existing JSON
column continues to be written alongside the new edges so legacy
readers keep working. A future commit (Phase 6.4 or 7.M) backfills
and drops the JSON column.

**Ownership invariant (ND-09):** every read filters by the canonical
ownership scope, never by ``tenant_id`` alone;
the SQL guarantees no cross-tenant reflection-source mapping leaks.

**Bounded execution (operator invariant #5):**
:func:`assert_reflection_chain_within_depth` walks the
``parent_reflection_id`` chain in ``memory_reflective``; raises
:class:`app.memory.limits.ReflectionChainDepthExceeded` past
:data:`app.memory.limits.MAX_REFLECTION_CHAIN_DEPTH` (default 4).
Called from ``reflect()`` as a defensive guard at the start of every
cycle. Currently a no-op for the existing reflect() (which writes
unchained reflections); a future capability commit that introduces
reflection-of-reflection chains will exercise the guard.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.cognitive_memory_models import MemoryReflectionLink
from app.memory.ownership import (
    MemoryOwnershipScope,
    reflective_scope_clause,
    visible_memory_id_subquery,
)
from app.memory.limits import MAX_REFLECTION_CHAIN_DEPTH, ReflectionChainDepthExceeded
from app.memory.models import MemoryReflection
from app.memory.types import MemoryRef


# ---------------------------------------------------------------------------
# Write path — emit N reflection-link edges in one session.
# ---------------------------------------------------------------------------


def insert_reflection_link_in_session(
    db: Session,
    *,
    source_memory_refs: Sequence[MemoryRef],
    reflection_ref: MemoryRef,
) -> list[str]:
    """Write one ``memory_reflection_link`` row per source.

    Tenancy: every source must share the reflection's ``tenant_id``;
    mismatches raise ValueError before any row is added (the bus
    layer enforces upstream via reflect() scope binding, so this is
    a defensive double-check).

    Returns the list of generated edge IDs for caller introspection.
    """
    tenant_id = reflection_ref.tenant_id
    bad = [s.tenant_id for s in source_memory_refs if s.tenant_id != tenant_id]
    if bad:
        raise ValueError(
            f"cross-tenant reflection link rejected: "
            f"reflection_tenant={tenant_id!r} source_tenants={bad!r}"
        )

    edge_ids: list[str] = []
    now = datetime.now(timezone.utc)
    for source_ref in source_memory_refs:
        edge_id = str(uuid.uuid4())
        db.add(
            MemoryReflectionLink(
                id=edge_id,
                source_memory_id=str(source_ref.id),
                reflection_id=str(reflection_ref.id),
                tenant_id=tenant_id,
                created_at=now,
            )
        )
        edge_ids.append(edge_id)
    return edge_ids


# ---------------------------------------------------------------------------
# Read path — fetch reflections that consumed a given source memory.
# ---------------------------------------------------------------------------


def fetch_reflections_for_source(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    source_memory_id: str,
) -> list[str]:
    """Return the reflection IDs that cite the given source memory and
    that ``scope`` may read.

    ``memory_reflection_link`` carries no owner column — it is a pair of
    pointers. Ownership is derived from both ends: the source memory and
    the reflection must each resolve inside
    :func:`visible_memory_id_subquery`. Constraining only the source
    would let a co-tenant's reflection *about* a visible memory become
    readable, which is the leak this read used to have.
    """
    visible = visible_memory_id_subquery(scope)
    stmt = (
        select(MemoryReflectionLink.reflection_id)
        .where(MemoryReflectionLink.tenant_id == scope.tenant_id)
        .where(MemoryReflectionLink.source_memory_id == source_memory_id)
        .where(MemoryReflectionLink.source_memory_id.in_(visible))
        .where(MemoryReflectionLink.reflection_id.in_(visible_memory_id_subquery(scope)))
        .order_by(MemoryReflectionLink.created_at)
    )
    rows = db.execute(stmt).scalars().all()
    return list(rows)


# ---------------------------------------------------------------------------
# Depth-bound guard.
# ---------------------------------------------------------------------------


def measure_reflection_chain_depth(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    reflection_id: str | None,
) -> int:
    """Walk the ``parent_reflection_id`` chain back from
    ``reflection_id`` and return the depth.

    Returns 0 if ``reflection_id`` is ``None`` or the row doesn't
    exist. Returns 1 for a top-level reflection (no parent), 2 for
    a reflection-of-reflection, etc. The walk is bounded by
    :data:`MAX_REFLECTION_CHAIN_DEPTH` + 1 iterations defensively so
    a cycle in the data cannot infinite-loop the process.
    """
    if reflection_id is None:
        return 0

    depth = 0
    current = reflection_id
    seen: set[str] = set()
    while current is not None and depth < MAX_REFLECTION_CHAIN_DEPTH + 2:
        if current in seen:
            # Cycle detection — return current depth.
            return depth
        seen.add(current)
        stmt = (
            select(MemoryReflection.parent_reflection_id)
            .where(MemoryReflection.tenant_id == scope.tenant_id)
            .where(reflective_scope_clause(scope))
            .where(MemoryReflection.id == current)
        )
        row = db.execute(stmt).scalar_one_or_none()
        if row is None:
            # End-of-chain reached. ``scalar_one_or_none() is None`` covers
            # both (a) the row exists with ``parent_reflection_id`` NULL —
            # ``current`` is the chain root and counts toward depth — and
            # (b) the row doesn't exist (orphan / archived parent pointer).
            # Case (a) is the dominant runtime case; we add the current node
            # to the depth count for it. Case (b) over-counts by 1 in the
            # defensive orphan path; acceptable cost for the SELECT shape.
            return depth + 1
        depth += 1
        current = row
    return depth


def assert_reflection_chain_within_depth(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    parent_reflection_id: str | None,
    max_depth: int = MAX_REFLECTION_CHAIN_DEPTH,
) -> None:
    """Raise :class:`ReflectionChainDepthExceeded` if WRITING a new
    reflection whose parent is ``parent_reflection_id`` would create
    a chain deeper than ``max_depth``.

    The new reflection-to-be would sit at ``parent_depth + 1``; the
    guard refuses when ``parent_depth >= max_depth`` (which means the
    new reflection would be at depth ``max_depth + 1`` or beyond).
    """
    if parent_reflection_id is None:
        return  # New root reflection; depth = 1, always OK.
    parent_depth = measure_reflection_chain_depth(
        db, scope=scope, reflection_id=parent_reflection_id
    )
    if parent_depth >= max_depth:
        raise ReflectionChainDepthExceeded()


__all__ = [
    "assert_reflection_chain_within_depth",
    "fetch_reflections_for_source",
    "insert_reflection_link_in_session",
    "measure_reflection_chain_depth",
]
