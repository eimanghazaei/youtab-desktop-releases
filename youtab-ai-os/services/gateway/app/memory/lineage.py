"""Phase 6.1.4 — lineage edges core.

Pure-function + SQLAlchemy-bound helpers that the MemoryBus methods
(``record_consumption`` / ``lineage_walk`` / ``explain_action``)
delegate to. The module is split into two layers for testability:

1. **Pure-function layer.** ``walk_edges`` performs iterative BFS over
   a list of :class:`LineageEdgeRef` rows, bounded by
   :data:`app.memory.limits.MAX_LINEAGE_DEPTH`. No DB dependency — the
   property tests in ``tests/cognitive/test_memory_lineage.py``
   exercise this layer exhaustively without spinning up postgres.

2. **SQLAlchemy-bound layer.** ``insert_edges_in_session`` /
   ``fetch_edges_for_scope`` / ``fetch_episodic_for_score_breakdown``
   take a ``Session`` and execute against the production schema.

**Tenancy invariant (OWASP A01 defence):**
:func:`assert_same_tenant` rejects any ``record_consumption`` call
whose ``consumer_ref.tenant_id`` does not match every ``source_ref``.
The walk + explain paths filter every query by the canonical ownership
scope (ND-09), not by ``tenant_id`` alone. Property
tests assert both rejection paths.

**Audit emission discipline (operator invariant #4 observability):**
Every ``record_consumption`` call writes ONE
``COGNITIVE_MEMORY_LINEAGE_RECORDED`` audit row in the same session
as the edge inserts. Dashboards aggregate over this kind to surface
lineage-graph density per tenant.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import cast

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_MEMORY_LINEAGE_RECORDED,
)
from app.db.cognitive_memory_models import MemoryLineageEdge
from app.memory.limits import MAX_LINEAGE_DEPTH, LineageDepthExceeded
from app.memory.models import MemoryAudit, MemoryEpisodic
from app.memory.ownership import (
    MemoryOwnershipScope,
    episodic_scope_clause,
    visible_memory_id_subquery,
)
from app.memory.tombstone import not_forgotten
from app.memory.types import (
    ActionExplanation,
    ConsumptionKind,
    LineageContinuation,
    LineageDirection,
    LineageEdgeRef,
    MemoryKind,
    MemoryRef,
    ScoreContribution,
)
from sqlalchemy import select
from sqlalchemy.orm import Session


def _lineage_query_fingerprint(
    *,
    seed_id: str,
    direction: LineageDirection,
    authority_scope_token: str,
) -> str:
    payload = {
        "seed_id": seed_id,
        "direction": direction,
        "authority_scope_token": authority_scope_token,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class CrossTenantLineageRejected(Exception):
    """Raised when a ``record_consumption`` call would create an edge
    that crosses tenant boundaries.

    OWASP A01 defence — the bus refuses to write the edge AND refuses
    to walk through it. Carries ``consumer_tenant`` + ``source_tenants``
    so dashboards can attribute the rejection.
    """

    def __init__(
        self,
        *,
        consumer_tenant: str,
        source_tenants: tuple[str, ...],
    ) -> None:
        super().__init__(
            f"cross-tenant lineage rejected: consumer={consumer_tenant!r} "
            f"sources={source_tenants!r}"
        )
        self.consumer_tenant = consumer_tenant
        self.source_tenants = source_tenants


# ---------------------------------------------------------------------------
# Tenancy guard.
# ---------------------------------------------------------------------------


def assert_same_tenant(
    consumer_ref: MemoryRef,
    source_refs: Sequence[MemoryRef],
) -> None:
    """Raise :class:`CrossTenantLineageRejected` if any source ref
    has a different ``tenant_id`` from the consumer."""
    bad = tuple(s.tenant_id for s in source_refs if s.tenant_id != consumer_ref.tenant_id)
    if bad:
        raise CrossTenantLineageRejected(
            consumer_tenant=consumer_ref.tenant_id,
            source_tenants=bad,
        )


# ---------------------------------------------------------------------------
# Pure-function layer — testable without a DB.
# ---------------------------------------------------------------------------


def walk_edges(
    edges: Sequence[LineageEdgeRef],
    *,
    seed_id: str,
    direction: LineageDirection,
    max_depth: int = MAX_LINEAGE_DEPTH,
    continuation: LineageContinuation | None = None,
    authority_scope_token: str = "",
) -> list[LineageEdgeRef]:
    """Iterative BFS over ``edges`` starting from ``seed_id``.

    Returns the edges traversed in BFS order. Each edge appears AT
    MOST ONCE in the result. The walk halts when the queue empties or
    when depth ``max_depth`` is reached.

    Raises :class:`LineageDepthExceeded` (carrying the partial trail
    in ``.partial``) if the queue still has unexplored nodes at the
    depth boundary — i.e. the graph extends beyond ``max_depth``.
    """
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")

    # A continuation is traversal state, never read authority. Production
    # callers bind it to the exact server-resolved ownership envelope; the
    # empty default exists only for the pure graph helper/tests.
    fingerprint = _lineage_query_fingerprint(
        seed_id=seed_id,
        direction=direction,
        authority_scope_token=authority_scope_token,
    )
    if continuation is not None and continuation.query_fingerprint != fingerprint:
        raise ValueError("lineage continuation does not match the seed and direction")

    if direction == "forward":
        # Forward: given source S, follow edges where source_id == S
        # to discover consumers.
        next_id_attr = "consumer_id"
        match_attr = "source_id"
    else:
        # Backward: given consumer C, follow edges where consumer_id == C
        # to discover sources.
        next_id_attr = "source_id"
        match_attr = "consumer_id"

    by_match: dict[str, list[LineageEdgeRef]] = {}
    for edge in edges:
        by_match.setdefault(getattr(edge, match_attr), []).append(edge)

    visited_edges: set[str] = set(continuation.visited_edge_ids if continuation else ())
    result: list[LineageEdgeRef] = []
    frontier = list(continuation.frontier_ids if continuation else (seed_id,))
    visited_nodes: set[str] = set(continuation.visited_node_ids if continuation else (seed_id,))

    for _depth in range(max_depth):
        next_frontier: list[str] = []
        for node in frontier:
            for edge in by_match.get(node, ()):
                if edge.id in visited_edges:
                    continue
                visited_edges.add(edge.id)
                result.append(edge)
                next_node = getattr(edge, next_id_attr)
                if next_node not in visited_nodes:
                    visited_nodes.add(next_node)
                    next_frontier.append(next_node)
        frontier = next_frontier
        if not frontier:
            return result

    resumable_frontier = [
        node
        for node in frontier
        if any(edge.id not in visited_edges for edge in by_match.get(node, ()))
    ]
    if resumable_frontier:
        raise LineageDepthExceeded(
            max_depth=max_depth,
            partial=tuple(result),
            continuation=LineageContinuation(
                query_fingerprint=fingerprint,
                frontier_ids=resumable_frontier,
                visited_edge_ids=sorted(visited_edges),
                visited_node_ids=sorted(visited_nodes),
            ),
        )

    return result


# ---------------------------------------------------------------------------
# SQLAlchemy-bound layer.
# ---------------------------------------------------------------------------


def _row_to_edge_ref(row: MemoryLineageEdge) -> LineageEdgeRef:
    return LineageEdgeRef(
        id=row.id,
        consumer_id=row.consumer_id,
        source_id=row.source_id,
        tenant_id=row.tenant_id,
        consumption_kind=row.consumption_kind,
        agent_id=row.agent_id,
        run_id=row.run_id,
        recorded_at=row.recorded_at or datetime.now(timezone.utc),
    )


def insert_edges_in_session(
    db: Session,
    *,
    consumer_ref: MemoryRef,
    source_refs: Sequence[MemoryRef],
    consumption_kind: ConsumptionKind,
    agent_id: str | None,
    run_id: str | None,
) -> list[LineageEdgeRef]:
    """Insert N lineage-edge rows + ONE audit row in the same session.

    Tenancy is enforced by ``assert_same_tenant`` before any row is
    added. Audit row carries the full source_id list in ``details``.
    """
    assert_same_tenant(consumer_ref, source_refs)
    now = datetime.now(timezone.utc)

    created: list[LineageEdgeRef] = []
    for source_ref in source_refs:
        row = MemoryLineageEdge(
            id=str(uuid.uuid4()),
            consumer_id=str(consumer_ref.id),
            source_id=str(source_ref.id),
            tenant_id=consumer_ref.tenant_id,
            consumption_kind=consumption_kind,
            agent_id=agent_id,
            run_id=run_id,
            recorded_at=now,
        )
        db.add(row)
        created.append(
            LineageEdgeRef(
                id=row.id,
                consumer_id=row.consumer_id,
                source_id=row.source_id,
                tenant_id=row.tenant_id,
                consumption_kind=consumption_kind,
                agent_id=agent_id,
                run_id=run_id,
                recorded_at=now,
            )
        )

    db.add(
        MemoryAudit(
            tenant_id=consumer_ref.tenant_id,
            actor=agent_id or "system",
            action=COGNITIVE_MEMORY_LINEAGE_RECORDED,
            target_kind="memory_lineage_edge",
            target_id=str(consumer_ref.id),
            details={
                "consumer_id": str(consumer_ref.id),
                "source_ids": [str(s.id) for s in source_refs],
                "consumption_kind": consumption_kind,
                "agent_id": agent_id,
                "run_id": run_id,
                "edge_count": len(created),
            },
        )
    )

    return created


def fetch_edges_for_scope(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
) -> list[LineageEdgeRef]:
    """Read the lineage edges whose BOTH endpoints ``scope`` may read.

    Renamed from ``fetch_edges_for_tenant``, because the old name
    described the old defect accurately: it returned every edge in the
    tenant. A lineage graph is a reasoning trace — an edge names which
    memories fed which action — so a tenant-wide read handed user A the
    shape of user B's reasoning even when the memory contents stayed
    behind the primary filter.

    A ``memory_lineage_edge`` row carries no owner column, only
    ``consumer_id`` and ``source_id``. Ownership is therefore derived:
    **both** endpoints must resolve inside
    :func:`visible_memory_id_subquery`. Requiring both rather than
    either is what stops one visible endpoint from dragging an invisible
    one into the walk.
    """
    visible = visible_memory_id_subquery(scope)
    stmt = (
        select(MemoryLineageEdge)
        .where(MemoryLineageEdge.tenant_id == scope.tenant_id)
        .where(MemoryLineageEdge.consumer_id.in_(visible))
        .where(MemoryLineageEdge.source_id.in_(visible_memory_id_subquery(scope)))
    )
    rows = db.execute(stmt).scalars().all()
    return [_row_to_edge_ref(r) for r in rows]


def fetch_episodic_for_score_breakdown(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    memory_id: str,
) -> tuple[float, float, int] | None:
    """Return ``(importance, recency_factor, access_count)`` for an
    episodic row ``scope`` may read.

    Returns ``None`` if the row doesn't exist, belongs to another
    tenant, or is outside the scope's ownership — the three are
    deliberately indistinguishable to the caller, so a score breakdown
    cannot be used to probe for another principal's rows.
    ``recency_factor`` is a [0,1] decay over the row's ``created_at``
    relative to ``now()``.
    """
    stmt = select(MemoryEpisodic).where(
        MemoryEpisodic.id == memory_id,
        MemoryEpisodic.tenant_id == scope.tenant_id,
        episodic_scope_clause(scope),
        not_forgotten(MemoryEpisodic),
    )
    row = db.execute(stmt).scalar_one_or_none()
    if row is None:
        return None
    importance = float(row.importance or 0.0)
    access_count = int(row.access_count or 0)
    # Simple half-life style recency factor; 7-day half-life.
    created_at = row.created_at or datetime.now(timezone.utc)
    age_seconds = max(0.0, (datetime.now(timezone.utc) - created_at).total_seconds())
    half_life = 7 * 24 * 3600
    recency = 0.5 ** (age_seconds / half_life)
    recency = max(0.0, min(1.0, recency))
    return importance, recency, access_count


def explain_action_in_session(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    action_ref: MemoryRef,
    max_depth: int = MAX_LINEAGE_DEPTH,
) -> ActionExplanation:
    """Backward walk from ``action_ref`` + per-source composite score
    breakdown.

    The walk is bounded by ``max_depth``; if the graph extends
    further, the returned :class:`ActionExplanation` carries
    ``bounded_by_max_depth=True`` and a truncated contributions list
    (rather than raising — callers want the partial story).
    """
    edges = fetch_edges_for_scope(db, scope=scope)

    try:
        walked = walk_edges(
            edges,
            seed_id=str(action_ref.id),
            direction="backward",
            max_depth=max_depth,
            authority_scope_token=repr(scope),
        )
        bounded = False
    except LineageDepthExceeded as exc:
        walked = list(cast("Sequence[LineageEdgeRef]", exc.partial or ()))
        bounded = True
        continuation = exc.continuation
    else:
        continuation = None

    contributions: list[ScoreContribution] = []
    for edge in walked:
        breakdown = fetch_episodic_for_score_breakdown(
            db,
            scope=scope,
            memory_id=edge.source_id,
        )
        if breakdown is None:
            # Source row missing (forgotten / archived) — keep the
            # edge in the trail with zeroed scores so the caller sees
            # the lineage but can detect the missing row.
            importance, recency, access_count = 0.0, 0.0, 0
        else:
            importance, recency, access_count = breakdown
        composite = importance * 0.5 + recency * 0.3 + min(access_count, 10) / 10.0 * 0.2
        contributions.append(
            ScoreContribution(
                source_ref=MemoryRef(
                    id=uuid.UUID(edge.source_id),
                    kind=MemoryKind.EPISODIC,
                    tenant_id=edge.tenant_id,
                ),
                consumption_kind=edge.consumption_kind,
                importance=importance,
                recency_factor=recency,
                access_count=access_count,
                composite=composite,
                recorded_at=edge.recorded_at,
            )
        )

    return ActionExplanation(
        action_ref=action_ref,
        contributions=contributions,
        walked_at=datetime.now(timezone.utc),
        bounded_by_max_depth=bounded,
        continuation=continuation,
    )


__all__ = [
    "ActionExplanation",
    "CrossTenantLineageRejected",
    "LineageEdgeRef",
    "ScoreContribution",
    "assert_same_tenant",
    "explain_action_in_session",
    "fetch_edges_for_scope",
    "fetch_episodic_for_score_breakdown",
    "insert_edges_in_session",
    "walk_edges",
]
