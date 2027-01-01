"""Read routing: compare only vectors that share the active space (ADR-0052).

This is the invariant the whole ADR exists for: *a query embedded in space B
must never score against a space-A vector as if the two were commensurable.*

``route_similarity`` enforces it structurally. The space-equality predicate and
the tenant/user scope predicates are applied in the **SQL WHERE clause**, so
foreign-space rows are removed by the database before any ordering, similarity
computation, pagination or ``LIMIT``. A foreign-space row therefore can never
occupy a top-k slot and evict a comparable same-space row (ND-09, ND-11), no
matter how many of them exist or how recent they are.

Failure semantics follow the ADR exactly:

* every in-scope candidate is foreign-space → :class:`RouteStatus.DEGRADED`
  with reason :data:`MEMORY_SPACE_MISMATCH` (never a silent empty success, which
  is indistinguishable from a user who has no memories);
* a same-space row whose stored vector length disagrees with its declared ``dim``
  → :class:`RouteStatus.FAILED` with reason :data:`MEMORY_SPACE_DIM_INCONSISTENT`
  (the row's own metadata is inconsistent);
* otherwise :class:`RouteStatus.COMPLETED` with same-space hits only.

Similarity is computed in Python because vectors are stored as JSON (pgvector is
optional in this deployment). The *filtering* that the invariant depends on is
still done in SQL; only the ranking of already-filtered, already-same-space rows
happens in the process.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from app.memory.embedding.models import MemoryEmbeddingIdentity
from sqlalchemy import select
from sqlalchemy.orm import Session

#: Every in-scope candidate belonged to a different space than the query.
MEMORY_SPACE_MISMATCH = "MEMORY_SPACE_MISMATCH"
#: A stored row's vector length disagreed with its own declared dimension.
MEMORY_SPACE_DIM_INCONSISTENT = "MEMORY_SPACE_DIM_INCONSISTENT"


class RouteStatus(str, Enum):
    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class RoutedHit:
    object_kind: str
    object_id: str
    space_id: str
    score: float


@dataclass(frozen=True, slots=True)
class RouteResult:
    """The outcome of a space-scoped similarity read.

    ``excluded_foreign`` and ``active_space_id`` are the trace fields the ADR
    requires: how many foreign-space candidates were excluded and under which
    space the comparison ran.
    """

    status: RouteStatus
    active_space_id: str
    hits: list[RoutedHit] = field(default_factory=list)
    reason: str | None = None
    considered_same_space: int = 0
    excluded_foreign: int = 0


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("cosine_similarity requires equal-length vectors")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def route_similarity(
    db: Session,
    *,
    active_space_id: str,
    query_vector: Sequence[float],
    tenant_id: str,
    user_id: str | None = None,
    object_kind: str | None = None,
    limit: int = 8,
) -> RouteResult:
    """Rank same-space candidates only; degrade rather than cross spaces.

    The space and scope predicates run in SQL before any ``LIMIT``; ranking is
    applied only to the already-same-space, already-in-scope rows.
    """

    # --- foreign-space accounting, in SQL, scope-first ---------------------
    # Count in-scope rows that carry a vector but do NOT match the active space.
    # This is what tells a genuine "no memories" apart from "memories exist, but
    # only in another space" (the DEGRADED case).
    scope = [
        MemoryEmbeddingIdentity.tenant_id == tenant_id,
        MemoryEmbeddingIdentity.vector.isnot(None),
    ]
    if user_id is not None:
        scope.append(MemoryEmbeddingIdentity.user_id == user_id)
    if object_kind is not None:
        scope.append(MemoryEmbeddingIdentity.object_kind == object_kind)

    foreign_stmt = select(MemoryEmbeddingIdentity).where(
        *scope,
        MemoryEmbeddingIdentity.embedding_space_id != active_space_id,
    )
    excluded_foreign = len(list(db.execute(foreign_stmt).scalars().all()))

    # --- same-space candidates, filtered in SQL BEFORE limit ---------------
    same_stmt = select(MemoryEmbeddingIdentity).where(
        *scope,
        MemoryEmbeddingIdentity.embedding_space_id == active_space_id,
    )
    same_rows = list(db.execute(same_stmt).scalars().all())

    if not same_rows:
        # No comparable rows. If foreign-space rows exist in scope the turn is
        # DEGRADED (memories exist but not here); otherwise it is an honest
        # empty COMPLETED (the user genuinely has nothing).
        if excluded_foreign:
            return RouteResult(
                status=RouteStatus.DEGRADED,
                active_space_id=active_space_id,
                reason=MEMORY_SPACE_MISMATCH,
                considered_same_space=0,
                excluded_foreign=excluded_foreign,
            )
        return RouteResult(
            status=RouteStatus.COMPLETED,
            active_space_id=active_space_id,
            considered_same_space=0,
            excluded_foreign=0,
        )

    # --- dimension self-consistency (FAILED) -------------------------------
    for row in same_rows:
        vec = row.vector or []
        if len(vec) != row.dim:
            return RouteResult(
                status=RouteStatus.FAILED,
                active_space_id=active_space_id,
                reason=MEMORY_SPACE_DIM_INCONSISTENT,
                considered_same_space=len(same_rows),
                excluded_foreign=excluded_foreign,
            )

    # --- rank the same-space rows only, then LIMIT -------------------------
    scored = [
        RoutedHit(
            object_kind=row.object_kind,
            object_id=row.object_id,
            space_id=row.embedding_space_id,
            score=cosine_similarity(query_vector, row.vector or []),
        )
        for row in same_rows
    ]
    scored.sort(key=lambda h: h.score, reverse=True)

    return RouteResult(
        status=RouteStatus.COMPLETED,
        active_space_id=active_space_id,
        hits=scored[:limit],
        considered_same_space=len(same_rows),
        excluded_foreign=excluded_foreign,
    )
