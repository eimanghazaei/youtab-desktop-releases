"""Phase 6.1.6 — recall-filter helpers backing the recall_by_* bus methods.

Pure SQLAlchemy-bound lookups:

* :func:`fetch_categories_for_memory_ids` — for ``recall_by_category``.
  Returns a dict mapping ``memory_id → cognitive_category`` for the
  given ID set. UNIONs across the 4 storage-layer tables that carry
  ``cognitive_category`` (Phase 6.1.1 migration added the column to
  memory_episodic / memory_semantic / memory_procedural /
  memory_reflective).

* :func:`fetch_memory_ids_for_engineering_kind` — for
  ``recall_by_engineering_kind``. Returns the set of ``memory_id``
  values that have at least one row in ``memory_engineering`` with
  the given ``engineering_kind`` for the given tenant.

**Ownership invariant (ND-09):** both queries filter by the canonical
ownership scope. The category lookup is the subtler of the two: it
UNIONs four tables, and only two of them (``memory_episodic``,
``memory_reflective``) carry an owner column. The ownerless pair
(``memory_semantic``, ``memory_procedural``) now carries exact governed
owner/workspace authority and joins only under that predicate — otherwise a
caller could learn that an id exists, and what cognitive category it has, for
a row it cannot read.

**No write paths** — these are read-only filter helpers. The bus
methods (``recall_by_category`` / ``recall_by_engineering_kind``)
delegate to ``recall()`` for the actual retrieval, then post-filter
using the results of these lookups.
"""

from __future__ import annotations

from typing import Iterable

from sqlalchemy import select, union_all
from sqlalchemy.orm import Session

from sqlalchemy import true

from app.db.cognitive_memory_models import MemoryEngineering
from app.memory.models import (
    MemoryEpisodic,
    MemoryProcedure,
    MemoryReflection,
    MemorySemantic,
)
from app.memory.ownership import (
    MemoryOwnershipScope,
    episodic_scope_clause,
    derived_scope_clause,
    reflective_scope_clause,
    visible_memory_id_subquery,
)
from app.memory.tombstone import not_forgotten


CATEGORY_LOOKUP_READ_NAME: str = "memory.recall_by_category"
ENGINEERING_KIND_READ_NAME: str = "memory.recall_by_engineering_kind"


def _readable(table):
    """Exclude erased rows from the category UNION.

    All four durable recall tables carry ``memory_lifecycle_state`` after
    migration 0093. The attribute check remains fail-safe for compatibility
    with older schemas and makes every current UNION leg exclude forgotten
    rows. This is stated rather than assumed: see
    ``test_a_forgotten_memory_is_gone.py::test_category_union_leg_coverage``,
    which fails if a tombstone column is ever added to one of those tables
    without this helper learning about it.
    """
    if hasattr(table, "memory_lifecycle_state"):
        return not_forgotten(table)
    return true()


def fetch_categories_for_memory_ids(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    memory_ids: Iterable[str],
) -> dict[str, str]:
    """Return ``{memory_id: cognitive_category}`` for the given ID set,
    scoped by canonical ownership. Memories the scope cannot read map to
    no entry, indistinguishable from "not found" — the caller already
    treats absence as "category unknown".
    """
    ids = list(memory_ids)
    if not ids:
        return {}
    # A UNION ALL across the 4 storage-layer tables that carry the
    # cognitive_category column (Phase 6.1.1 migration 0023), each leg
    # carrying its own ownership predicate rather than one shared tenant
    # filter.
    owner_clauses = {
        MemoryEpisodic: episodic_scope_clause(scope),
        MemoryReflection: reflective_scope_clause(scope),
        MemorySemantic: derived_scope_clause(scope, MemorySemantic),
        MemoryProcedure: derived_scope_clause(scope, MemoryProcedure),
    }
    parts = []
    for table in (MemoryEpisodic, MemorySemantic, MemoryProcedure, MemoryReflection):
        parts.append(
            select(
                table.id.label("memory_id"),
                table.cognitive_category.label("cognitive_category"),
            )
            .where(table.tenant_id == scope.tenant_id)
            .where(owner_clauses[table])
            .where(table.id.in_(ids))
            .where(_readable(table))
        )
    stmt = union_all(*parts)
    rows = db.execute(stmt).all()
    result: dict[str, str] = {}
    for row in rows:
        # Earliest hit wins; episodic comes first in the UNION order.
        result.setdefault(row.memory_id, row.cognitive_category)
    return result


def fetch_memory_ids_for_engineering_kind(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    engineering_kind: str,
) -> set[str]:
    """Return the ``memory_id`` values with at least one
    ``memory_engineering`` row of the given kind that ``scope`` may read.

    ``memory_engineering`` is an overlay keyed on ``memory_id`` with no
    owner column, so ownership derives from the parent memory. Returning
    the tenant's whole candidate set was a leak in its own right even
    though ``recall_by_engineering_kind`` intersects it with ``recall()``
    afterwards: the set itself enumerates other principals' memory ids.

    Used by ``recall_by_engineering_kind`` as a pre-fetch:
    1. Get the candidate memory_id set with this kind.
    2. Run ``recall()`` normally.
    3. Filter hits to those whose id is in the candidate set.
    """
    stmt = (
        select(MemoryEngineering.memory_id)
        .where(MemoryEngineering.tenant_id == scope.tenant_id)
        .where(MemoryEngineering.memory_id.in_(visible_memory_id_subquery(scope)))
        .where(MemoryEngineering.engineering_kind == engineering_kind)
        .distinct()
    )
    rows = db.execute(stmt).scalars().all()
    return set(rows)


__all__ = [
    "CATEGORY_LOOKUP_READ_NAME",
    "ENGINEERING_KIND_READ_NAME",
    "fetch_categories_for_memory_ids",
    "fetch_memory_ids_for_engineering_kind",
]
