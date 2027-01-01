"""The in-query recall predicate: exclude superseded claims from normal recall.

``not_superseded(model)`` returns a boolean SQL expression that store.py adds to
its candidate queries. It renders as a correlated ``NOT EXISTS`` against the
supersession edge table:

    NOT EXISTS (
        SELECT 1 FROM memory_supersession s
        WHERE s.superseded_kind = <kind>
          AND s.superseded_id   = <model>.id
          AND s.tenant_id       = <model>.tenant_id
          AND s.status          = 'active'
    )

Why in-query and not a post-filter
----------------------------------
The predicate lives **inside** the ``WHERE`` clause, so the database excludes
superseded rows *before* ``ORDER BY`` and ``LIMIT``. A post-filter over an
already-``LIMIT``-ed page would silently shrink the page — and could return
fewer live rows than asked for, or none, while live rows sat one row past the
cut. Excluding in-query is the only correct place (ADR-0043: "a predicate that
runs before ordering and limit").

Composition
-----------
It is a self-contained predicate keyed on the outer row's ``id`` and
``tenant_id``. Added as its own ``.where()`` clause, it composes by plain
conjunction with every other recall predicate — the ownership scope of ND-09
and the erasure/tombstone exclusion of the truthful-erasure work — so a recalled
row must be simultaneously in scope, not erased, and not superseded. It touches
none of their columns and they touch none of its edge table.
"""

from __future__ import annotations

from typing import Any

from app.memory.contradiction.models import MemorySupersession
from app.memory.contradiction.types import EDGE_STATUS_ACTIVE
from sqlalchemy import select
from sqlalchemy.sql.elements import ColumnElement

#: Map a recall model's table name to the MemoryKind value stored on the edge.
#: A membership check here means an unknown model fails loudly rather than
#: silently matching no edges (which would disable the exclusion unnoticed).
_KIND_BY_TABLE: dict[str, str] = {
    "memory_episodic": "episodic",
    "memory_reflective": "reflective",
    "memory_semantic": "semantic",
    "memory_procedural": "procedural",
}


def superseded_kind_for(model: Any) -> str:
    """The edge ``superseded_kind`` literal for a recall model, or raise."""
    table = getattr(model, "__tablename__", None)
    try:
        return _KIND_BY_TABLE[str(table)]
    except KeyError as exc:  # pragma: no cover - guards a future model wired wrong
        raise ValueError(
            f"not_superseded() has no supersession kind mapping for table {table!r}; "
            "add it to _KIND_BY_TABLE or the exclusion silently does nothing"
        ) from exc


def active_supersession_exists(model: Any) -> ColumnElement[bool]:
    """``EXISTS`` an in-effect supersession edge whose superseded side is ``model``."""
    kind = superseded_kind_for(model)
    return (
        select(MemorySupersession.id)
        .where(
            MemorySupersession.superseded_kind == kind,
            MemorySupersession.superseded_id == model.id,
            MemorySupersession.tenant_id == model.tenant_id,
            MemorySupersession.status == EDGE_STATUS_ACTIVE,
        )
        .correlate(model)
        .exists()
    )


def not_superseded(model: Any) -> ColumnElement[bool]:
    """Predicate selecting rows that are **not** currently superseded.

    Correlates on the outer row's ``id`` and ``tenant_id``; suitable to drop
    into a recall query's ``WHERE`` as an additional clause. Mirrors the shape
    of the erasure work's ``recallable`` / ``not_forgotten`` helpers so the two
    exclusions read alike and stack cleanly.
    """
    return ~active_supersession_exists(model)


__all__ = ["not_superseded", "active_supersession_exists", "superseded_kind_for"]
