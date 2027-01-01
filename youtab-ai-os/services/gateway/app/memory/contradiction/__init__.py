"""Memory contradiction detection, correction and supersession (ADR-0043).

A correction is recorded as an append-only supersession edge with a confidence,
never as a deletion or overwrite of the superseded claim. Recall excludes the
superseded claim while it and its edge remain durable, auditable history that a
later supersession can reverse.

Public surface
--------------
* :func:`~app.memory.contradiction.detector.detect` /
  :func:`~app.memory.contradiction.detector.find_contradictions` — owner-scoped,
  engine-neutral, threshold-driven detection over :class:`Claim` values.
* :class:`~app.memory.contradiction.supersession.SupersessionManager` — applies,
  inspects, and reverses corrections atomically.
* :func:`~app.memory.contradiction.recall.not_superseded` — the in-query recall
  predicate store.py adds to its candidate queries.
* :class:`~app.memory.contradiction.models.MemorySupersession` — the edge table.

This package imports only its own submodules, ``app.memory.models`` and
``app.db.database`` — never the ``app.memory`` package root — so it is safe to
import from ``store.py`` without an import cycle through the memory bus.
"""

from __future__ import annotations

from app.memory.contradiction.detector import detect, find_contradictions
from app.memory.contradiction.models import MemorySupersession
from app.memory.contradiction.recall import not_superseded
from app.memory.contradiction.supersession import (
    CrossScopeSupersessionError,
    HeldForReviewError,
    SupersessionManager,
)
from app.memory.contradiction.types import (
    EDGE_KIND_SUPERSEDES,
    EDGE_KIND_VERSION,
    EDGE_STATUS_ACTIVE,
    EDGE_STATUS_REVERSED,
    Claim,
    ClaimRef,
    ContradictionVerdict,
)

__all__ = [
    "Claim",
    "ClaimRef",
    "ContradictionVerdict",
    "CrossScopeSupersessionError",
    "EDGE_KIND_SUPERSEDES",
    "EDGE_KIND_VERSION",
    "EDGE_STATUS_ACTIVE",
    "EDGE_STATUS_REVERSED",
    "HeldForReviewError",
    "MemorySupersession",
    "SupersessionManager",
    "detect",
    "find_contradictions",
    "not_superseded",
]
