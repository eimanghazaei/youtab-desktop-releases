"""``cognitive/reflection/`` — typed reflection rows + retrieval policies.

This sibling **owns** :class:`ReflectionRow` (operator-locked at addendum
6.0.1.1 Option A). The :class:`app.cognitive.learning.ReflectionSink`
in Commit 6.0.3 imports ``ReflectionRow`` from this module, not the
reverse.

Default v1 behaviour at Phase 6.0:

* :class:`ReflectionWriter` delegates to
  :meth:`app.memory.bus.MemoryBus.reflect`.
* :class:`ReflectionRetriever` delegates to
  :meth:`MemoryBus.recall` with ``kind=REFLECTIVE``.
* :class:`ReflectionPolicy` per-role policies raise
  :class:`NotImplementedYet(phase="6.5")`.

The cognitive loop's reflect step (Phase 6.4) consumes the writer; the
context-retrieval step consumes the retriever. The full reflection
feedback loop is closed in Phase 6.4 when the loop wires both ends.
"""
from __future__ import annotations

from app.cognitive.reflection.errors import (
    CognitiveReflectionError,
    ReflectionRetrievalFailed,
    ReflectionRowInvalid,
)
from app.cognitive.reflection.models import (
    ReflectionOutcome,
    ReflectionQuery,
    ReflectionRetrievalKey,
    ReflectionRetrievalResult,
    ReflectionRow,
)
from app.cognitive.reflection.protocols import (
    DefaultReflectionRetriever,
    DefaultReflectionWriter,
    ReflectionPolicy,
    ReflectionRetriever,
    ReflectionWriter,
)


__all__ = [
    "CognitiveReflectionError",
    "DefaultReflectionRetriever",
    "DefaultReflectionWriter",
    "ReflectionOutcome",
    "ReflectionPolicy",
    "ReflectionQuery",
    "ReflectionRetrievalFailed",
    "ReflectionRetrievalKey",
    "ReflectionRetrievalResult",
    "ReflectionRetriever",
    "ReflectionRow",
    "ReflectionRowInvalid",
    "ReflectionWriter",
]
