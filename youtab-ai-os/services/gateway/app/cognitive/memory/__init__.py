"""``cognitive/memory/`` — cognitive-layer adapter over the existing
:class:`app.memory.bus.MemoryBus`.

Default v1 behaviour at Phase 6.0:

* Basic read/write paths delegate to ``get_memory_bus()`` so cognitive
  callers can stop importing ``app.memory.bus`` directly.
* 8-category-aware methods (lineage inspection, decay policy admin,
  category registry expansion) raise
  :class:`app.cognitive.protocols.errors.NotImplementedYet` with
  ``phase="6.1"`` so a runtime call against an unwired surface gives
  an actionable error.

The sibling is intentionally **not** load-bearing: the canonical
implementation continues to live in :mod:`app.memory`. ``cognitive/memory/``
exists to give downstream cognitive consumers a stable protocol surface
that survives the 8-category expansion in Phase 6.1.
"""
from __future__ import annotations

from app.cognitive.memory.errors import (
    CognitiveMemoryError,
    CrossTenantMemoryAccess,
    MemoryCategoryUnknown,
)
from app.cognitive.memory.models import (
    CognitiveMemoryQuery,
    CognitiveMemoryWriteRequest,
    MemoryDecayPolicy,
    MemoryLineageNode,
)
from app.cognitive.memory.protocols import (
    MemoryCategoryRegistry,
    MemoryInspector,
    MemoryReader,
    MemoryReflector,
    MemoryWriter,
)


__all__ = [
    "CognitiveMemoryError",
    "CognitiveMemoryQuery",
    "CognitiveMemoryWriteRequest",
    "CrossTenantMemoryAccess",
    "MemoryCategoryRegistry",
    "MemoryCategoryUnknown",
    "MemoryDecayPolicy",
    "MemoryInspector",
    "MemoryLineageNode",
    "MemoryReader",
    "MemoryReflector",
    "MemoryWriter",
]
