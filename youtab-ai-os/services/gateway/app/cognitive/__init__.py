"""Cognitive substrate — the ``app/cognitive/`` module tree.

Importing this package triggers the capability-graph invariant check
(see :mod:`app.cognitive.capability_graph`). The check raises
:class:`CapabilityGraphInvariantFailed` on any breach of the 13-sibling
manifest (cycles, missing deps, load-bearing-set mismatch, count
mismatch).

The CI smoke gate runs ``python -c "import app.cognitive"`` against a
minimal environment as a substrate-integrity check.

Phase 6.0 ships skeleton-only. Production wiring lives in Phases 6.1
through 6.8, plus 7.6 (Project Edit Mode) and 8 (evaluation
infrastructure). See ``docs/progress/PHASE_06_0_DESIGN.md`` and
``docs/architecture/cognitive_substrate.md`` for the full spec.
"""
from __future__ import annotations

# Importing capability_graph runs the invariant check at module-import
# time. This is the load-bearing CI smoke gate.
from app.cognitive import capability_graph as capability_graph
from app.cognitive import feature_flags as feature_flags
from app.cognitive.flags_registry import KNOWN_FLAG_NAMES
from app.cognitive.protocols import (
    CognitiveCapability,
    CognitiveError,
    Observable,
    ObservableEvent,
    TenantScope,
)


__all__ = [
    "CognitiveCapability",
    "CognitiveError",
    "KNOWN_FLAG_NAMES",
    "Observable",
    "ObservableEvent",
    "TenantScope",
    "capability_graph",
    "feature_flags",
]
