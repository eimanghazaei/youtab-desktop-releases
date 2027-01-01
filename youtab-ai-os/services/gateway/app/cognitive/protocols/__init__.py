"""Cross-sibling protocols + shared types for the cognitive substrate.

These are the *only* shapes that cross sibling boundaries. They have no
runtime dependencies on any particular sibling implementation. Downstream
phases (6.1–6.8, 7.6, 8) consume these protocols in their type hints; the
contract layer they define is the substrate's primary stability guarantee.

See ``docs/progress/PHASE_06_0_DESIGN.md`` §5.3 and
``docs/architecture/cognitive_substrate.md`` §4 for the full spec.
"""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError
from app.cognitive.protocols.observable import Observable, ObservableEvent
from app.cognitive.protocols.tenant_scope import CognitiveCapability, TenantScope


__all__ = [
    "CognitiveCapability",
    "CognitiveError",
    "Observable",
    "ObservableEvent",
    "TenantScope",
]
