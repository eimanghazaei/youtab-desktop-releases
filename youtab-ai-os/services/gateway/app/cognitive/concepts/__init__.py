"""``cognitive/concepts/`` — Human Concept Understanding contract layer.

Skeleton-only at Phase 6.0. Every protocol method raises
:class:`NotImplementedYet(phase="6.3")`. Phase 6.3 (Human Concept
Understanding) wires the production implementations.

**Anti-pattern guard.** Per the operator-locked direction in
:doc:`COGNITION_DIRECTION` §3.5 (Behavioural understanding) and §5
anti-pattern list:

> Personification (faked emotion / anthropomorphic UI / "I feel X"
> prose) is a UX anti-pattern that erodes user trust and creates
> false-affordance bugs.

The concept sibling captures **patterns** (intent shape, urgency
signal, decision style, trust state) — it does **not** simulate
emotions or surface anthropomorphic UI. Implementations must respect
this discipline.
"""
from __future__ import annotations

from app.cognitive.concepts.errors import (
    CognitiveConceptsError,
    ConceptShapeInvalid,
    GoalNotFound,
)
from app.cognitive.concepts.models import (
    DecisionPattern,
    Goal,
    GoalStatus,
    IntentSignal,
    StressSignal,
    TrustScore,
)
from app.cognitive.concepts.protocols import (
    DecisionPatternMiner,
    GoalStackReader,
    GoalStackWriter,
    IntentSignalDetector,
    StressSignalDetector,
    TrustScoreReader,
)


__all__ = [
    "CognitiveConceptsError",
    "ConceptShapeInvalid",
    "DecisionPattern",
    "DecisionPatternMiner",
    "Goal",
    "GoalNotFound",
    "GoalStackReader",
    "GoalStackWriter",
    "GoalStatus",
    "IntentSignal",
    "IntentSignalDetector",
    "StressSignal",
    "StressSignalDetector",
    "TrustScore",
    "TrustScoreReader",
]


# ---------------------------------------------------------------------------
# Phase 6.3.6 — capability-layer adapter wire-through.
# ---------------------------------------------------------------------------

from app.cognitive.concepts import adapter as _adapter_module  # noqa: E402
adapter = _adapter_module
__all__ += ["adapter"]
