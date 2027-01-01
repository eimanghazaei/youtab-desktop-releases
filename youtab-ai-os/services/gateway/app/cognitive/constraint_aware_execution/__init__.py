"""``cognitive/constraint_aware_execution/`` — Amendment §F (addendum 6.0.0.2).

**Load-bearing.** Cross-cutting :class:`ConstraintEnvelope` decorator
over every planning + autonomous-coding + cognitive-loop path. Without
explicit operational constraints, autonomous engineering systems
become unsafe and non-sovereign.

Three protocols (per Amendment §F):

* :class:`EnvelopeResolver` — composes envelope from tenant_policy +
  role_policy + intent_registry + operator_override.
* :class:`ConstraintChecker` — checks plan/action against envelope.
* :class:`ConstraintAwareExecutor` — executes under the envelope.

14 :data:`ConstraintKind` values registered day-one. 5
:data:`ConstraintSource` values, every constraint traceable.

Anti-shrink invariant per Amendment §F: ``Constraint.source`` +
:class:`ConstraintEnvelope` fields + ``ConstraintCheckResult.violations``
+ :class:`ExecutionResult` fields cannot be removed.

Ships paired with :mod:`app.cognitive.architecture_intent` in Commit
6.0.7 (the "operational-grounding pair"). Imports
:class:`app.cognitive.architecture_intent.IntentEnforcer` indirectly
through the wired resolver in Phase 6.7.
"""

from __future__ import annotations

from app.cognitive.constraint_aware_execution.errors import (
    CognitiveConstraintError,
    ConstraintEnvelopeUnresolvable,
    ConstraintViolatedAtRuntime,
    EnvelopeConflict,
    OperatorOverrideExpired,
)
from app.cognitive.constraint_aware_execution.models import (
    Constraint,
    ConstraintCheckResult,
    ConstraintEnvelope,
    ConstraintKind,
    ConstraintSource,
    ConstraintViolation,
    ExecutableAction,
    ExecutionResult,
    PlanOrActionRef,
)
from app.cognitive.constraint_aware_execution.protocols import (
    ConstraintAwareExecutor,
    ConstraintChecker,
    DefaultConstraintAwareExecutor,
    DefaultConstraintChecker,
    DefaultEnvelopeResolver,
    EnvelopeResolver,
)

__all__ = [
    "CognitiveConstraintError",
    "Constraint",
    "ConstraintAwareExecutor",
    "ConstraintChecker",
    "ConstraintCheckResult",
    "ConstraintEnvelope",
    "ConstraintEnvelopeUnresolvable",
    "ConstraintKind",
    "ConstraintSource",
    "ConstraintViolatedAtRuntime",
    "ConstraintViolation",
    "DefaultConstraintAwareExecutor",
    "DefaultConstraintChecker",
    "DefaultEnvelopeResolver",
    "EnvelopeConflict",
    "EnvelopeResolver",
    "ExecutableAction",
    "ExecutionResult",
    "OperatorOverrideExpired",
    "PlanOrActionRef",
]
