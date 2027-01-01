"""ConstraintChecker + ConstraintAwareExecutor + EnvelopeResolver
protocols and skeleton defaults.

Three protocols per Amendment §F:

* :class:`EnvelopeResolver` composes the envelope from tenant policy +
  role policy + intent registry + operator override.
* :class:`ConstraintChecker` checks a plan or action against an
  envelope.
* :class:`ConstraintAwareExecutor` wraps execution under the envelope.

Phase 6.0.7 ships skeleton-only defaults raising
:class:`NotImplementedYet`. Phase 6.4 (cognitive loop's act-step),
6.7 (approval workflow), 6.8 (cost-aware router), 7.6 (Project Edit
Mode autonomous-coding paths) wire production implementations.
"""

from __future__ import annotations

from typing import Protocol

from app.cognitive.constraint_aware_execution.models import (
    ConstraintCheckResult,
    ConstraintEnvelope,
    ExecutableAction,
    ExecutionResult,
    PlanOrActionRef,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope

# ===========================================================================
# EnvelopeResolver.
# ===========================================================================


class EnvelopeResolver(Protocol):
    """Composes :class:`ConstraintEnvelope` from tenant_policy +
    role_policy + intent_registry + operator_override.

    Phase 6.0.7 default raises :class:`NotImplementedYet`. Phase 6.7
    wires the real resolver that consumes the
    :class:`app.cognitive.architecture_intent.IntentEnforcer` for
    intent-derived constraints.
    """

    def resolve_for(self, action: ExecutableAction, scope: TenantScope) -> ConstraintEnvelope: ...


# ===========================================================================
# ConstraintChecker.
# ===========================================================================


class ConstraintChecker(Protocol):
    def check(
        self,
        plan_or_action: PlanOrActionRef,
        envelope: ConstraintEnvelope,
        scope: TenantScope,
    ) -> ConstraintCheckResult: ...


# ===========================================================================
# ConstraintAwareExecutor.
# ===========================================================================


class ConstraintAwareExecutor(Protocol):
    """Decorator over :class:`Strategy.run`, plan execution, and
    autonomous-coding steps.

    The default :meth:`execute_with_envelope` raises
    :class:`NotImplementedYet`. The legacy ACT integration quarantines every
    successful result because this producer is not independent from its
    writable runtime journal. Only a future canonical WP-11 admission bridge
    with separately authorized dispatch and verification may replace that
    quarantine.
    """

    def execute_with_envelope(
        self,
        action: ExecutableAction,
        envelope: ConstraintEnvelope,
        scope: TenantScope,
    ) -> ExecutionResult: ...


# ===========================================================================
# Defaults — skeleton-only.
# ===========================================================================


_PHASE = "6.7"


class DefaultEnvelopeResolver:
    def resolve_for(self, action, scope):
        raise NotImplementedYet("EnvelopeResolver.resolve_for", phase=_PHASE)


class DefaultConstraintChecker:
    """Fail closed until a real policy evaluator is injected."""

    def check(self, plan_or_action, envelope, scope):
        raise NotImplementedYet("ConstraintChecker.check", phase="WP-11")


class DefaultConstraintAwareExecutor:
    """Fail-closed placeholder until the canonical WP-11 bridge is wired."""

    def execute_with_envelope(self, action, envelope, scope):
        # A protocol placeholder is not an executor.  Returning success here
        # previously allowed the cognitive loop to claim an effect that never
        # crossed an adapter boundary. Until canonical admission, separately
        # authorized dispatch, and independent verification are integrated,
        # the only honest result is a loud refusal.
        raise NotImplementedYet("ConstraintAwareExecutor.execute_with_envelope", phase="WP-11")


__all__ = [
    "ConstraintAwareExecutor",
    "ConstraintChecker",
    "DefaultConstraintAwareExecutor",
    "DefaultConstraintChecker",
    "DefaultEnvelopeResolver",
    "EnvelopeResolver",
]
