"""Errors raised under ``app.cognitive.constraint_aware_execution``."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveConstraintError(CognitiveError):
    """Base for every error raised under
    ``app.cognitive.constraint_aware_execution``."""

    error_code: str = "cognitive_constraint_error"


class ConstraintEnvelopeUnresolvable(CognitiveConstraintError):
    """Raised when :meth:`EnvelopeResolver.resolve_for` cannot
    compose an envelope (e.g. tenant policy missing required field
    that the action mandates)."""

    error_code: str = "cognitive_constraint_envelope_unresolvable"
    http_status: int | None = 422


class ConstraintViolatedAtRuntime(CognitiveConstraintError):
    """Raised by :class:`ConstraintAwareExecutor` when an action
    breaches its envelope mid-execution (e.g. latency budget consumed
    before completion)."""

    error_code: str = "cognitive_constraint_violated_at_runtime"
    http_status: int | None = 409


class EnvelopeConflict(CognitiveConstraintError):
    """Raised when two sources contribute contradictory constraints
    (e.g. tenant_policy says ``sovereignty_only=true`` but operator-
    override permits cloud routing). ``ConstraintEnvelope.conflict_resolution_policy``
    governs which wins."""

    error_code: str = "cognitive_envelope_conflict"
    http_status: int | None = 409


class OperatorOverrideExpired(CognitiveConstraintError):
    """Operator overrides have a TTL. After expiry, the underlying
    tenant / role / intent-registry constraint reasserts."""

    error_code: str = "cognitive_operator_override_expired"
    http_status: int | None = 410


__all__ = [
    "CognitiveConstraintError",
    "ConstraintEnvelopeUnresolvable",
    "ConstraintViolatedAtRuntime",
    "EnvelopeConflict",
    "OperatorOverrideExpired",
]
