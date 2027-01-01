"""Architecture-intent shapes — Amendment §E (addendum 6.0.0.2).

The intent registry captures the **why** behind architectural structure,
not the *what*. Per ``LEARNING_AND_TRAINING_DIRECTION.md`` §0 and the
operator-locked direction at commit ``216b8ae``, autonomous coding
workflows must understand both, so a technically-correct change does
not become a strategically-destructive one.

Anti-shrink invariant per Amendment §E: ``IntentViolation.violation_severity``
and the field set of :class:`ArchitectureBoundary` cannot be removed.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.cognitive.code.models import CodeArtifactRef


# ===========================================================================
# IntentKind — 13 values registered day-one (addendum 6.0.0.2).
# ===========================================================================


IntentKind = Literal[
    "sovereign_safe_boundary",
    "air_gap_compatible",
    "deterministic_only_path",
    "compliance_critical_subsystem",
    "latency_priority_component",
    "tenant_isolation_sensitive",
    "offline_first_runtime",
    "safety_critical",
    "audit_required",
    "no_external_egress",
    "immutable_after_release",
    "requires_dual_control",
    "financially_consequential",
]
"""13 architectural-intent kinds. Open enum — new kinds add as values,
not new types. Phase 6.5 + 6.7 wire role-specific consumption of
each kind."""


# ===========================================================================
# Severity enum for IntentViolation.
# ===========================================================================


IntentViolationSeverity = Literal["warning", "error", "hard_block"]
"""Three-tier severity. ``hard_block`` is non-negotiable — the
approval workflow (Phase 6.7) refuses the action. ``error`` requires
explicit operator override. ``warning`` surfaces in diff context
without gating."""


# ===========================================================================
# ArchitectureIntent — one declared intent over an artifact scope.
# ===========================================================================


class ArchitectureIntentRef(BaseModel):
    """Lightweight reference to a declared intent."""

    model_config = ConfigDict(frozen=True)

    intent_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)


class ArchitectureIntent(BaseModel):
    """One architectural intent over a scope of code artifacts.

    e.g. ``kind=sovereign_safe_boundary`` over a directory means:
    every change inside this directory must preserve sovereignty
    (no new cloud-only dependencies, no removal of local-runtime
    fallbacks, etc.).
    """

    model_config = ConfigDict(frozen=True)

    intent_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    kind: IntentKind
    artifact_scope: tuple[CodeArtifactRef, ...] = Field(default=())
    """One or more code-artifact refs the intent applies to."""

    rationale: str = Field(..., min_length=1, max_length=4096)
    """The *why*. Free-form text; consumed by Phase 7.K approval-queue
    UI to surface to human reviewers."""

    declared_by: str = Field(..., min_length=1, max_length=64)
    """User ID / agent ID / system actor that declared the intent."""

    declared_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    supersedes: ArchitectureIntentRef | None = Field(default=None)
    """When this intent replaces a prior intent — links the chain so
    Phase 8 evaluation infrastructure can reason about intent
    evolution over time."""

    evidence_refs: tuple[str, ...] = Field(default=())
    """Optional pointers to ADRs / design docs / incident postmortems
    that justify the intent."""


# ===========================================================================
# ArchitectureBoundary — explicit boundaries between scopes.
# ===========================================================================


class ArchitectureBoundary(BaseModel):
    """An explicit architectural boundary with allowed / denied crossings.

    Anti-shrink invariant per Amendment §E: every field below is
    required surface."""

    model_config = ConfigDict(frozen=True)

    boundary_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=256)

    artifact_scopes: tuple[CodeArtifactRef, ...] = Field(default=())
    """The artifacts this boundary applies to."""

    allowed_crossings: tuple[str, ...] = Field(default=())
    """Explicit list of patterns / scopes that may cross the boundary
    (e.g. ``app.shared.*``)."""

    denied_crossings: tuple[str, ...] = Field(default=())
    """Explicit denials. ``denied_crossings`` takes precedence over
    ``allowed_crossings`` when patterns overlap."""

    rationale: str = Field(..., min_length=1, max_length=4096)


# ===========================================================================
# IntentConstraint — derived constraint produced by intent enforcement.
# ===========================================================================


class IntentConstraint(BaseModel):
    """Concrete constraint derived from an intent for a specific
    consumer.

    Bridge between :class:`ArchitectureIntent` (declarative) and
    :class:`app.cognitive.constraint_aware_execution.Constraint`
    (executable). The constraint_aware_execution sibling consumes
    these via the :class:`EnvelopeResolver` protocol.
    """

    model_config = ConfigDict(frozen=True)

    intent_ref: ArchitectureIntentRef
    constraint_kind: str = Field(..., min_length=1, max_length=64)
    """Maps to ``ConstraintKind`` values in
    :mod:`app.cognitive.constraint_aware_execution.models`."""
    constraint_value: str = Field(..., max_length=512)
    soft_or_hard: Literal["soft", "hard"] = "hard"
    """Hard constraints raise on violation; soft constraints log."""


# ===========================================================================
# IntentViolation — what IntentEnforcer returns.
# ===========================================================================


class IntentViolation(BaseModel):
    """A specific violation detected against a proposed change or plan.

    The approval workflow + Project Edit Mode consume this. The
    ``violation_severity`` field is the load-bearing distinction —
    hard_block stops the action, error requires operator override,
    warning surfaces in diff context.

    Anti-shrink invariant per Amendment §E: ``violation_severity``
    cannot be removed.
    """

    model_config = ConfigDict(frozen=True)

    intent_ref: ArchitectureIntentRef
    violation_severity: IntentViolationSeverity
    change_evidence: str = Field(..., max_length=4096)
    """Structured description of what the change does that violates
    the intent."""

    suggested_remediation: str | None = Field(default=None, max_length=4096)
    blocking_path_ref: str | None = Field(default=None, max_length=256)
    """Phase 6.7 approval workflow uses this to surface the specific
    file / endpoint / migration the violation lives in."""


# ===========================================================================
# Placeholder PlanRef shape — full PlanRef lives in cognitive/planning/
# (ships Phase 6.0.8). Defined here so 6.0.7 architecture_intent does not
# import an unshipped sibling.
# ===========================================================================


class PlanRef(BaseModel):
    """Lightweight reference to a plan. Full :class:`Plan` lives in
    :mod:`app.cognitive.planning` (Phase 6.0.8). This shape is the
    minimum surface :class:`IntentEnforcer.proposed_plan_violates_intent`
    needs."""

    model_config = ConfigDict(frozen=True)

    plan_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)


__all__ = [
    "ArchitectureBoundary",
    "ArchitectureIntent",
    "ArchitectureIntentRef",
    "IntentConstraint",
    "IntentKind",
    "IntentViolation",
    "IntentViolationSeverity",
    "PlanRef",
]
