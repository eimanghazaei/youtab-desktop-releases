"""Constraint-aware execution shapes — Amendment §F (addendum 6.0.0.2).

Cross-cutting decorator over planning + autonomous-coding + cognitive-
loop paths. Every plan + every executable action carries a
:class:`ConstraintEnvelope`. Without explicit operational constraints,
autonomous engineering systems become unsafe and non-sovereign.

Anti-shrink invariant per Amendment §F: ``Constraint.source`` +
:class:`ConstraintEnvelope` fields + ``ConstraintCheckResult.violations``
+ :class:`ExecutionResult` fields cannot be removed.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ===========================================================================
# ConstraintKind — 14 values registered day-one.
# ===========================================================================


ConstraintKind = Literal[
    "latency_budget_ms",
    "memory_budget_mb",
    "cpu_budget_ms",
    "compute_tier",
    "offline_runtime_required",
    "determinism_required",
    "tenant_isolation_required",
    "sovereignty_only",
    "safety_level",
    "local_only_execution",
    "no_external_egress",
    "audit_required",
    "cost_cap_minor_units",
    "wall_clock_max_ms",
]
"""14 constraint kinds spanning latency / memory / CPU / compute-tier /
offline / determinism / tenant isolation / sovereignty / safety /
local-only / egress / audit / cost / wall-clock."""


# ===========================================================================
# ConstraintSource — 5 sources, every constraint traceable.
# ===========================================================================


ConstraintSource = Literal[
    "tenant_policy",
    "role_policy",
    "intent_registry",
    "operator_override",
    "autonomous_workflow_declared",
]
"""Where a constraint came from. Anti-shrink invariant per Amendment
§F: every constraint MUST be traceable to one of these five sources."""


# ===========================================================================
# Constraint + ConstraintEnvelope.
# ===========================================================================


class Constraint(BaseModel):
    """One constraint with structural source-tracking.

    Per Amendment §F: ``source`` is a required field. Constraints
    without traceable provenance are protocol-forbidden."""

    model_config = ConfigDict(frozen=True)

    kind: ConstraintKind
    value: str = Field(..., max_length=512)
    """Free-form value string. Interpreted per ``kind`` (e.g. for
    ``latency_budget_ms``, ``value="5000"``)."""
    source: ConstraintSource


class ConstraintEnvelope(BaseModel):
    """Composed constraint envelope carried by every plan + every
    executable action.

    Per Amendment §F:
    * ``constraints`` is the load-bearing field (the actual constraint
      list).
    * ``evaluation_order`` declares precedence when constraints
      interact (e.g. ``cost_cap`` evaluated before ``latency_budget``).
    * ``conflict_resolution_policy`` governs what wins when two
      sources contradict (e.g. ``intent_registry_wins`` /
      ``operator_override_wins`` / ``strictest_wins`` /
      ``most_recent_wins``).
    * ``traceable_to`` is the audit reference — every envelope carries
      one so the resulting action can be reconstructed from the
      envelope alone.
    """

    model_config = ConfigDict(frozen=True)

    envelope_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    policy_epoch: str = Field(default="legacy-unversioned", min_length=1, max_length=128)
    """Immutable policy revision used to authorize an effect.

    The legacy default preserves read compatibility, but approval and effect
    execution reject it.  Callers must resolve a real policy epoch before an
    external effect can leave the process.
    """

    constraints: tuple[Constraint, ...] = Field(default=())
    evaluation_order: tuple[ConstraintKind, ...] = Field(default=())
    """Optional. If empty, evaluation order is the order in
    ``constraints``."""

    conflict_resolution_policy: str = Field(default="strictest_wins", max_length=64)

    traceable_to: str = Field(..., min_length=1, max_length=128)
    """The audit reference. Required. Phase 6.7 approval workflow +
    Phase 7.K approval-queue UI consult this for the human-review
    trail."""

    approval_timeout_hours: int | None = Field(default=None, ge=1, le=720)
    """Per-action approval timeout (Phase 6.7 Q3-C, additive optional).

    When set and ``now > checkpoint.captured_at + timeout``, the
    approval queue treats the checkpoint as expired: writes one
    ``approval_decision`` row with ``decision="expired"``, emits
    ``cognitive_approval_expired``, and drops it from the pending
    list (lazy on-read enforcement; no background sweep). ``None``
    = no timeout (existing-caller default). Bounded [1, 720] hours
    = [1h, 30d] per ``APPROVAL_TIMEOUT_HOURS_MIN`` /
    ``APPROVAL_TIMEOUT_HOURS_MAX`` in
    ``app.cognitive.loop.limits``."""

    composed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ===========================================================================
# Plan / action reference shapes.
# ===========================================================================


class ExecutableAction(BaseModel):
    """The runtime shape passed to :meth:`ConstraintAwareExecutor.execute_with_envelope`.

    Phase 6.0.7 ships a minimal shape; downstream phases (6.5 multi-
    agent roles, 6.7 approval workflow, 7.6 Project Edit Mode) extend
    via the ``payload`` map without changing the protocol surface.
    """

    model_config = ConfigDict(frozen=True)

    action_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    action_kind: str = Field(..., min_length=1, max_length=64)
    """e.g. ``code_edit``, ``model_route``, ``outbound_message``,
    ``deploy_unit``, ``schema_migration``."""

    payload: dict[str, Any] = Field(default_factory=dict)


class PlanOrActionRef(BaseModel):
    """Union-shape used by :meth:`ConstraintChecker.check`. Carries
    either a plan_id (constraint check applies to a multi-step plan)
    or an action_id (single action).
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["plan", "action"]
    ref_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)


# ===========================================================================
# ConstraintCheckResult — what the checker returns.
# ===========================================================================


class ConstraintViolation(BaseModel):
    """One violation of an envelope constraint."""

    model_config = ConfigDict(frozen=True)

    constraint: Constraint
    observed_value: str = Field(..., max_length=512)
    severity: Literal["soft_warning", "violation", "hard_block"] = "violation"
    rationale: str = Field(..., max_length=2048)


class ConstraintCheckResult(BaseModel):
    """Output of :meth:`ConstraintChecker.check`.

    Anti-shrink invariant per Amendment §F: ``violations`` is the
    load-bearing field. Removing it requires a ROADMAP scope-reduction
    row.
    """

    model_config = ConfigDict(frozen=True)

    satisfied: bool
    """Overall pass / fail. False iff any ``violations`` entry is a
    ``hard_block``."""
    violations: tuple[ConstraintViolation, ...] = Field(default=())
    soft_warnings: tuple[ConstraintViolation, ...] = Field(default=())
    recommended_alternatives: tuple[str, ...] = Field(default=())
    """Free-form hints for how the action could satisfy the envelope."""
    recommended_envelope_relaxation: tuple[str, ...] = Field(default=())
    """If the action is correct and the envelope is too strict, the
    checker can suggest which envelope knobs to widen. Operator-only;
    Phase 6.7 admin surface consumes."""


# ===========================================================================
# ExecutionResult — what the executor returns.
# ===========================================================================


class ExecutionResult(BaseModel):
    """Outcome of :meth:`ConstraintAwareExecutor.execute_with_envelope`.

    Anti-shrink invariant per Amendment §F: every field below is
    required surface.
    """

    model_config = ConfigDict(frozen=True)

    succeeded: bool
    constraint_violations_observed: tuple[ConstraintViolation, ...] = Field(default=())
    """Constraint breaches that occurred during execution (e.g.
    latency budget consumed)."""
    constraint_margins_remaining: dict[str, float] = Field(default_factory=dict)
    """How much budget remained at completion. Map of ``ConstraintKind``
    → remaining value. Phase 6.7 approval workflow + Phase 6.8 cost-
    aware router consume this for post-action review + future routing
    refinement."""
    audit_ref: str = Field(..., min_length=1, max_length=128)
    """The audit row that records this execution. Required."""

    @model_validator(mode="after")
    def _legacy_success_is_quarantined(self) -> ExecutionResult:
        # This legacy protocol is in the same trust domain as the runtime DB
        # role.  Until canonical WP-11 admission and a separately authorized
        # dispatcher/verifier bridge replace it, no executor-authored evidence
        # can make a success claim trustworthy.
        if self.succeeded:
            raise ValueError("legacy_execution_success_quarantined")
        return self


__all__ = [
    "Constraint",
    "ConstraintCheckResult",
    "ConstraintEnvelope",
    "ConstraintKind",
    "ConstraintSource",
    "ConstraintViolation",
    "ExecutableAction",
    "ExecutionResult",
    "PlanOrActionRef",
]
