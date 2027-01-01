"""Cognitive-loop shapes — Phase 6.0.8 (per COGNITION_DIRECTION §3
+ COGNITIVE_OS_ALIGNMENT §6.4).

The 9-step loop:

    1. prepare_context   — assemble identity / project / temporal /
                           tool / policy / goal / reflection context.
    2. retrieve          — recall relevant memory + reflection rows.
    3. reason            — language-model call producing intermediate
                           thought.
    4. plan              — deliberative plan if action surface is
                           multi-step (delegates to cognitive/planning).
    5. act               — execute one step under constraint envelope.
    6. observe           — capture outcome; structured.
    7. update_memory     — persist the interaction.
    8. reflect           — typed reflection row written via
                           cognitive/reflection + cognitive/learning.
    9. next_step         — decide whether to loop again or return.

Phase 6.0.8 ships the contract; Phase 6.4 wires the production
implementation. The contract carries:

* :class:`LoopContext` — input to each iteration.
* :class:`LoopStepResult` — output of each step.
* :class:`LoopCheckpoint` — captured loop state for replay /
  resumption / approval gating.
* :class:`LoopIterationResult` — the final return.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from app.cognitive.constraint_aware_execution.models import (
    ConstraintEnvelope,
)
from pydantic import BaseModel, ConfigDict, Field

# ===========================================================================
# Step enum.
# ===========================================================================


class LoopStepName(str, Enum):
    """The ten canonical loop step names (VERIFY added between OBSERVE and
    UPDATE_MEMORY for the evidence-gated lifecycle)."""

    PREPARE_CONTEXT = "prepare_context"
    RETRIEVE = "retrieve"
    REASON = "reason"
    PLAN = "plan"
    ACT = "act"
    OBSERVE = "observe"
    VERIFY = "verify"
    UPDATE_MEMORY = "update_memory"
    REFLECT = "reflect"
    NEXT_STEP = "next_step"


ALL_LOOP_STEPS: tuple[LoopStepName, ...] = (
    LoopStepName.PREPARE_CONTEXT,
    LoopStepName.RETRIEVE,
    LoopStepName.REASON,
    LoopStepName.PLAN,
    LoopStepName.ACT,
    LoopStepName.OBSERVE,
    LoopStepName.VERIFY,
    LoopStepName.UPDATE_MEMORY,
    LoopStepName.REFLECT,
    LoopStepName.NEXT_STEP,
)
"""Canonical 10-step order — VERIFY added between OBSERVE and UPDATE_MEMORY for
the evidence-gated lifecycle observe→plan→reason→act→verify→reflect. Anti-shrink
invariant: future versions may ADD steps (e.g. ``approval_gate``) but none of
these canonical steps may be removed without a ROADMAP scope-reduction row."""


class LoopStepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    AWAITING_APPROVAL = "awaiting_approval"


# ===========================================================================
# Loop context + result shapes.
# ===========================================================================


class LoopContext(BaseModel):
    """Input to one cognitive-loop iteration.

    Carries the full :doc:`COGNITION_DIRECTION` §3.3 contextual-reasoning
    payload: identity / project / temporal / tool-capability / policy /
    goal / reflection. Each is optional at the protocol level (the
    prepare_context step populates them); the shape is required.
    """

    model_config = ConfigDict(frozen=True)

    iteration_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)
    session_id: str | None = Field(default=None, max_length=64)

    role_id: str | None = Field(default=None, max_length=64)
    """Which agent role is driving this iteration (if any)."""

    goal_summary: str = Field(..., min_length=1, max_length=2048)
    """What the loop is trying to achieve this iteration."""

    constraint_envelope: ConstraintEnvelope | None = Field(default=None)
    """Per-iteration envelope; the act-step honours it via
    :class:`ConstraintAwareExecutor`."""

    # Phase-6.3-populated context (currently raises NotImplementedYet
    # in concepts/ defaults).
    identity_context: dict[str, Any] = Field(default_factory=dict)
    project_context: dict[str, Any] = Field(default_factory=dict)
    temporal_context: dict[str, Any] = Field(default_factory=dict)
    tool_context: dict[str, Any] = Field(default_factory=dict)
    policy_context: dict[str, Any] = Field(default_factory=dict)
    goal_context: dict[str, Any] = Field(default_factory=dict)
    reflection_context: dict[str, Any] = Field(default_factory=dict)

    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LoopStepResult(BaseModel):
    """Output of one step within a loop iteration."""

    model_config = ConfigDict(frozen=True)

    iteration_id: str = Field(..., min_length=1, max_length=64)
    step: LoopStepName
    status: LoopStepStatus
    output_summary: str | None = Field(default=None, max_length=4096)
    rationale: str | None = Field(default=None, max_length=4096)
    started_at: datetime
    completed_at: datetime | None = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LoopCheckpoint(BaseModel):
    """Captured state of a loop iteration. Phase 6.7 approval workflow
    consumes for human-in-the-loop pause / resume."""

    model_config = ConfigDict(frozen=True)

    checkpoint_id: str = Field(..., min_length=1, max_length=64)
    iteration_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)

    completed_steps: tuple[LoopStepName, ...] = Field(default=())
    current_step: LoopStepName
    awaiting_approval: bool = False

    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LoopIterationDecision(str, Enum):
    """Decision returned by the next_step decider."""

    CONTINUE = "continue"
    """Loop another iteration."""
    COMPLETE = "complete"
    """Goal satisfied; return the result."""
    ESCALATE = "escalate"
    """Surface to operator / approval queue."""
    STALL = "stall"
    """Cannot make progress; report the blocker."""


class LoopIterationResult(BaseModel):
    """Final return shape after one or more iterations."""

    model_config = ConfigDict(frozen=True)

    iteration_id: str = Field(..., min_length=1, max_length=64)
    decision: LoopIterationDecision
    step_results: tuple[LoopStepResult, ...] = Field(default=())
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    summary: str = Field(..., max_length=4096)


__all__ = [
    "ALL_LOOP_STEPS",
    "FAIL_CLOSED_MARKER_KEY",
    "FAIL_CLOSED_RESERVATION_PHASE_CLAIM",
    "FAIL_CLOSED_RESERVATION_PHASE_TOOL_ACL",
    "FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED",
    "FAIL_CLOSED_TRIGGER_TOOL_ACL_DENIED",
    "FailClosedMarker",
    "LoopCheckpoint",
    "LoopContext",
    "LoopIterationDecision",
    "LoopIterationResult",
    "LoopStepName",
    "LoopStepResult",
    "LoopStepStatus",
    "attach_fail_closed_marker",
]


# ===========================================================================
# Phase 6.6.1 — fail_closed_marker substrate (per ADR 0014 / OP 11).
#
# The strict-accuracy + fail-closed honesty protocol (operator-locked
# 2026-05-21) requires every fail-closed cognitive path to surface a
# structured marker on LoopStepResult.metadata rather than silently
# eliding uncertainty. The marker is a dict[str, Any]-shaped entry
# keyed by FAIL_CLOSED_MARKER_KEY; the FailClosedMarker model below
# pins the shape so downstream consumers (Phase 6.7 approval queue,
# Phase 7.M inspector, Phase 7.x client surfaces) bind to a stable
# contract. The act-step tool-ACL gate populates
# trigger=FAIL_CLOSED_TRIGGER_TOOL_ACL_DENIED; the reason-step ADR 0014
# claim gate populates trigger=FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED.
# ===========================================================================


FAIL_CLOSED_MARKER_KEY: str = "fail_closed_marker"
"""Canonical key under which :class:`FailClosedMarker` is stored
inside :attr:`LoopStepResult.metadata`. Downstream consumers MUST
read via this constant — never a hard-coded literal — so renaming
remains a one-line refactor."""


FAIL_CLOSED_TRIGGER_TOOL_ACL_DENIED: str = "tool_acl_denied"
"""Trigger for the act-step structural tool-ACL refusal (ADR 0013).
Populated by
:meth:`app.cognitive.loop.steps.act.ActStepImpl._check_tool_acl`."""


FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED: str = "claim_unverified_pending_6_8"
"""Trigger for the ADR 0014 claim gate — a claim that is neither
real-time-search-backed, nor verified-knowledge-base-backed, nor
explicitly flagged as unverified.

Named as a constant deliberately. From Phase 6.6 until the claim gate
landed, this string existed **only inside docstrings** in this module
and in :mod:`app.admin.safety_controls.audit_kinds`: the sole
production construction of :class:`FailClosedMarker` hard-coded
``"tool_acl_denied"``, so the second declared trigger of an
*"operator-locked, non-negotiable"* protocol was unreachable by
construction. A grep for the value now finds a symbol with callers.

Populated by
:meth:`app.cognitive.loop.steps.reason.ReasonStepImpl._check_claim_verification`."""


FAIL_CLOSED_RESERVATION_PHASE_TOOL_ACL: str = "6.6"
"""``reservation_phase`` for the tool-ACL trigger."""


FAIL_CLOSED_RESERVATION_PHASE_CLAIM: str = "6.8"
"""``reservation_phase`` for the claim-verification trigger.

Retained as ``"6.8"`` even though the gate ships outside a "Phase 6.8"
work package: the value identifies which phase *owns the trigger
semantics* (:class:`FailClosedMarker` ``:276-286``), and ADR 0014
``:52`` assigns those semantics to the cost-aware model router.
Renumbering it would break the marker contract that
:doc:`progress/PHASE_06_6_DESIGN` ``:537`` and downstream consumers
were told to bind to, for no behavioural gain."""


class FailClosedMarker(BaseModel):
    """Structured fail-closed event on a cognitive-loop step.

    Per Operating Principle 11 (Strict accuracy + fail-closed
    honesty, operator-locked 2026-05-21), every cognitive path that
    surfaces uncertainty MUST attach this marker rather than silently
    eliding. Absence of the marker on a fail-closed path is a
    doctrinal violation.

    See :doc:`architecture/COGNITIVE_DOCTRINE` §17 +
    :doc:`adr/0014-strict-accuracy-fail-closed-protocol`.
    """

    model_config = ConfigDict(frozen=True)

    trigger: str = Field(
        ...,
        description=(
            "Why fail-closed fired. Phase 6.6 populates "
            "'tool_acl_denied'; Phase 6.8 populates "
            "'claim_unverified_pending_6_8'. Free-string by design — "
            "downstream phases may introduce additional triggers "
            "without breaking the substrate contract."
        ),
        min_length=1,
        max_length=64,
    )
    role_id: str | None = Field(
        default=None,
        description=(
            "AgentRoleDefinition.role_id whose ACL/policy caused the "
            "fail-closed event. None when fail-closed fires outside "
            "the role-resolution surface."
        ),
        max_length=64,
    )
    subject_id: str = Field(
        ...,
        description=(
            "ID of the subject the fail-closed event is about — "
            "tool_id for tool_acl_denied; claim_id for "
            "claim_unverified_pending_6_8."
        ),
        min_length=1,
        max_length=128,
    )
    reservation_phase: str = Field(
        ...,
        description=(
            "Phase ID that owns the trigger semantics. '6.6' for "
            "tool_acl_denied (ships in 6.6.4); '6.8' for "
            "claim_unverified_pending_6_8 (reserved here, emission in "
            "Phase 6.8 cost-aware model router)."
        ),
        min_length=1,
        max_length=8,
    )


def attach_fail_closed_marker(
    metadata: dict[str, Any] | None,
    marker: FailClosedMarker,
) -> dict[str, Any]:
    """Return a new metadata dict with the fail-closed marker attached.

    Pure helper — does not mutate the input. Use when constructing a
    :class:`LoopStepResult` that needs to surface a fail-closed event
    without re-implementing the key + serialization shape.

    Per ADR 0014, this is the only sanctioned write path for the
    marker; tests assert that ``metadata[FAIL_CLOSED_MARKER_KEY]`` is
    a :class:`FailClosedMarker` model_dump after construction.
    """
    base = dict(metadata) if metadata is not None else {}
    base[FAIL_CLOSED_MARKER_KEY] = marker.model_dump()
    return base
