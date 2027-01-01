"""Phase 6.7 Commit 6.7.1 — Approval workflow substrate shapes + errors.

Pydantic + exception surface for the approval substrate. Per
PHASE_06_7_DESIGN.md section 1 / section 9, Commit 6.7.1 ships
substrate only - no business logic, no deciders. Production
implementations (``ApprovalQueueReaderImpl`` + ``ApprovalDeciderImpl``)
land in Commit 6.7.2; ``SafetyReviewerAutoDecider`` lands in 6.7.3;
``BehaviouralAdaptationSink`` wire-through lands in 6.7.4.

**Three-way lockstep with migration 0028.** The ``ApprovalDecision``
enum values MUST match the migration's CHECK constraint set exactly.
``tests/cognitive/test_approval_models.py`` asserts the equality on
every test run to keep them from drifting.

**Anti-emotion AST guard (Phase 6.3 doctrine).** No ``mood`` /
``sentiment`` / ``feeling`` fields anywhere in this module. The guard
re-runs across the cognitive substrate on every CI build.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from app.cognitive.protocols.errors import CognitiveError


# ===========================================================================
# ApprovalDecision enum -- mirrored to migration 0028 CHECK constraint.
# ===========================================================================


class ApprovalDecision(str, Enum):
    """Decision kinds for ``approval_decision.decision``.

    Mirrored to migration 0028's ``ck_approval_decision_kind`` CHECK
    constraint. Three-way lockstep (enum <-> migration <-> tests)
    enforced by ``tests/cognitive/test_approval_models.py``.
    """

    APPROVED = "approved"
    REJECTED = "rejected"
    ESCALATED = "escalated"
    EXPIRED = "expired"
    AUTO_APPROVED_BY_SAFETY_REVIEWER = "auto_approved_by_safety_reviewer"


# ===========================================================================
# ApprovalOutcome -- the decision payload.
# ===========================================================================


class ApprovalOutcome(BaseModel):
    """The outcome of a single approval decision.

    Written to ``approval_decision`` by ``ApprovalDecider.decide()``
    (production impl in 6.7.2). The shape also carries the audit-row
    payload + the ``BehaviouralAdaptationSink`` signal payload --
    both wired in 6.7.4.

    Anti-emotion AST guard (Phase 6.3 doctrine): no ``mood`` /
    ``sentiment`` / ``feeling`` fields. ``rationale`` is
    structured-free-text only; downstream PII inspection is out of
    Phase 6.7 scope (deferred to Phase 7.M memory inspector).
    """

    model_config = ConfigDict(frozen=True)

    decision: ApprovalDecision

    rationale: str | None = Field(default=None, max_length=2048)
    """Optional free-text rationale. Max length matches
    ``approval_decision.decision_rationale`` VARCHAR(2048) +
    ``DECISION_RATIONALE_MAX_LEN`` in ``app.cognitive.loop.limits``."""

    decided_by_role_id: str | None = Field(
        default=None, min_length=1, max_length=64
    )
    """Role id of the deciding agent. ``None`` for ``expired``
    decisions (lazy on-read expiry path -- no human / agent involved)."""


# ===========================================================================
# ApprovalCheckpointView -- minimal skeleton, fields finalized in 6.7.2.
# ===========================================================================


class ApprovalCheckpointView(BaseModel):
    """Per-checkpoint view surfaced by ``ApprovalQueueReader``.

    Fields LOCKED at Phase 6.7.2 per design §1 + §11 risk row 6.
    Seven fields total: three checkpoint-identity fields, two
    loop-state fields, one timeout field, one latest-decision pointer.

    **Deferred to a later phase** (out of 6.7.2 scope):

    * ``fail_closed_marker: dict | None`` opaque pass-through per
      §11 row 6. ``loop_checkpoint`` has no ``metadata`` column today,
      so there is nothing to surface. Adding it requires a separate
      substrate change to persist the marker at checkpoint-write time.
      Revisit when marker persistence lands.
    """

    model_config = ConfigDict(frozen=True)

    checkpoint_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    iteration_id: str = Field(..., min_length=1, max_length=64)
    current_step: str = Field(..., min_length=1, max_length=32)
    captured_at: datetime
    approval_timeout_hours: int | None = Field(
        default=None, ge=1, le=720
    )
    """Per-action timeout copied from the ``ConstraintEnvelope`` at
    checkpoint-write time. Bounds [1, 720] mirror the envelope shape
    + ``APPROVAL_TIMEOUT_HOURS_MIN`` / ``_MAX`` in
    ``app.cognitive.loop.limits``. ``None`` = no timeout (existing
    indefinite-pending behaviour)."""
    latest_decision: ApprovalDecision | None = Field(default=None)


# ===========================================================================
# Exceptions -- ship the surfaces; enforcement lives in 6.7.2.
# ===========================================================================


class ApprovalSubstrateDormant(CognitiveError):
    """Raised when the approval substrate is dormant for the tenant.

    The substrate is dormant when ``cognitive_approval_enabled`` flag
    is False (the default per Phase 6.0.1 rollout discipline). In
    dormant mode, ``ApprovalQueueReader.list_pending`` returns ``[]``
    and ``ApprovalDecider.decide`` raises this error.

    Tenants opt in by flipping ``cognitive_approval_enabled`` to True
    via the Phase 6.6 admin flag PATCH endpoint.
    """

    error_code: str = "cognitive_approval_substrate_dormant"
    http_status: int | None = 409


class CrossTenantApprovalRejected(CognitiveError):
    """Raised when a decider sees a tenant-mismatch between the
    reviewer's role and the checkpoint being decided.

    Per PHASE_06_7_DESIGN.md section 10 item 7: ``ApprovalDecider.decide()``
    raises this BEFORE writing the ``approval_decision`` row when
    ``reviewer_role.tenant_id != checkpoint.tenant_id``.

    The enforcement lives in the production impl (Commit 6.7.2); the
    substrate ships the exception class here so 6.7.2 callers can
    raise it without forward-declaration churn.

    Attributes:
        checkpoint_id: The checkpoint that was being decided.
        attempted_role_tenant_id: The tenant of the reviewer's role.
        checkpoint_tenant_id: The tenant of the checkpoint itself.
    """

    error_code: str = "cognitive_cross_tenant_approval_rejected"
    http_status: int | None = 403

    def __init__(
        self,
        message: str = "",
        *,
        checkpoint_id: str,
        attempted_role_tenant_id: str,
        checkpoint_tenant_id: str,
    ) -> None:
        self.checkpoint_id = checkpoint_id
        self.attempted_role_tenant_id = attempted_role_tenant_id
        self.checkpoint_tenant_id = checkpoint_tenant_id
        full_message = message or (
            f"cross-tenant approval rejected: checkpoint {checkpoint_id} "
            f"belongs to tenant {checkpoint_tenant_id} but reviewer role "
            f"belongs to tenant {attempted_role_tenant_id}"
        )
        super().__init__(full_message)


__all__ = [
    "ApprovalCheckpointView",
    "ApprovalDecision",
    "ApprovalOutcome",
    "ApprovalSubstrateDormant",
    "CrossTenantApprovalRejected",
]
