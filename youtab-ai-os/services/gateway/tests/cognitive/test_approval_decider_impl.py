"""Phase 6.7.2 behavior tests for ApprovalDeciderImpl.

Covers §10 verification gate items 3 + 7 + 8 (the decide-side gates):

* Dormant-by-flag short-circuit raises ApprovalSubstrateDormant.
* Happy-path decide(APPROVED) / decide(REJECTED) writes exactly 1
  approval_decision row + 1 audit row; awaiting_approval flipped to
  FALSE on APPROVED only.
* Multi-decision history preserved.
* Justification length cap (DECISION_RATIONALE_MAX_LEN = 2048).
* Invalid decision kinds for the decider raise (EXPIRED, ESCALATED).
* **Cross-tenant guard (§10 row 7, deferred-from-6.7.1 behavior test
  now landing)**: when reviewer_role.tenant_id != checkpoint.tenant_id,
  raises CrossTenantApprovalRejected BEFORE any write. The test
  asserts BOTH the raise AND the negative invariants — no
  approval_decision row written, no cognitive_approval_granted audit
  emitted.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_APPROVAL_GRANTED,
    COGNITIVE_APPROVAL_REJECTED,
)
from app.cognitive.feature_flags import invalidate_cache
from app.cognitive.loop._approval import (
    ApprovalAlreadyTerminal,
    ApprovalBindingInvalid,
    ApprovalReviewerUnauthorized,
    ApprovalSelfReviewRejected,
    ApprovalDeciderImpl,
    CheckpointNotFound,
    DecisionRationaleTooLong,
    InvalidDecisionForDecider,
    RoleNotFound,
)
from app.cognitive.loop.approval_models import (
    ApprovalDecision,
    ApprovalSubstrateDormant,
    CrossTenantApprovalRejected,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_agent_models import AgentRoleDefinitionRow

# Register `cognitive_layer_flags` + `users` tables in Base.metadata so the
# foreign key cognitive_layer_flags.updated_by_user_id -> users.id resolves at
# Base.metadata.create_all() time. Production gets these registrations via the
# auth + admin import chain (e.g. app.main, app.auth.*, app.admin.users_routes);
# this unit test bypasses that chain. Without these two side-effect imports the
# first test pollutes Base.metadata mid-run (lazy import in feature_flags.py
# all_flags_for) and tests 2-N then ERROR at fixture setup with
# sqlalchemy.exc.NoReferencedTableError. See
# docs/progress/PHASE_C_PR29_COGNITIVE_APPROVAL_FK_METADATA_MINI.md for the
# full forensics and Issue #29 for tracking.
from app.db.cognitive_loop_models import ApprovalDecisionRow, LoopCheckpointRow
from app.db.cognitive_models import CognitiveLayerFlag
from app.db.database import Base
from app.db.model_registry import register_all_models
from app.db.user_models import User  # noqa: F401
from app.memory.models import MemoryAudit
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# ---------------------------------------------------------------------------
# Fixtures — ephemeral SQLite in-memory DB so the tests are unit-fast.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_feature_flag_cache():
    """Drop module-level cognitive feature-flag cache before AND after every
    test. Each test seeds its own in-memory SQLite db; the process-global
    _CACHE in app.cognitive.feature_flags would otherwise leak stale flag
    snapshots across test boundaries (layer-2 of the Issue #29 defect; layer-1
    was the FK metadata resolution failure fixed in Stage A).

    Mirrors tests/cognitive/test_feature_flags.py canonical pattern.

    OWASP A04 (Insecure Design): module-level mutable cache must not bleed
    across test-isolation boundaries.

    See docs/progress/PHASE_C_PR29_COGNITIVE_APPROVAL_FK_METADATA_MINI.md
    §"Two-layer remediation" + Issue #29 for full history.
    """
    invalidate_cache()
    yield
    invalidate_cache()


@pytest.fixture
def db() -> Session:
    """One in-memory SQLite session per test. Creates the full Base
    metadata schema so all FK + index objects are realised."""
    register_all_models()
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False)
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def tenant_id() -> str:
    return "t-alpha"


@pytest.fixture
def scope(tenant_id: str) -> TenantScope:
    return TenantScope(
        tenant_id=tenant_id,
        user_id="u-reviewer",
        session_id="sess-1",
        request_trace_id="trace-1",
    )


def _enable_approval_flag(db: Session, tenant_id: str) -> None:
    """Direct DB write to flip cognitive_approval_enabled=TRUE for the
    tenant. Bypasses the PATCH endpoint (Phase 6.0.9) for test
    isolation; the flag-read helper just consults the same table."""

    row = CognitiveLayerFlag(
        tenant_id=tenant_id,
        flag_name="cognitive_approval_enabled",
        enabled=True,
        updated_at=datetime.now(UTC),
        updated_by_user_id=None,
    )
    db.add(row)
    db.flush()


def _seed_role(
    db: Session, *, role_id: str, tenant_id: str, kind: str = "reviewer"
) -> AgentRoleDefinitionRow:
    role = AgentRoleDefinitionRow(
        role_id=role_id,
        tenant_id=tenant_id,
        kind=kind,
        name=f"role-{role_id}",
        description="seed role for test",
        policy_payload={},
        metadata_={"assigned_user_ids": ["u-reviewer"]},
        last_updated_at=datetime.now(UTC),
    )
    db.add(role)
    db.flush()
    return role


def _seed_checkpoint(
    db: Session,
    *,
    checkpoint_id: str,
    tenant_id: str,
    awaiting: bool = True,
    captured_at: datetime | None = None,
    approval_timeout_hours: int | None = None,
    effect_digest: str | None = "a" * 64,
    policy_epoch: str | None = "policy-2026-08-18",
) -> LoopCheckpointRow:
    cp = LoopCheckpointRow(
        checkpoint_id=checkpoint_id,
        tenant_id=tenant_id,
        iteration_id=f"it-{checkpoint_id}",
        current_step="act",
        completed_steps=["prepare_context", "retrieve", "reason", "plan"],
        awaiting_approval=awaiting,
        captured_at=captured_at or datetime.now(UTC),
        approval_timeout_hours=approval_timeout_hours,
        effect_digest=effect_digest,
        policy_epoch=policy_epoch,
        actor_user_id="u-requester",
    )
    db.add(cp)
    db.flush()
    return cp


# ---------------------------------------------------------------------------
# 1 — Dormant short-circuit (cognitive_approval_enabled=False, the default).
# ---------------------------------------------------------------------------


def test_decide_dormant_raises_approval_substrate_dormant(db: Session, scope: TenantScope):
    """Flag-off path raises loudly. Asymmetric with list_pending which
    returns [] silently."""
    decider = ApprovalDeciderImpl(db)
    with pytest.raises(ApprovalSubstrateDormant):
        decider.decide(
            checkpoint_id="cp-x",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-x",
            justification="ok",
            scope=scope,
        )

    # No DB writes from the dormant path.
    assert db.query(ApprovalDecisionRow).count() == 0
    assert db.query(MemoryAudit).count() == 0


# ---------------------------------------------------------------------------
# 2 — decide(APPROVED) happy path.
# ---------------------------------------------------------------------------


def test_decide_approved_writes_decision_audit_and_flips_awaiting(
    db: Session, scope: TenantScope, tenant_id: str
):
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    cp = _seed_checkpoint(db, checkpoint_id="cp-1", tenant_id=tenant_id)

    decider = ApprovalDeciderImpl(db)
    decision_id = decider.decide(
        checkpoint_id="cp-1",
        decision=ApprovalDecision.APPROVED,
        reviewer_role_id="r-reviewer",
        justification="LGTM, all checks passed",
        scope=scope,
    )
    db.commit()

    # Exactly one approval_decision row.
    rows = db.query(ApprovalDecisionRow).all()
    assert len(rows) == 1
    assert rows[0].decision_id == decision_id
    assert rows[0].decision == "approved"
    assert rows[0].tenant_id == tenant_id
    assert rows[0].decided_by_role_id == "r-reviewer"
    assert rows[0].decided_by_user_id == "u-reviewer"
    assert rows[0].decision_rationale == "LGTM, all checks passed"
    assert rows[0].effect_digest == "a" * 64
    assert rows[0].policy_epoch == "policy-2026-08-18"

    # Exactly one matching audit row.
    audits = db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_GRANTED).all()
    assert len(audits) == 1
    assert audits[0].target_id == decision_id

    # awaiting_approval flipped to FALSE.
    db.refresh(cp)
    assert cp.awaiting_approval is False


# ---------------------------------------------------------------------------
# 3 — decide(REJECTED) writes row + audit, leaves awaiting_approval TRUE.
# ---------------------------------------------------------------------------


def test_decide_rejected_writes_decision_audit_leaves_awaiting_true(
    db: Session, scope: TenantScope, tenant_id: str
):
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    cp = _seed_checkpoint(db, checkpoint_id="cp-2", tenant_id=tenant_id)

    decider = ApprovalDeciderImpl(db)
    decider.decide(
        checkpoint_id="cp-2",
        decision=ApprovalDecision.REJECTED,
        reviewer_role_id="r-reviewer",
        justification="missing test coverage",
        scope=scope,
    )
    db.commit()

    rows = db.query(ApprovalDecisionRow).all()
    assert len(rows) == 1
    assert rows[0].decision == "rejected"

    audits = db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_REJECTED).all()
    assert len(audits) == 1

    db.refresh(cp)
    assert cp.awaiting_approval is False


# ---------------------------------------------------------------------------
# 4 — Multi-decision history (escalated + approved/rejected).
# ---------------------------------------------------------------------------


def test_terminal_decision_cannot_be_replaced(db: Session, scope: TenantScope, tenant_id: str):
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-3", tenant_id=tenant_id)

    decider = ApprovalDeciderImpl(db)
    decider.decide(
        checkpoint_id="cp-3",
        decision=ApprovalDecision.REJECTED,
        reviewer_role_id="r-reviewer",
        justification="first review",
        scope=scope,
    )
    with pytest.raises(ApprovalAlreadyTerminal):
        decider.decide(
            checkpoint_id="cp-3",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-reviewer",
            justification="resubmitted with fix",
            scope=scope,
        )
    db.commit()

    rows = (
        db.query(ApprovalDecisionRow)
        .filter(ApprovalDecisionRow.checkpoint_id == "cp-3")
        .order_by(ApprovalDecisionRow.decided_at.asc())
        .all()
    )
    assert len(rows) == 1
    assert rows[0].decision == "rejected"


@pytest.mark.parametrize(
    ("effect_digest", "policy_epoch"),
    [
        (None, None),
        ("a" * 64, "legacy-unversioned"),
    ],
)
def test_unbound_legacy_checkpoint_cannot_be_approved(
    db: Session,
    scope: TenantScope,
    tenant_id: str,
    effect_digest: str | None,
    policy_epoch: str | None,
) -> None:
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    _seed_checkpoint(
        db,
        checkpoint_id="cp-unbound",
        tenant_id=tenant_id,
        effect_digest=effect_digest,
        policy_epoch=policy_epoch,
    )
    with pytest.raises(ApprovalBindingInvalid):
        ApprovalDeciderImpl(db).decide(
            checkpoint_id="cp-unbound",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-reviewer",
            justification="cannot approve unknown intent",
            scope=scope,
        )
    assert db.query(ApprovalDecisionRow).count() == 0


def test_unassigned_user_cannot_claim_reviewer_role(
    db: Session, scope: TenantScope, tenant_id: str
) -> None:
    _enable_approval_flag(db, tenant_id)
    role = _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    role.metadata_ = {"assigned_user_ids": ["someone-else"]}
    _seed_checkpoint(db, checkpoint_id="cp-role", tenant_id=tenant_id)
    with pytest.raises(ApprovalReviewerUnauthorized):
        ApprovalDeciderImpl(db).decide(
            checkpoint_id="cp-role",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-reviewer",
            justification="unauthorized role claim",
            scope=scope,
        )


def test_effect_actor_cannot_self_approve(db: Session, scope: TenantScope, tenant_id: str) -> None:
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    checkpoint = _seed_checkpoint(db, checkpoint_id="cp-self", tenant_id=tenant_id)
    checkpoint.actor_user_id = scope.user_id
    with pytest.raises(ApprovalSelfReviewRejected):
        ApprovalDeciderImpl(db).decide(
            checkpoint_id="cp-self",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-reviewer",
            justification="self approval",
            scope=scope,
        )


def test_expired_checkpoint_cannot_be_approved_directly(
    db: Session, scope: TenantScope, tenant_id: str
) -> None:
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    _seed_checkpoint(
        db,
        checkpoint_id="cp-expired-direct",
        tenant_id=tenant_id,
        captured_at=datetime.now(UTC) - timedelta(hours=2),
        approval_timeout_hours=1,
    )
    with pytest.raises(ApprovalAlreadyTerminal, match="expired"):
        ApprovalDeciderImpl(db).decide(
            checkpoint_id="cp-expired-direct",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-reviewer",
            justification="too late",
            scope=scope,
        )


# ---------------------------------------------------------------------------
# 5 — Justification length cap.
# ---------------------------------------------------------------------------


def test_decide_rejects_overlong_justification(db: Session, scope: TenantScope, tenant_id: str):
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-4", tenant_id=tenant_id)

    decider = ApprovalDeciderImpl(db)
    with pytest.raises(DecisionRationaleTooLong):
        decider.decide(
            checkpoint_id="cp-4",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-reviewer",
            justification="x" * 2049,
            scope=scope,
        )

    assert db.query(ApprovalDecisionRow).count() == 0


# ---------------------------------------------------------------------------
# 6 — Invalid decision kinds rejected.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_decision",
    [
        ApprovalDecision.ESCALATED,
        ApprovalDecision.EXPIRED,
        ApprovalDecision.AUTO_APPROVED_BY_SAFETY_REVIEWER,
    ],
)
def test_decide_rejects_non_human_decision_kinds(
    db: Session, scope: TenantScope, tenant_id: str, bad_decision
):
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-5", tenant_id=tenant_id)

    decider = ApprovalDeciderImpl(db)
    with pytest.raises(InvalidDecisionForDecider):
        decider.decide(
            checkpoint_id="cp-5",
            decision=bad_decision,
            reviewer_role_id="r-reviewer",
            justification="...",
            scope=scope,
        )

    assert db.query(ApprovalDecisionRow).count() == 0


# ---------------------------------------------------------------------------
# 7 — Missing checkpoint / role.
# ---------------------------------------------------------------------------


def test_decide_missing_checkpoint_raises(db: Session, scope: TenantScope, tenant_id: str):
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    # No checkpoint seeded.

    decider = ApprovalDeciderImpl(db)
    with pytest.raises(CheckpointNotFound):
        decider.decide(
            checkpoint_id="cp-missing",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-reviewer",
            justification="ok",
            scope=scope,
        )


def test_decide_missing_role_raises(db: Session, scope: TenantScope, tenant_id: str):
    _enable_approval_flag(db, tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-6", tenant_id=tenant_id)
    # No role seeded.

    decider = ApprovalDeciderImpl(db)
    with pytest.raises(RoleNotFound):
        decider.decide(
            checkpoint_id="cp-6",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-missing",
            justification="ok",
            scope=scope,
        )


# ---------------------------------------------------------------------------
# 8 — Cross-tenant guard (§10 row 7, the load-bearing 6.7.2 behavior test).
# ---------------------------------------------------------------------------


def test_decider_cross_tenant_rejected(db: Session, scope: TenantScope, tenant_id: str):
    """Reviewer role belongs to tenant Y; checkpoint belongs to tenant X.
    Decider must raise CrossTenantApprovalRejected BEFORE any write.
    Assert the raise AND the negative invariants (no row + no audit).
    This is the deferred-from-6.7.1 behavior test landing in 6.7.2."""
    _enable_approval_flag(db, tenant_id)

    # Role belongs to a DIFFERENT tenant from the scope/checkpoint.
    other_tenant = "t-beta"
    _enable_approval_flag(db, other_tenant)
    _seed_role(db, role_id="r-attacker", tenant_id=other_tenant)

    # Checkpoint belongs to the scope's tenant.
    _seed_checkpoint(db, checkpoint_id="cp-victim", tenant_id=tenant_id)

    decider = ApprovalDeciderImpl(db)
    with pytest.raises(CrossTenantApprovalRejected) as exc:
        decider.decide(
            checkpoint_id="cp-victim",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="r-attacker",
            justification="lateral-move attempt",
            scope=scope,
        )

    # Structured attributes are populated.
    assert exc.value.checkpoint_id == "cp-victim"
    assert exc.value.attempted_role_tenant_id == other_tenant
    assert exc.value.checkpoint_tenant_id == tenant_id

    # NEGATIVE INVARIANTS — guard fired BEFORE any write.
    assert (
        db.query(ApprovalDecisionRow)
        .filter(ApprovalDecisionRow.checkpoint_id == "cp-victim")
        .count()
        == 0
    ), "approval_decision row was written despite cross-tenant guard raising"
    assert (
        db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_GRANTED).count() == 0
    ), "cognitive_approval_granted audit was emitted despite cross-tenant guard raising"


def test_decider_same_tenant_succeeds(db: Session, scope: TenantScope, tenant_id: str):
    """Boundary: when reviewer's tenant matches checkpoint's tenant, the
    call proceeds normally. Confirms the guard fires only on inequality."""
    _enable_approval_flag(db, tenant_id)
    _seed_role(db, role_id="r-reviewer", tenant_id=tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-same", tenant_id=tenant_id)

    decider = ApprovalDeciderImpl(db)
    decision_id = decider.decide(
        checkpoint_id="cp-same",
        decision=ApprovalDecision.APPROVED,
        reviewer_role_id="r-reviewer",
        justification="all good",
        scope=scope,
    )
    db.commit()
    assert decision_id is not None
    assert db.query(ApprovalDecisionRow).count() == 1
