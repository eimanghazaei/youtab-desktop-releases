"""Fail-closed tests for the legacy checkpoint resume boundary."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from app.cognitive.loop.models import LoopCheckpoint, LoopIterationDecision, LoopStepName
from app.cognitive.loop.runner import LoopRunner
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_loop_models import ApprovalDecisionRow, LoopCheckpointRow
from app.db.database import Base
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def session_factory():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        bind=engine,
        tables=[LoopCheckpointRow.__table__, ApprovalDecisionRow.__table__],
    )
    return sessionmaker(bind=engine, autoflush=False)


def _checkpoint(checkpoint_id: str = "cp-resume-001") -> LoopCheckpoint:
    return LoopCheckpoint(
        checkpoint_id=checkpoint_id,
        iteration_id="caller-controlled-iteration",
        tenant_id="caller-controlled-tenant",
        current_step=LoopStepName.ACT,
        awaiting_approval=True,
    )


def _seed(
    session_factory,
    *,
    tenant_id: str = "t-resume",
    actor_user_id: str | None = "u-actor",
    decision: str = "approved",
    decision_digest: str | None = None,
) -> None:
    digest = "a" * 64
    now = datetime.now(timezone.utc)
    with session_factory() as db:
        db.add(
            LoopCheckpointRow(
                checkpoint_id="cp-resume-001",
                iteration_id="persisted-iteration",
                tenant_id=tenant_id,
                current_step="act",
                completed_steps=[],
                awaiting_approval=False,
                captured_at=now,
                effect_digest=digest,
                policy_epoch="policy-v1",
                actor_user_id=actor_user_id,
            )
        )
        db.add(
            ApprovalDecisionRow(
                decision_id="decision-1",
                tenant_id=tenant_id,
                checkpoint_id="cp-resume-001",
                decided_at=now,
                decided_by_role_id="reviewer-role",
                decided_by_user_id="u-reviewer",
                decision=decision,
                effect_digest=decision_digest or digest,
                policy_epoch="policy-v1",
            )
        )
        db.commit()


def _scope(tenant_id: str = "t-resume") -> TenantScope:
    return TenantScope(tenant_id=tenant_id, user_id="u-reviewer")


def test_approved_legacy_checkpoint_is_verified_but_not_executed(session_factory) -> None:
    _seed(session_factory)
    runner = LoopRunner(session_factory=session_factory)
    with patch.object(runner, "iterate") as mock_iterate:
        result = runner.resume_from_checkpoint(_checkpoint(), _scope())
    mock_iterate.assert_not_called()
    assert result.iteration_id == "persisted-iteration"
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "legacy_checkpoint_resume_payload_unavailable"


def test_caller_created_or_cross_tenant_checkpoint_cannot_resume(session_factory) -> None:
    _seed(session_factory, tenant_id="t-victim")
    runner = LoopRunner(session_factory=session_factory)
    with patch.object(runner, "iterate") as mock_iterate:
        missing = runner.resume_from_checkpoint(_checkpoint("does-not-exist"), _scope())
        cross_tenant = runner.resume_from_checkpoint(_checkpoint(), _scope("t-attacker"))
    mock_iterate.assert_not_called()
    assert missing.summary == "checkpoint_resume_not_found_or_cross_tenant"
    assert cross_tenant.summary == "checkpoint_resume_not_found_or_cross_tenant"


@pytest.mark.parametrize(
    ("actor_user_id", "decision", "decision_digest"),
    [
        ("u-actor", "rejected", None),
        ("u-actor", "approved", "b" * 64),
    ],
)
def test_unproven_authority_never_executes(
    session_factory, actor_user_id, decision, decision_digest
) -> None:
    _seed(
        session_factory,
        actor_user_id=actor_user_id,
        decision=decision,
        decision_digest=decision_digest,
    )
    runner = LoopRunner(session_factory=session_factory)
    with patch.object(runner, "iterate") as mock_iterate:
        result = runner.resume_from_checkpoint(_checkpoint(), _scope())
    mock_iterate.assert_not_called()
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "checkpoint_resume_authority_refused"
