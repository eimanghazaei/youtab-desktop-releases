"""WP-11 — the VERIFY→CONTINUE lifecycle on real PostgreSQL.

A CONTINUE means every step SUCCEEDED but VERIFY withheld completion (no proven
PASS backing an applied effect). It must be durable, resumable and observable, and
a crash after the checkpoint must never re-apply the already-durable ACT effect.

Reuses the real bridge/admission harness from
``tests/cognitive/test_wp11_iterate_matrix_pg`` (a real dispatched effect on real
PostgreSQL), so these are genuine end-to-end runner tests, not stubs.
"""

from __future__ import annotations

import os

import pytest

if os.getenv("CI") != "true":  # pragma: no cover
    pytest.skip("real-PostgreSQL WP-11 suite runs under CI=true", allow_module_level=True)

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_LOOP_ITERATION_CONTINUED,
)
from app.cognitive.loop._checkpoint import load_latest_checkpoint
from app.cognitive.loop.models import (
    LoopIterationDecision,
    LoopStepName,
    LoopStepStatus,
)
from app.memory.models import MemoryAudit
from sqlalchemy import select

# Reuse the real effect/admission harness + fixtures.
from tests.cognitive.test_wp11_iterate_matrix_pg import (  # noqa: F401  # noqa: E402
    _PASS_SIGNAL,
    TENANT_ID,
    _ActStep,
    _admit,
    _ctx,
    _MarkerVerifyStep,
    _runner,
    _scope,
    session_local,
)

_FAIL_MARKER = {"required": True, "verdict": "fail", "may_complete": False}


def _continued_audits(session_local, iteration_id):  # noqa: F811
    with session_local() as db:
        return (
            db.execute(
                select(MemoryAudit).where(
                    MemoryAudit.tenant_id == TENANT_ID,
                    MemoryAudit.action == COGNITIVE_LOOP_ITERATION_CONTINUED,
                    MemoryAudit.target_id == iteration_id,
                )
            )
            .scalars()
            .all()
        )


def test_continue_writes_resumable_checkpoint_and_audit(session_local):  # noqa: F811
    _admit(session_local)
    counter: list = []
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-continue")
    runner = _runner(
        session_local,
        _ActStep(session_local, counter=counter),
        verify_step=_MarkerVerifyStep(_FAIL_MARKER),
    )
    outcome = runner.iterate(ctx, _scope())

    # Governed CONTINUE — not COMPLETE, not a silent stall.
    assert outcome.decision == LoopIterationDecision.CONTINUE
    assert outcome.summary.startswith("verify_gate:")
    # The effect was applied exactly once (ACT was trusted-admitted).
    assert sum(counter) == 1

    # A resumable checkpoint exists at current_step='verify', with ACT preserved as
    # done (so a resume never re-applies the effect) and VERIFY NOT done (re-run).
    cp = load_latest_checkpoint(
        tenant_id=TENANT_ID, iteration_id="iter-continue", session_factory=session_local
    )
    assert cp is not None
    assert cp.current_step == "verify"
    assert "act" in cp.completed_steps
    assert "verify" not in cp.completed_steps
    assert cp.awaiting_approval is False

    # An append-only continued audit records the reason + bound checkpoint identity.
    audits = _continued_audits(session_local, "iter-continue")
    assert len(audits) == 1
    details = audits[0].details
    assert details["checkpoint_id"] == cp.checkpoint_id
    assert details["reason"].startswith("verify_gate:")
    assert details["resumable"] is True
    assert details["verify_verdict"] == "fail"


def test_continue_resume_does_not_reapply_effect(session_local):  # noqa: F811
    """Crash-safety: resuming from the CONTINUE checkpoint skips ACT, so the
    already-durable effect is never repeated; VERIFY re-runs idempotently."""
    _admit(session_local)
    counter: list = []
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-continue-resume")
    runner = _runner(
        session_local,
        _ActStep(session_local, counter=counter),
        verify_step=_MarkerVerifyStep(_FAIL_MARKER),
    )
    runner.iterate(ctx, _scope())
    assert sum(counter) == 1

    cp = load_latest_checkpoint(
        tenant_id=TENANT_ID, iteration_id="iter-continue-resume", session_factory=session_local
    )
    completed = tuple(LoopStepName(s) for s in cp.completed_steps)

    # Resume the same iteration: ACT is SKIPPED — the effect is NOT re-applied.
    resume_ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-continue-resume")
    outcome2 = runner.iterate(resume_ctx, _scope(), already_completed=completed)
    by_step = {r.step: r for r in outcome2.step_results}
    assert by_step[LoopStepName.ACT].status == LoopStepStatus.SKIPPED
    # Effect applied exactly once across the crash + resume — the crash-safety point.
    assert sum(counter) == 1
    # Fail-closed: a resume never manufactures completion. (It does not COMPLETE;
    # the exact non-completion decision — CONTINUE or a downstream STALL — is not
    # the property under test here.)
    assert outcome2.decision != LoopIterationDecision.COMPLETE


def test_continue_never_completes_but_stays_observable(session_local):  # noqa: F811
    """A CONTINUE is never converted to COMPLETE or an unobservable stall: the
    decision is CONTINUE and a continued audit is always emitted."""
    _admit(session_local)
    counter: list = []
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-continue-observable")
    runner = _runner(
        session_local,
        _ActStep(session_local, counter=counter),
        verify_step=_MarkerVerifyStep(
            {"required": True, "verdict": "uncertain", "may_complete": False}
        ),
    )
    outcome = runner.iterate(ctx, _scope())
    assert outcome.decision == LoopIterationDecision.CONTINUE
    assert outcome.decision != LoopIterationDecision.COMPLETE
    assert outcome.decision != LoopIterationDecision.STALL
    assert len(_continued_audits(session_local, "iter-continue-observable")) == 1
