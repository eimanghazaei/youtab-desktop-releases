"""A bounded iteration must be resumable, not lost. Real PostgreSQL.

``MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS`` documents itself as "on exceed it
captures a checkpoint + raises". It captured nothing. An iteration that got
through eight steps and hit the limit on the ninth emitted one audit row and
threw the eight away, and ``resume_from_checkpoint`` — which read
``completed_steps`` and then ignored it — would have re-run all nine anyway.

These tests are their own positive control: on ``main`` every assertion about
a persisted ``loop_checkpoint`` row fails, because no row is written on any
STALL path. ``test_resume_does_not_re_execute_completed_steps`` fails there
too, on the interceptor call counts.

The limit itself is untouched. Whether the loop should be bounded at all is a
different question from whether hitting a bound should destroy the work.

Reconciliation with ADR-0056 (Legacy Executor Success Quarantine)
-----------------------------------------------------------------
ADR-0056 landed after this durability work was first written. It makes the
legacy runner refuse to promote any legacy ``ACT`` success claim to
SUCCEEDED — a legacy interceptor cannot prove a real external effect, so the
aggregation boundary converts every ACT ``succeeded/skipped/pending/running``
to FAILED, and a legacy iteration therefore cannot COMPLETE past ACT until a
canonical WP-11 admission + separately authorized dispatch/verifier producer
is integrated. The canonical *completion* path is the goal-profile verified
runtime (``app/agents`` ``drive_verified_goal``), proven in
``tests/agents/test_verified_runtime_integration.py`` and the PG capstone
suite — not this legacy loop.

The durability guarantees this file proves are orthogonal to whether the loop
completes: a checkpoint captures exactly the steps that finished, a resume
skips them and retries only the interrupted step, and a non-interrupting
terminal writes no interrupt checkpoint. So these tests exercise that
machinery at ADR-0056's *reachable* interruption boundaries — the ACT
quarantine (deepest a legacy run can get) and the approval/ESCALATE hand-off —
never by forging a legacy ACT success. Neither invariant is weakened: the
quarantine still fires (asserted here as the rejected-legacy path) and the
resume machinery still loses no work.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest
import sqlalchemy as sa
from app.cognitive.loop._checkpoint import load_latest_checkpoint
from app.cognitive.loop._driver import recover_goal_summary
from app.cognitive.loop.models import (
    ALL_LOOP_STEPS,
    LoopContext,
    LoopIterationDecision,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.loop.runner import LoopRunner
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_loop_models import LoopCheckpointRow
from app.db.database import SessionLocal, engine
from app.memory.models import MemoryAudit

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="CI runs the loop interrupt-checkpoint proofs on PostgreSQL",
)


class _CountingStep:
    """A step interceptor that records how many times it was executed."""

    def __init__(self, step: LoopStepName, status: LoopStepStatus) -> None:
        self.step = step
        self.status = status
        self.calls = 0

    def execute(self, ctx: LoopContext, _scope: TenantScope) -> LoopStepResult:
        self.calls += 1
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=self.step,
            status=self.status,
            output_summary=f"{self.step.value}:{self.status.value}",
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )


def _runner(**overrides: LoopStepStatus) -> tuple[LoopRunner, dict]:
    steps = {
        step: _CountingStep(step, overrides.get(step.value, LoopStepStatus.SUCCEEDED))
        for step in ALL_LOOP_STEPS
    }
    return LoopRunner(**{step.value: impl for step, impl in steps.items()}), steps


@pytest.fixture()
def tenant(request) -> str:
    tenant_id = f"t-interrupt-{uuid.uuid4().hex[:10]}"

    def _cleanup() -> None:
        with SessionLocal() as db:
            db.execute(sa.delete(LoopCheckpointRow).where(LoopCheckpointRow.tenant_id == tenant_id))
            db.execute(sa.delete(MemoryAudit).where(MemoryAudit.tenant_id == tenant_id))
            db.commit()

    request.addfinalizer(_cleanup)
    return tenant_id


def _ctx(tenant_id: str, *, goal: str) -> LoopContext:
    return LoopContext(
        iteration_id=f"iter-{uuid.uuid4().hex[:16]}",
        tenant_id=tenant_id,
        goal_summary=goal,
    )


def _checkpoints(tenant_id: str, iteration_id: str) -> list[LoopCheckpointRow]:
    with SessionLocal() as db:
        return (
            db.query(LoopCheckpointRow)
            .filter(
                LoopCheckpointRow.tenant_id == tenant_id,
                LoopCheckpointRow.iteration_id == iteration_id,
            )
            .order_by(LoopCheckpointRow.captured_at.asc())
            .all()
        )


# ---------------------------------------------------------------------------
# The stall paths now leave a resume point behind.
# ---------------------------------------------------------------------------


def test_wall_clock_stall_writes_a_committed_resumable_checkpoint(
    tenant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bug in one test: the limit fires, and the work is still there.

    Committed in its own session, so it is on disk the moment the runner
    decides to stop — not at the exit commit an interruption would prevent.
    """
    monkeypatch.setattr("app.cognitive.loop.runner.MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS", 0)
    runner, _ = _runner()
    ctx = _ctx(tenant, goal="ship the durable core")
    result = runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))

    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "loop_wall_clock_exceeded"

    rows = _checkpoints(tenant, ctx.iteration_id)
    assert len(rows) == 1, "the stall must leave exactly one resume point"
    assert rows[0].current_step == LoopStepName.PREPARE_CONTEXT.value
    assert rows[0].captured_at is not None


def test_the_interrupt_checkpoint_is_not_an_approval_request(
    tenant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``awaiting_approval`` must be False: nobody has anything to approve.

    The Phase 6.7 approval queue polls ``awaiting_approval = TRUE``. A stall
    checkpoint landing there would put rows in front of an operator that no
    decision can clear.
    """
    monkeypatch.setattr("app.cognitive.loop.runner.MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS", 0)
    runner, _ = _runner()
    ctx = _ctx(tenant, goal="not an approval")
    runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))

    row = _checkpoints(tenant, ctx.iteration_id)[0]
    assert row.awaiting_approval is False
    assert row.approval_timeout_hours is None

    with SessionLocal() as db:
        pending = (
            db.query(LoopCheckpointRow)
            .filter(
                LoopCheckpointRow.tenant_id == tenant,
                LoopCheckpointRow.awaiting_approval.is_(True),
            )
            .count()
        )
    assert pending == 0


def test_a_late_stall_records_every_step_that_had_finished(tenant) -> None:
    """Every step that finished before the interruption is recorded as done.

    ADR-0056 makes the deepest a legacy iteration can reach the ACT quarantine:
    the four steps before ACT run and finish, then the ACT success claim is
    converted to FAILED (a legacy executor cannot prove a real effect) and the
    iteration stalls there. The checkpoint records exactly the four completed
    steps; ACT is not among them — a resume must retry the thing that could not
    be trusted, not step past it. The steps after ACT never ran.
    """
    act_index = ALL_LOOP_STEPS.index(LoopStepName.ACT)
    pre_act = ALL_LOOP_STEPS[:act_index]
    post_act = ALL_LOOP_STEPS[act_index + 1 :]

    runner, steps = _runner()  # every step claims SUCCEEDED; ACT is quarantined
    ctx = _ctx(tenant, goal="as far as the quarantine allows")
    result = runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))

    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "step_failed"

    rows = _checkpoints(tenant, ctx.iteration_id)
    assert len(rows) == 1, "the interruption leaves exactly one resume point"
    row = rows[0]
    assert row.current_step == LoopStepName.ACT.value
    assert row.completed_steps == [s.value for s in pre_act]
    assert (
        LoopStepName.ACT.value not in row.completed_steps
    ), "the quarantined step is not completed — a resume must retry it"

    # Each step before ACT ran exactly once; ACT ran once and was quarantined;
    # nothing past ACT ran, because the stall short-circuits the iteration.
    for step in pre_act:
        assert steps[step].calls == 1
    assert steps[LoopStepName.ACT].calls == 1
    for step in post_act:
        assert steps[step].calls == 0


def test_step_count_and_missing_interceptor_stalls_also_checkpoint(
    tenant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.cognitive.loop.runner.MAX_LOOP_STEPS_PER_ITERATION", 0)
    runner, _ = _runner()
    ctx = _ctx(tenant, goal="step count")
    assert (
        runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1")).summary
        == "loop_steps_per_iteration_exceeded"
    )
    assert len(_checkpoints(tenant, ctx.iteration_id)) == 1

    monkeypatch.undo()
    bare = LoopRunner()  # every interceptor slot None
    ctx2 = _ctx(tenant, goal="missing interceptor")
    assert (
        bare.iterate(ctx2, TenantScope(tenant_id=tenant, user_id="u1")).summary
        == "step_interceptor_missing"
    )
    assert len(_checkpoints(tenant, ctx2.iteration_id)) == 1


def test_a_legacy_act_success_is_quarantined_and_stays_resumable(tenant) -> None:
    """The rejected-legacy path: a legacy ACT success never becomes COMPLETE.

    ADR-0056 ND-04, proven here in the durability context: an injected ACT
    ``succeeded`` cannot authorize a clean completion. The runner converts it
    to FAILED at the aggregation boundary and stalls — and the durability
    machinery leaves exactly one resumable checkpoint behind, tagged with the
    quarantine reason. No fabricated success, no lost work.
    """
    runner, _ = _runner()  # ACT claims SUCCEEDED, like a legacy executor would
    ctx = _ctx(tenant, goal="a legacy success claim")
    result = runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))

    assert result.decision == LoopIterationDecision.STALL
    assert result.decision != LoopIterationDecision.COMPLETE
    assert result.summary == "step_failed"

    rows = _checkpoints(tenant, ctx.iteration_id)
    assert len(rows) == 1
    row = rows[0]
    assert row.current_step == LoopStepName.ACT.value
    assert row.awaiting_approval is False
    # The runner-side quarantine records why ACT could not be trusted.
    act_result = next(r for r in result.step_results if r.step == LoopStepName.ACT)
    assert act_result.status == LoopStepStatus.FAILED
    assert act_result.metadata.get("failure_reason") == "legacy_act_success_quarantined"


def test_a_non_interrupting_terminal_writes_no_interrupt_checkpoint(tenant) -> None:
    """No interrupt checkpoint for a terminal that is not an interruption.

    An interrupt checkpoint exists to record a resume point. A step that hands
    the iteration to the approval queue (ESCALATE) is not an interruption — the
    approval path owns that state — so the runner writes no interrupt-checkpoint
    row. This is the reachable form of "a terminal with nothing to resume from
    leaves no resume point": under ADR-0056 the legacy runner cannot COMPLETE,
    but it can still reach a clean non-STALL terminal that scatters no
    interrupt rows.
    """
    runner, _ = _runner(act=LoopStepStatus.AWAITING_APPROVAL)
    ctx = _ctx(tenant, goal="escalate, do not interrupt")
    result = runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))

    assert result.decision == LoopIterationDecision.ESCALATE
    assert _checkpoints(tenant, ctx.iteration_id) == []


# ---------------------------------------------------------------------------
# The goal survives, without a column for it.
# ---------------------------------------------------------------------------


def test_the_goal_is_durable_before_the_iteration_returns(tenant) -> None:
    """``iteration_started`` commits, so the goal outlives the iteration.

    Read back from a *separate* session while a fresh one would still see
    nothing if the row were sitting uncommitted in the runner's session.
    """
    runner, _ = _runner(reason=LoopStepStatus.FAILED)
    ctx = _ctx(tenant, goal="recover me exactly")
    runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))

    assert (
        recover_goal_summary(tenant_id=tenant, actor="u1", iteration_id=ctx.iteration_id)
        == "recover me exactly"
    )


def test_another_tenant_cannot_recover_the_goal(tenant) -> None:
    runner, _ = _runner()
    ctx = _ctx(tenant, goal="private objective")
    runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))
    assert (
        recover_goal_summary(
            tenant_id=f"{tenant}-attacker", actor="u1", iteration_id=ctx.iteration_id
        )
        is None
    )


def test_another_user_in_the_same_tenant_cannot_recover_the_goal(tenant) -> None:
    """Tenant is not isolation. The shared public tenant holds every public
    user, so a resume must match the owner (``actor``), not just the tenant.
    User u1 owns the goal; u2 — same tenant, guessing the iteration_id —
    recovers nothing, while u1 still recovers it exactly.
    """
    runner, _ = _runner(reason=LoopStepStatus.FAILED)
    ctx = _ctx(tenant, goal="u1 private objective")
    runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))
    # u2 in the SAME tenant, knowing the iteration_id, gets nothing.
    assert recover_goal_summary(tenant_id=tenant, actor="u2", iteration_id=ctx.iteration_id) is None
    # The owner still recovers their own goal.
    assert (
        recover_goal_summary(tenant_id=tenant, actor="u1", iteration_id=ctx.iteration_id)
        == "u1 private objective"
    )


# ---------------------------------------------------------------------------
# Resume is a continuation, not a restart.
# ---------------------------------------------------------------------------


def test_resume_does_not_re_execute_completed_steps(tenant) -> None:
    """The heart of it: a resumed iteration skips work already done and makes
    forward progress rather than restarting.

    Attempt 1 fails transiently on REASON and stalls with PREPARE_CONTEXT and
    RETRIEVE recorded as done. The retry heals REASON. The resume must skip the
    two completed steps (exactly once across both attempts), retry REASON, and
    advance — reaching strictly further than it stopped before. Here it advances
    through PLAN and stalls at the ACT quarantine (ADR-0056: a legacy iteration
    cannot COMPLETE past ACT; the canonical completion path is the goal-profile
    verified runtime). Before this durability work the resumed iteration re-ran
    all the completed steps, so an interrupted iteration burned the same budget
    again and could never move forward.
    """
    runner, steps = _runner(reason=LoopStepStatus.FAILED)
    scope = TenantScope(tenant_id=tenant, user_id="u1")
    ctx = _ctx(tenant, goal="finish what you started")

    first = runner.iterate(ctx, scope)
    assert first.decision == LoopIterationDecision.STALL
    assert first.summary == "step_failed"
    # PREPARE_CONTEXT + RETRIEVE finished; REASON ran and failed; nothing past it ran.
    assert steps[LoopStepName.PREPARE_CONTEXT].calls == 1
    assert steps[LoopStepName.RETRIEVE].calls == 1
    assert steps[LoopStepName.REASON].calls == 1
    for later in (LoopStepName.PLAN, LoopStepName.ACT, LoopStepName.OBSERVE):
        assert steps[later].calls == 0
    first_row = load_latest_checkpoint(tenant_id=tenant, iteration_id=ctx.iteration_id)
    assert first_row.current_step == LoopStepName.REASON.value

    # The transient failure clears, as a real one would on retry.
    steps[LoopStepName.REASON].status = LoopStepStatus.SUCCEEDED
    resumed = runner.resume_iteration(iteration_id=ctx.iteration_id, scope=scope)

    # Forward progress: the resume advances from the REASON stall to the ACT
    # quarantine — further than attempt 1 reached — without completing (legacy
    # COMPLETE is unreachable under ADR-0056).
    assert resumed.decision == LoopIterationDecision.STALL
    resumed_row = load_latest_checkpoint(tenant_id=tenant, iteration_id=ctx.iteration_id)
    assert resumed_row.current_step == LoopStepName.ACT.value

    # The two steps completed in attempt 1 were skipped, not re-executed.
    assert steps[LoopStepName.PREPARE_CONTEXT].calls == 1, "PREPARE_CONTEXT re-executed"
    assert steps[LoopStepName.RETRIEVE].calls == 1, "RETRIEVE re-executed"
    # REASON was retried once; PLAN and ACT ran for the first time on the resume.
    assert steps[LoopStepName.REASON].calls == 2
    assert steps[LoopStepName.PLAN].calls == 1
    assert steps[LoopStepName.ACT].calls == 1

    by_step = {r.step: r for r in resumed.step_results}
    for skipped in (LoopStepName.PREPARE_CONTEXT, LoopStepName.RETRIEVE):
        assert by_step[skipped].status == LoopStepStatus.SKIPPED
        assert by_step[skipped].output_summary == "resumed_from_checkpoint"
    assert by_step[LoopStepName.REASON].status == LoopStepStatus.SUCCEEDED
    assert by_step[LoopStepName.PLAN].status == LoopStepStatus.SUCCEEDED
    assert by_step[LoopStepName.ACT].status == LoopStepStatus.FAILED


def test_resuming_twice_never_re_executes_a_completed_step(tenant) -> None:
    """Replay idempotency: repeated resumes never redo completed work.

    A crash-recovery worker may resume the same iteration more than once (its
    own retry crashed, a duplicate message was delivered). Each resume re-reads
    the newest checkpoint and skips the completed prefix, so PREPARE_CONTEXT and
    RETRIEVE run exactly once no matter how many times the still-failing REASON
    is retried. Only the not-yet-completed step is ever re-executed.
    """
    runner, steps = _runner(reason=LoopStepStatus.FAILED)
    scope = TenantScope(tenant_id=tenant, user_id="u1")
    ctx = _ctx(tenant, goal="deliver once, resume many")

    assert runner.iterate(ctx, scope).decision == LoopIterationDecision.STALL
    for _ in range(2):
        again = runner.resume_iteration(iteration_id=ctx.iteration_id, scope=scope)
        assert again.decision == LoopIterationDecision.STALL
        row = load_latest_checkpoint(tenant_id=tenant, iteration_id=ctx.iteration_id)
        assert row.current_step == LoopStepName.REASON.value
        assert row.completed_steps == [
            LoopStepName.PREPARE_CONTEXT.value,
            LoopStepName.RETRIEVE.value,
        ]

    # Completed once, across the initial attempt and both resumes.
    assert steps[LoopStepName.PREPARE_CONTEXT].calls == 1
    assert steps[LoopStepName.RETRIEVE].calls == 1
    # The uncompleted step is the only one retried: initial + two resumes.
    assert steps[LoopStepName.REASON].calls == 3


def test_resume_carries_the_recovered_goal_and_says_it_resumed(tenant) -> None:
    runner, _ = _runner(reason=LoopStepStatus.FAILED)
    scope = TenantScope(tenant_id=tenant, user_id="u1")
    ctx = _ctx(tenant, goal="the original objective")
    runner.iterate(ctx, scope)

    row = load_latest_checkpoint(tenant_id=tenant, iteration_id=ctx.iteration_id)
    assert row is not None

    runner.resume_iteration(iteration_id=ctx.iteration_id, scope=scope)
    # The resumed attempt emits its own iteration_started row, whose goal
    # carries both the checkpoint reference and the recovered objective.
    with SessionLocal() as db:
        goals = [
            r.details["goal_summary"]
            for r in db.query(MemoryAudit)
            .filter(
                MemoryAudit.tenant_id == tenant,
                MemoryAudit.target_id == ctx.iteration_id,
                MemoryAudit.action == "cognitive_loop_iteration_started",
            )
            .order_by(MemoryAudit.occurred_at.asc())
            .all()
        ]
    assert goals[0] == "the original objective"
    assert len(goals) == 2
    assert goals[1].startswith(f"resumed_from_checkpoint:{row.checkpoint_id}")
    assert goals[1].endswith("the original objective")


def test_resume_of_an_unknown_iteration_says_so_rather_than_restarting(
    tenant,
) -> None:
    runner, steps = _runner()
    result = runner.resume_iteration(
        iteration_id="iter-never-existed",
        scope=TenantScope(tenant_id=tenant, user_id="u1"),
    )
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "no_checkpoint_to_resume"
    assert all(impl.calls == 0 for impl in steps.values()), "nothing may run"


def test_resume_refuses_another_tenants_checkpoint(tenant) -> None:
    runner, steps = _runner(reason=LoopStepStatus.FAILED)
    ctx = _ctx(tenant, goal="mine")
    runner.iterate(ctx, TenantScope(tenant_id=tenant, user_id="u1"))
    for impl in steps.values():
        impl.calls = 0

    # Same iteration_id, different tenant: the tenant-scoped lookup must not
    # find the row at all, so there is nothing to resume from.
    result = runner.resume_iteration(
        iteration_id=ctx.iteration_id,
        scope=TenantScope(tenant_id=f"{tenant}-attacker", user_id="u1"),
    )
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "no_checkpoint_to_resume"
    assert all(impl.calls == 0 for impl in steps.values())
