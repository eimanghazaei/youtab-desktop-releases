"""Phase 6.4.2 — :class:`LoopRunner` budget enforcement.

* Step-count budget (:data:`MAX_LOOP_STEPS_PER_ITERATION`)
* Wall-clock budget (:data:`MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS`)

Both paths land as ``LoopIterationResult(decision=STALL)`` with the
matching ``cognitive_loop_iteration_stalled`` audit row; they NEVER
raise :class:`LoopLimitExceeded` at the API boundary.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import pytest

from app.cognitive.loop import limits
from app.cognitive.loop.models import (
    LoopContext,
    LoopIterationDecision,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.loop.runner import LoopRunner
from app.cognitive.protocols.tenant_scope import TenantScope


class _AlwaysSucceed:
    def __init__(self, step: LoopStepName) -> None:
        self.step = step

    def execute(self, ctx: LoopContext, scope: TenantScope) -> LoopStepResult:
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=self.step,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="ok",
            started_at=ctx.started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={},
        )


class _AlwaysSkip(_AlwaysSucceed):
    """ACT declares that this iteration has no external effect."""

    def execute(self, ctx: LoopContext, scope: TenantScope) -> LoopStepResult:
        result = super().execute(ctx, scope)
        return result.model_copy(update={"status": LoopStepStatus.SKIPPED})


class _FakeSession:
    def __init__(self) -> None:
        self.added: list[Any] = []
        self.committed = False

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        self.committed = True

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def _make_ctx() -> LoopContext:
    return LoopContext(
        iteration_id="iter-budget-001",
        tenant_id="t-budget",
        goal_summary="budget test",
    )


def _all_succeed_runner() -> LoopRunner:
    return LoopRunner(
        prepare_context=_AlwaysSucceed(LoopStepName.PREPARE_CONTEXT),
        retrieve=_AlwaysSucceed(LoopStepName.RETRIEVE),
        reason=_AlwaysSucceed(LoopStepName.REASON),
        plan=_AlwaysSucceed(LoopStepName.PLAN),
        act=_AlwaysSkip(LoopStepName.ACT),
        observe=_AlwaysSucceed(LoopStepName.OBSERVE),
        update_memory=_AlwaysSucceed(LoopStepName.UPDATE_MEMORY),
        reflect=_AlwaysSucceed(LoopStepName.REFLECT),
        next_step=_AlwaysSucceed(LoopStepName.NEXT_STEP),
    )


# ---------------------------------------------------------------------------
# Step-count budget.
# ---------------------------------------------------------------------------


def test_step_count_budget_below_max_still_quarantines_untrusted_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Budget headroom cannot turn an untrusted no-effect claim into completion."""
    runner = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-budget", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(_make_ctx(), scope)
    assert result.decision == LoopIterationDecision.STALL
    assert result.step_results[-1].metadata["failure_reason"] == ("legacy_act_skipped_quarantined")


def test_step_count_budget_zero_max_stalls_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting MAX_LOOP_STEPS_PER_ITERATION=0 should stall before
    the first step runs."""
    monkeypatch.setattr("app.cognitive.loop.runner.MAX_LOOP_STEPS_PER_ITERATION", 0)
    runner = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-budget", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(_make_ctx(), scope)
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "loop_steps_per_iteration_exceeded"


def test_step_count_stall_emits_correct_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.cognitive.loop.runner.MAX_LOOP_STEPS_PER_ITERATION", 0)
    runner = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-budget", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        runner.iterate(_make_ctx(), scope)
    # getattr, not attribute access: the STALL paths now also add a
    # LoopCheckpointRow (the interrupt checkpoint), which has no `action`.
    stalls = [
        a for a in session.added if getattr(a, "action", None) == "cognitive_loop_iteration_stalled"
    ]
    assert len(stalls) == 1
    assert stalls[0].details["reason"] == "loop_steps_per_iteration_exceeded"
    assert stalls[0].details["exception_class"] == "LoopStepsPerIterationExceeded"


# ---------------------------------------------------------------------------
# Wall-clock budget.
# ---------------------------------------------------------------------------


def test_wall_clock_budget_zero_seconds_stalls_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS=0 stalls on
    the wall-clock check (step-count is still >0 so step-count
    check passes)."""
    monkeypatch.setattr("app.cognitive.loop.runner.MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS", 0)
    runner = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-budget", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(_make_ctx(), scope)
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "loop_wall_clock_exceeded"


def test_wall_clock_stall_emits_correct_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.cognitive.loop.runner.MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS", 0)
    runner = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-budget", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        runner.iterate(_make_ctx(), scope)
    # getattr, not attribute access: the STALL paths now also add a
    # LoopCheckpointRow (the interrupt checkpoint), which has no `action`.
    stalls = [
        a for a in session.added if getattr(a, "action", None) == "cognitive_loop_iteration_stalled"
    ]
    assert len(stalls) == 1
    assert stalls[0].details["reason"] == "loop_wall_clock_exceeded"
    assert stalls[0].details["exception_class"] == "LoopWallClockExceeded"


# ---------------------------------------------------------------------------
# Missing interceptor surfaces as STALL (not crash).
# ---------------------------------------------------------------------------


def test_missing_interceptor_stalls_with_step_interceptor_missing() -> None:
    """If an interceptor slot is None (caller bug), we stall
    cleanly with reason=step_interceptor_missing rather than
    crashing inside the driver."""
    runner = LoopRunner()  # all slots None
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-budget", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(_make_ctx(), scope)
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "step_interceptor_missing"


def test_default_constants_match_design_doc() -> None:
    """Sanity — the runner imports the same constants documented in
    PHASE_06_4_DESIGN.md §5."""
    assert limits.MAX_LOOP_STEPS_PER_ITERATION == 20
    assert limits.MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS == 300
