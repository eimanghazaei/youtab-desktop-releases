"""Phase 6.4.2 — :class:`LoopRunner.iterate` driver semantics.

Tests the 9-step composer with mocked step interceptors:

* quarantine path — reasoning steps succeed but untrusted ACT/SKIPPED stalls
* ESCALATE path — any step returns AWAITING_APPROVAL
* STALL path — any step returns FAILED
* Audit emission — 1 iteration-level start + N step-level transitions
  + 1 iteration-level exit
* DefaultCognitiveLoop flag-ON delegates to LoopRunner

Step interceptors are mocked via simple stand-in classes that return
pre-canned :class:`LoopStepResult` shapes. No DB connection is
required — :func:`app.db.database.SessionLocal` is patched to a
context-manager fake that records every ``db.add()`` call.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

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


# ---------------------------------------------------------------------------
# Test helpers — fake interceptors + fake session.
# ---------------------------------------------------------------------------


class _FakeInterceptor:
    """Stand-in step interceptor whose execute() returns a canned result."""

    def __init__(self, step: LoopStepName, status: LoopStepStatus) -> None:
        self.step = step
        self.status = status
        self.calls = 0

    def execute(self, ctx: LoopContext, scope: TenantScope) -> LoopStepResult:
        self.calls += 1
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=self.step,
            status=self.status,
            output_summary=f"{self.step.value}_done",
            started_at=ctx.started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={},
        )


class _FakeSession:
    """Captures every db.add() call. Mimics SessionLocal() context manager."""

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


def _make_ctx(tenant_id: str = "t-driver", goal: str = "drive test") -> LoopContext:
    return LoopContext(
        iteration_id="iter-driver-001",
        tenant_id=tenant_id,
        goal_summary=goal,
    )


def _all_succeed_runner() -> tuple[LoopRunner, dict[LoopStepName, _FakeInterceptor]]:
    """LoopRunner with successful reasoning and an explicit no-effect ACT."""
    fakes = {step: _FakeInterceptor(step, LoopStepStatus.SUCCEEDED) for step in ALL_LOOP_STEPS}
    fakes[LoopStepName.ACT].status = LoopStepStatus.SKIPPED
    runner = LoopRunner(
        prepare_context=fakes[LoopStepName.PREPARE_CONTEXT],
        retrieve=fakes[LoopStepName.RETRIEVE],
        reason=fakes[LoopStepName.REASON],
        plan=fakes[LoopStepName.PLAN],
        act=fakes[LoopStepName.ACT],
        observe=fakes[LoopStepName.OBSERVE],
        update_memory=fakes[LoopStepName.UPDATE_MEMORY],
        reflect=fakes[LoopStepName.REFLECT],
        next_step=fakes[LoopStepName.NEXT_STEP],
    )
    return runner, fakes


# ---------------------------------------------------------------------------
# 1. Legacy ACT quarantine.
# ---------------------------------------------------------------------------


def test_iterate_untrusted_act_skip_returns_stall() -> None:
    runner, _ = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    ctx = _make_ctx()
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(ctx, scope)
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "step_failed"
    assert len(result.step_results) == 5
    assert result.step_results[-1].metadata["failure_reason"] == ("legacy_act_skipped_quarantined")
    assert session.committed is True


def test_iterate_runs_each_interceptor_exactly_once() -> None:
    runner, fakes = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        runner.iterate(_make_ctx(), scope)
    for step, fake in fakes.items():
        expected = 1 if step in ALL_LOOP_STEPS[:5] else 0
        assert fake.calls == expected, f"{step.value} called {fake.calls} times"


def test_iterate_step_results_in_canonical_order() -> None:
    runner, _ = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(_make_ctx(), scope)
    actual_order = tuple(r.step for r in result.step_results)
    assert actual_order == ALL_LOOP_STEPS[:5]


# ---------------------------------------------------------------------------
# 2. Audit emission — counts + actions.
# ---------------------------------------------------------------------------


def test_iterate_quarantine_emits_start_five_step_pairs_and_stall() -> None:
    runner, _ = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        runner.iterate(_make_ctx(), scope)
    # getattr, not attribute access: the STALL path also adds a LoopCheckpointRow
    # (#352 interrupt checkpoint), which has no `action`.
    actions = [getattr(a, "action", None) for a in session.added]
    # 1 started + 10 step transitions (5 RUNNING + 5 final) + 1 stalled.
    assert actions.count("cognitive_loop_iteration_started") == 1
    assert actions.count("cognitive_loop_step_emitted") == 10
    assert actions.count("cognitive_loop_iteration_completed") == 0
    assert actions.count("cognitive_loop_iteration_stalled") == 1
    assert actions.count("cognitive_loop_iteration_escalated") == 0
    # 12 audit rows; the durable STALL checkpoint is the one non-audit row.
    audit_rows = [a for a in session.added if getattr(a, "action", None) is not None]
    assert len(audit_rows) == 12


def test_step_transition_audit_carries_iteration_step_status() -> None:
    runner, _ = _all_succeed_runner()
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        runner.iterate(_make_ctx(), scope)
    step_audits = [
        a for a in session.added if getattr(a, "action", None) == "cognitive_loop_step_emitted"
    ]
    statuses = {a.details["status"] for a in step_audits}
    step_names = {a.details["step_name"] for a in step_audits}
    assert statuses == {"running", "succeeded", "failed"}
    assert step_names == {s.value for s in ALL_LOOP_STEPS[:5]}


# ---------------------------------------------------------------------------
# 3. ESCALATE path — AWAITING_APPROVAL short-circuits.
# ---------------------------------------------------------------------------


def test_iterate_act_awaiting_approval_returns_escalate() -> None:
    runner, fakes = _all_succeed_runner()
    fakes[LoopStepName.ACT].status = LoopStepStatus.AWAITING_APPROVAL
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(_make_ctx(), scope)
    assert result.decision == LoopIterationDecision.ESCALATE
    assert result.summary == "step_awaiting_approval"
    # Steps after ACT (observe / update_memory / reflect / next_step) must
    # not have run.
    assert fakes[LoopStepName.OBSERVE].calls == 0
    assert fakes[LoopStepName.NEXT_STEP].calls == 0


def test_escalate_emits_iteration_escalated_audit() -> None:
    runner, fakes = _all_succeed_runner()
    fakes[LoopStepName.ACT].status = LoopStepStatus.AWAITING_APPROVAL
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        runner.iterate(_make_ctx(), scope)
    actions = [a.action for a in session.added]
    assert "cognitive_loop_iteration_escalated" in actions
    assert "cognitive_loop_iteration_completed" not in actions


# ---------------------------------------------------------------------------
# 4. STALL path — FAILED step.
# ---------------------------------------------------------------------------


def test_iterate_reason_failed_returns_stall() -> None:
    runner, fakes = _all_succeed_runner()
    fakes[LoopStepName.REASON].status = LoopStepStatus.FAILED
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(_make_ctx(), scope)
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "step_failed"
    # Steps after REASON must not have run.
    assert fakes[LoopStepName.PLAN].calls == 0


def test_stall_step_failed_emits_stalled_audit() -> None:
    runner, fakes = _all_succeed_runner()
    fakes[LoopStepName.RETRIEVE].status = LoopStepStatus.FAILED
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        runner.iterate(_make_ctx(), scope)
    # getattr, not attribute access: the STALL path now also adds a
    # LoopCheckpointRow (the interrupt checkpoint), which has no `action`.
    actions = [getattr(a, "action", None) for a in session.added]
    assert "cognitive_loop_iteration_stalled" in actions


# ---------------------------------------------------------------------------
# 5. Exception in step body becomes FAILED step result.
# ---------------------------------------------------------------------------


class _RaisingInterceptor:
    """Step interceptor whose execute() raises a non-NotImplementedYet."""

    def execute(self, ctx: LoopContext, scope: TenantScope) -> LoopStepResult:
        raise RuntimeError("simulated step crash")


def test_arbitrary_exception_becomes_failed_step_not_propagated() -> None:
    runner, fakes = _all_succeed_runner()
    runner._reason = _RaisingInterceptor()  # type: ignore[assignment]
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        result = runner.iterate(_make_ctx(), scope)
    assert result.decision == LoopIterationDecision.STALL
    # Reason should have a step result with FAILED + exception class in metadata.
    reason_result = next(r for r in result.step_results if r.step == LoopStepName.REASON)
    assert reason_result.status == LoopStepStatus.FAILED
    assert reason_result.metadata.get("exception_class") == "RuntimeError"


# ---------------------------------------------------------------------------
# 6. NotImplementedYet from step body PROPAGATES.
# ---------------------------------------------------------------------------


class _NotImplementedInterceptor:
    """Step interceptor that raises NotImplementedYet (6.4.3/4/5 stubs)."""

    def execute(self, ctx: LoopContext, scope: TenantScope) -> LoopStepResult:
        from app.cognitive.protocols.errors import NotImplementedYet

        raise NotImplementedYet("reason step body", phase="6.4.3")


def test_not_implemented_yet_propagates() -> None:
    from app.cognitive.protocols.errors import NotImplementedYet

    runner, _ = _all_succeed_runner()
    runner._reason = _NotImplementedInterceptor()  # type: ignore[assignment]
    session = _FakeSession()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    with patch("app.db.database.SessionLocal", return_value=session):
        with pytest.raises(NotImplementedYet) as exc_info:
            runner.iterate(_make_ctx(), scope)
    assert exc_info.value.phase == "6.4.3"


# ---------------------------------------------------------------------------
# 7. DefaultCognitiveLoop flag-ON delegates to LoopRunner.
# ---------------------------------------------------------------------------


def test_default_cognitive_loop_flag_on_delegates_to_loop_runner() -> None:
    from app.cognitive.loop.protocols import DefaultCognitiveLoop

    loop = DefaultCognitiveLoop()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    ctx = _make_ctx()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with patch(
            "app.cognitive.loop.runner.LoopRunner.iterate",
            return_value=MagicMock(decision=LoopIterationDecision.COMPLETE),
        ) as mock_iterate:
            result = loop.iterate(ctx, scope)
    mock_iterate.assert_called_once_with(ctx, scope)
    assert result.decision == LoopIterationDecision.COMPLETE


def test_default_cognitive_loop_flag_off_does_not_call_loop_runner() -> None:
    from app.cognitive.loop.protocols import DefaultCognitiveLoop

    loop = DefaultCognitiveLoop()
    scope = TenantScope(tenant_id="t-driver", user_id="u1")
    ctx = _make_ctx()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        with patch(
            "app.cognitive.loop.runner.LoopRunner.iterate",
        ) as mock_iterate:
            result = loop.iterate(ctx, scope)
    mock_iterate.assert_not_called()
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "cognitive_loop_disabled"
