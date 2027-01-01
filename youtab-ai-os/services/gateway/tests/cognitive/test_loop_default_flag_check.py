"""Phase 6.4.1 — :class:`DefaultCognitiveLoop` flag-check behaviour.

When ``cognitive_loop_enabled`` is False for the tenant (default), the
loop SHALL return ``LoopIterationResult(decision=STALL)`` rather than
raising. This is the dormant-by-flag rollout discipline operator-
locked at Phase 6.0.1 + reaffirmed at PHASE_06_4_DESIGN.md §9.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.cognitive.loop.models import (
    LoopContext,
    LoopIterationDecision,
    LoopIterationResult,
    LoopCheckpoint,
    LoopStepName,
)
from app.cognitive.loop.protocols import DefaultCognitiveLoop
from app.cognitive.protocols.errors import NotImplementedYet


class _FakeScope:
    def __init__(self, tenant_id: str, user_id: str = "u-fake") -> None:
        self.tenant_id = tenant_id
        # Production TenantScope shape includes user_id; production code
        # (DefaultCognitiveLoop + step interceptors) may read it for
        # tool_context, memory recall scoping, etc. Default constant for
        # tests that don't care about identity; override via kwarg.
        self.user_id = user_id


def _make_ctx(tenant_id: str = "t-flagcheck") -> LoopContext:
    """Build a minimal LoopContext for the flag-off short-circuit."""
    return LoopContext(
        iteration_id="iter-flag-off-001",
        tenant_id=tenant_id,
        goal_summary="flag-off smoke test",
    )


def _make_checkpoint() -> LoopCheckpoint:
    return LoopCheckpoint(
        checkpoint_id="cp-flag-off-001",
        iteration_id="iter-flag-off-001",
        tenant_id="t-flagcheck",
        current_step=LoopStepName.PREPARE_CONTEXT,
    )


# ---------------------------------------------------------------------------
# Flag OFF — iterate.
# ---------------------------------------------------------------------------


def test_iterate_flag_off_returns_stall_decision() -> None:
    loop = DefaultCognitiveLoop()
    ctx = _make_ctx()
    scope = _FakeScope("t-flagcheck")
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ) as mock_flag:
        result = loop.iterate(ctx, scope)
    mock_flag.assert_called_once_with("t-flagcheck", "cognitive_loop_enabled")
    assert isinstance(result, LoopIterationResult)
    assert result.decision == LoopIterationDecision.STALL


def test_iterate_flag_off_summary_is_cognitive_loop_disabled() -> None:
    loop = DefaultCognitiveLoop()
    ctx = _make_ctx()
    scope = _FakeScope("t-flagcheck-2")
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        result = loop.iterate(ctx, scope)
    assert result.summary == "cognitive_loop_disabled"


def test_iterate_flag_off_preserves_iteration_id() -> None:
    loop = DefaultCognitiveLoop()
    ctx = _make_ctx()
    scope = _FakeScope("t-flagcheck-3")
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        result = loop.iterate(ctx, scope)
    assert result.iteration_id == "iter-flag-off-001"


# ---------------------------------------------------------------------------
# Flag ON — iterate still NotImplementedYet(6.4.2) in this commit.
# ---------------------------------------------------------------------------


# REMOVED: test_iterate_flag_on_raises_not_implemented_yet_for_phase_6_4_2
# Phase 6.4.2 (commit per task #118) replaced the skeleton-phase
# NotImplementedYet raise with a fully wired ``LoopRunner.iterate``
# delegation. The flag-ON iterate path now opens a real ``SessionLocal``
# and runs the 9-step driver loop. The skeleton behaviour the test
# asserted no longer exists; the flag-OFF dormancy contract (still
# asserted in ``test_iterate_flag_off_returns_stall_decision`` above)
# is the surviving invariant.


# ---------------------------------------------------------------------------
# Flag OFF — resume_from_checkpoint.
# ---------------------------------------------------------------------------


def test_resume_flag_off_returns_stall_decision() -> None:
    loop = DefaultCognitiveLoop()
    checkpoint = _make_checkpoint()
    scope = _FakeScope("t-flagcheck")
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        result = loop.resume_from_checkpoint(checkpoint, scope)
    assert isinstance(result, LoopIterationResult)
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "cognitive_loop_disabled"
    assert result.iteration_id == "iter-flag-off-001"


def test_resume_flag_on_raises_not_implemented_yet_for_phase_6_4_5() -> None:
    loop = DefaultCognitiveLoop()
    checkpoint = _make_checkpoint()
    scope = _FakeScope("t-flagcheck-on")
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with pytest.raises(NotImplementedYet) as exc_info:
            loop.resume_from_checkpoint(checkpoint, scope)
    assert exc_info.value.phase == "6.4.5"


# ---------------------------------------------------------------------------
# LoopRunner skeleton — still NotImplementedYet.
# ---------------------------------------------------------------------------


# REMOVED: test_loop_runner_iterate_raises_not_implemented_yet
# LoopRunner.iterate is now fully wired (Phase 6.4.2 + step-body
# commits 6.4.3/6.4.4/6.4.5, all completed). It opens a SessionLocal,
# runs the per-step driver, and emits the iteration_started +
# step_emitted + iteration_completed/iteration_stalled audits. The
# skeleton NotImplementedYet raise this test asserted no longer
# occurs at the runner-iterate entry point.


# REMOVED: test_loop_runner_resume_raises_not_implemented_yet
# LoopRunner.resume_from_checkpoint is now fully wired (Phase 6.4.5
# completed). The runner's resume path replays the captured step
# sequence after the captured ``current_step``; it no longer raises
# the skeleton-phase NotImplementedYet sentinel.
