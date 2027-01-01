"""Tests for ``app.cognitive.loop`` — 9-step cognitive-loop contract."""

from __future__ import annotations

import pytest
from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    phase_pointer_raises,
    scope_for_tenant,
)
from app.cognitive.loop import (
    ALL_LOOP_STEPS,
    CognitiveLoop,
    DefaultActStep,
    DefaultCognitiveLoop,
    DefaultNextStepStep,
    DefaultObserveStep,
    DefaultPlanStep,
    DefaultPrepareContextStep,
    DefaultReasonStep,
    DefaultReflectStep,
    DefaultRetrieveStep,
    DefaultUpdateMemoryStep,
    LoopCheckpoint,
    LoopContext,
    LoopIterationDecision,
    LoopStepName,
)
from app.cognitive.loop.protocols import all_default_step_interceptors

SCOPE = scope_for_tenant("tenant_a")


def _ctx() -> LoopContext:
    return LoopContext(
        iteration_id="iter_1",
        tenant_id="tenant_a",
        goal_summary="execute one cognitive iteration",
    )


# ---------------------------------------------------------------------------
# Protocol conformance — top-level + 9 step interceptors.
# ---------------------------------------------------------------------------


def test_cognitive_loop_conforms():
    assert_protocol_conforms(DefaultCognitiveLoop(), CognitiveLoop)


# ---------------------------------------------------------------------------
# Phase-pointer raises.
# ---------------------------------------------------------------------------


# REMOVED: test_loop_iterate_phase_pointer
# Pre-Phase-6.4.2 skeleton assertion (``DefaultCognitiveLoop.iterate``
# raises ``NotImplementedYet(phase="6.4")``). Phase 6.4.2 wired the
# flag-ON path through ``LoopRunner.iterate()``, which opens a real
# ``SessionLocal`` and writes ``memory_audit`` rows; the skeleton
# behaviour this test asserted no longer occurs. The flag-OFF
# dormancy contract is still covered by
# ``tests/cognitive/test_loop_default_flag_check.py``.


def test_loop_resume_phase_pointer():
    """Production ``DefaultCognitiveLoop.resume_from_checkpoint`` raises
    ``NotImplementedYet(phase="6.4.5")``. Test pins the sub-phase string
    verbatim so future hardcoded-sub-phase drifts surface immediately.

    Per Phase F candidate #15 (sub-phase string drift): the helper
    ``phase_pointer_raises`` is EXACT-MATCH, so any future amendment
    of the production phase string here would silently break this
    assertion. See ``docs/progress/PHASE_C_PR27_STALE_SKELETON_FULL_SCAN.md``
    for the cross-cognitive-test-suite scan that surfaced this drift.
    """
    cp = LoopCheckpoint(
        checkpoint_id="cp_1",
        iteration_id="iter_1",
        tenant_id="tenant_a",
        current_step=LoopStepName.ACT,
    )
    phase_pointer_raises(
        lambda: DefaultCognitiveLoop().resume_from_checkpoint(cp, SCOPE),
        phase="6.4.5",
    )


def test_every_step_interceptor_step_name_canonical():
    """Property test (Phase 6.4.5): each of the 10 default step
    interceptors carries its canonical step_name. The phase-pointer
    assertion that pre-dated 6.4.5 (each step raises NotImplementedYet)
    is removed because after 6.4.3/4/5 all step bodies are
    production-wired. Tests for individual step semantics live in
    tests/cognitive/test_<step_name>_step.py."""
    interceptors = all_default_step_interceptors()
    assert len(interceptors) == 10
    for step_name, interceptor in interceptors.items():
        assert interceptor.step_name == step_name


# ---------------------------------------------------------------------------
# 10-step canonical order — anti-shrink sentinel.
# ---------------------------------------------------------------------------


EXPECTED_LOOP_STEPS: tuple[str, ...] = (
    "prepare_context",
    "retrieve",
    "reason",
    "plan",
    "act",
    "observe",
    "verify",
    "update_memory",
    "reflect",
    "next_step",
)


def test_all_loop_steps_is_canonical_ten():
    """Anti-shrink sentinel: ALL_LOOP_STEPS contains exactly the 10 canonical
    steps in canonical order (VERIFY added between OBSERVE and UPDATE_MEMORY).
    Future versions may ADD steps but cannot remove any without a ROADMAP
    scope-reduction row."""
    assert len(ALL_LOOP_STEPS) == 10
    actual = tuple(step.value for step in ALL_LOOP_STEPS)
    assert actual == EXPECTED_LOOP_STEPS


def test_all_step_interceptors_present():
    """The map returned by all_default_step_interceptors() has all 10
    canonical step names."""
    interceptors = all_default_step_interceptors()
    assert set(interceptors.keys()) == set(EXPECTED_LOOP_STEPS)
    assert len(interceptors) == 10


def test_each_step_interceptor_has_step_name_attr():
    """Per Amendment 6.0.8 sentinel: each interceptor carries its
    canonical step name on the class."""
    classes = (
        (DefaultPrepareContextStep, "prepare_context"),
        (DefaultRetrieveStep, "retrieve"),
        (DefaultReasonStep, "reason"),
        (DefaultPlanStep, "plan"),
        (DefaultActStep, "act"),
        (DefaultObserveStep, "observe"),
        (DefaultUpdateMemoryStep, "update_memory"),
        (DefaultReflectStep, "reflect"),
        (DefaultNextStepStep, "next_step"),
    )
    for cls, expected in classes:
        instance = cls()
        assert instance.step_name == expected, (
            f"{cls.__name__}.step_name expected {expected!r} got " f"{instance.step_name!r}"
        )


# ---------------------------------------------------------------------------
# Decision enum + context shapes.
# ---------------------------------------------------------------------------


def test_loop_decision_enum_complete():
    actual = {d.value for d in LoopIterationDecision}
    assert actual == {"continue", "complete", "escalate", "stall"}


def test_loop_context_required_fields():
    """tenant_id + iteration_id + goal_summary are all required."""
    with pytest.raises(Exception):
        LoopContext(iteration_id="iter_1", tenant_id="tenant_a")
    with pytest.raises(Exception):
        LoopContext(iteration_id="iter_1", goal_summary="x")
    with pytest.raises(Exception):
        LoopContext(tenant_id="tenant_a", goal_summary="x")


def test_loop_context_carries_contextual_dicts():
    """LoopContext.identity_context / project_context / etc. — empty
    dict defaults so prepare_context can populate without re-creating
    the context object."""
    ctx = _ctx()
    for attr in (
        "identity_context",
        "project_context",
        "temporal_context",
        "tool_context",
        "policy_context",
        "goal_context",
        "reflection_context",
    ):
        assert getattr(ctx, attr) == {}


def test_loop_checkpoint_records_completed_steps():
    cp = LoopCheckpoint(
        checkpoint_id="cp_1",
        iteration_id="iter_1",
        tenant_id="tenant_a",
        completed_steps=(LoopStepName.PREPARE_CONTEXT, LoopStepName.RETRIEVE),
        current_step=LoopStepName.REASON,
    )
    assert LoopStepName.PREPARE_CONTEXT in cp.completed_steps
    assert cp.current_step == LoopStepName.REASON
