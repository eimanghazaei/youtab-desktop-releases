"""VERIFY completion gate — pure guard proofs.

Proves the un-bypassable rule that a COMPLETE decision cannot be reached without
a proven PASS verdict: FAIL/UNCERTAIN/absent verdicts downgrade completion to
CONTINUE, non-completion decisions pass through, and there is no shortcut
parameter. VERIFY (does the claim hold?) is kept separate from REFLECT
(interpret the verified outcome).
"""

from __future__ import annotations

from app.cognitive.loop.models import LoopIterationDecision
from app.cognitive.loop.verify_phase import VerifyDecision, VerifyRoute, gate_completion
from app.cognitive.verifier_mesh import Verdict


def _decision(verdict, may_complete, route):
    return VerifyDecision(
        verdict=verdict,
        route=route,
        may_complete=may_complete,
        verdict_id="vv_x",
        reason="r",
        conflicts=(),
        lease_seq=0,
        action_outcome={"result": "kept"},
    )


def test_pass_permits_completion():
    g = gate_completion(
        LoopIterationDecision.COMPLETE, _decision(Verdict.PASS, True, VerifyRoute.COMPLETE)
    )
    assert g.permitted and g.decision is LoopIterationDecision.COMPLETE


def test_fail_blocks_completion():
    g = gate_completion(
        LoopIterationDecision.COMPLETE, _decision(Verdict.FAIL, False, VerifyRoute.CORRECT)
    )
    assert not g.permitted and g.decision is LoopIterationDecision.CONTINUE


def test_uncertain_blocks_completion():
    g = gate_completion(
        LoopIterationDecision.COMPLETE, _decision(Verdict.UNCERTAIN, False, VerifyRoute.CONTINUE)
    )
    assert not g.permitted and g.decision is LoopIterationDecision.CONTINUE


def test_absent_verdict_blocks_completion():
    g = gate_completion(LoopIterationDecision.COMPLETE, None)
    assert not g.permitted and g.decision is LoopIterationDecision.CONTINUE
    assert "requires a VERIFY verdict" in g.reason


def test_non_completion_decisions_pass_through():
    for d in (
        LoopIterationDecision.CONTINUE,
        LoopIterationDecision.ESCALATE,
        LoopIterationDecision.STALL,
    ):
        g = gate_completion(d, None)  # even with no verdict, non-COMPLETE is unchanged
        assert g.permitted and g.decision is d


def test_no_shortcut_parameter_exists():
    # The gate has exactly two inputs; there is no flag to force completion.
    import inspect

    params = list(inspect.signature(gate_completion).parameters)
    assert params == ["proposed", "verify"]


def test_pass_completion_cites_the_verdict_id():
    g = gate_completion(
        LoopIterationDecision.COMPLETE, _decision(Verdict.PASS, True, VerifyRoute.COMPLETE)
    )
    assert "vv_x" in g.reason  # completion is auditable to its proof


# ===========================================================================
# WP-11 — the evidence_required completion-gate truth table.
#
# gate_completion_from_marker(proposed, marker, *, evidence_required) is the
# runner's single completion consult. evidence_required is derived by the runner
# from the ACT step OUTCOME (a completed effect), never from a step marker. When
# an effect was produced, "verification not exercised" (a missing marker, or a
# required=False marker) can NEVER complete — it fail-closes to CONTINUE.
# ===========================================================================

import pytest  # noqa: E402
from app.cognitive.loop.verify_phase import gate_completion_from_marker  # noqa: E402

_COMPLETE = LoopIterationDecision.COMPLETE
_CONTINUE = LoopIterationDecision.CONTINUE

_PASS_MARKER = {"required": True, "verdict": "pass", "may_complete": True, "verdict_id": "vv_p"}
_FAIL_MARKER = {"required": True, "verdict": "fail", "may_complete": False}
_UNCERTAIN_MARKER = {"required": True, "verdict": "uncertain", "may_complete": False}
_FENCED_MARKER = {"required": True, "may_complete": False, "fenced": True}
_REQUIRED_UNPROVEN = {"required": True, "verdict": None, "may_complete": False}
_NOT_REQUIRED = {"required": False, "may_complete": None}
# A forged PASS marker (may_complete True) still returns COMPLETE at the gate; the
# runner's SEPARATE durable-verdict binding is what blocks it (proven in the PG
# suites). The gate itself only reads the marker shape.
_FORGED_PASS = {"required": True, "verdict": "pass", "may_complete": True, "verdict_id": "forged"}


@pytest.mark.parametrize(
    "marker,evidence_required,expected",
    [
        # A run that produced an effect (evidence_required=True): only a PASS marker completes.
        (None, True, _CONTINUE),  # missing marker cannot complete
        (_NOT_REQUIRED, True, _CONTINUE),  # required:false cannot bypass proof
        (_FAIL_MARKER, True, _CONTINUE),  # FAIL cannot complete
        (_UNCERTAIN_MARKER, True, _CONTINUE),  # UNCERTAIN cannot complete
        (_FENCED_MARKER, True, _CONTINUE),  # stale-fenced cannot complete
        (_REQUIRED_UNPROVEN, True, _CONTINUE),  # effect w/ no verdict cannot complete
        (_PASS_MARKER, True, _COMPLETE),  # a proven PASS completes
        (_FORGED_PASS, True, _COMPLETE),  # shape-permitted; durable binding blocks it in the runner
        # A genuinely effect-free run (evidence_required=False): nothing to verify.
        (None, False, _COMPLETE),  # no effect → completion is fine
        (_NOT_REQUIRED, False, _COMPLETE),  # explicitly not required → fine
        (_FAIL_MARKER, False, _CONTINUE),  # a required FAIL still blocks
        (_PASS_MARKER, False, _COMPLETE),
    ],
)
def test_evidence_required_completion_truth_table(marker, evidence_required, expected):
    g = gate_completion_from_marker(
        LoopIterationDecision.COMPLETE, marker, evidence_required=evidence_required
    )
    assert g.decision is expected


def test_non_completion_passes_through_regardless_of_evidence():
    for d in (
        LoopIterationDecision.CONTINUE,
        LoopIterationDecision.ESCALATE,
        LoopIterationDecision.STALL,
    ):
        g = gate_completion_from_marker(d, None, evidence_required=True)
        assert g.permitted and g.decision is d


def test_marker_none_with_evidence_required_is_fail_closed():
    # The removed fail-open: a missing marker for a run that produced an effect.
    g = gate_completion_from_marker(LoopIterationDecision.COMPLETE, None, evidence_required=True)
    assert g.decision is LoopIterationDecision.CONTINUE and not g.permitted
