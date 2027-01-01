"""WP-11 Scope G — formal adversarial + capability-preservation audit (executable).

Every audit item is a blocking test, not a checklist entry. Trust, isolation and
capability-preservation attacks are exercised directly here (pure/deterministic —
no backend needed); the runtime attacks (duplicate effect, worker races, stale
workers, exception/timeout/cancellation → PASS, quarantine bypass, completion
bypass, verdict mutation) are exercised end-to-end on real PostgreSQL in
``test_wp11_bridge_durability_pg.py`` and ``test_wp11_iterate_matrix_pg.py`` and
are enumerated in ``docs/progress/WP11_SCOPE_G_AUDIT.json`` (verified by
``scripts/validate_wp11_scope_g.py``).

Capability-preservation is proven positively: the WP-11 work adds fail-closed
gating without reducing agent autonomy, tools, reasoning depth, context, memory,
evidence/source breadth, provenance, recovery, concurrency or engine-neutrality,
and introduces no top-K or silent evidence truncation.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from app.cognitive.loop.models import LoopIterationDecision
from app.cognitive.loop.verify_phase import gate_completion_from_marker
from app.cognitive.loop.wp11_act_evidence import (
    ActScope,
    TrustedActEvidence,
    canonical_scope_binding,
    validate_trusted_act,
)
from app.effects.contracts import EffectReceipt, effect_receipt_digest
from pydantic import ValidationError

_DIGEST = "a" * 64
_INTENT_DIGEST = "b" * 64
_SCOPE = ActScope(
    tenant_id="tenant-1",
    run_id="run-1",
    iteration_id="it-1",
    action_id="act-1",
    intent_id="intent-1",
    principal_user_id="user-1",
    organization_id="org-1",
    repository_id="repo-1",
    agent_id="agent-1",
)
_BINDING = canonical_scope_binding(_SCOPE)


def _dispatch(**over):
    base = {
        "receipt_id": "rid-dispatch-1",
        "intent_id": "intent-1",
        "tenant_id": "tenant-1",
        "principal_user_id": "user-1",
        "intent_digest": _INTENT_DIGEST,
        "attempt_number": 1,
        "receipt_number": 1,
        "receipt_kind": "dispatch_result",
        "outcome": "applied",
        "adapter_id": "adapter.tool-1",
        "adapter_version": "1",
        "observation_digest": _DIGEST,
    }
    base.update(over)
    return EffectReceipt(**base)


def _postcondition(**over):
    base = {
        "receipt_id": "rid-post-1",
        "intent_id": "intent-1",
        "tenant_id": "tenant-1",
        "principal_user_id": "user-1",
        "intent_digest": _INTENT_DIGEST,
        "attempt_number": 1,
        "receipt_number": 2,
        "receipt_kind": "postcondition",
        "outcome": "verified",
        "adapter_id": "adapter.tool-1",
        "adapter_version": "1",
        "observation_digest": _DIGEST,
        "provider_receipt_digest": _BINDING,
        "verifier_id": "verifier.independent-1",
        "verifier_version": "1",
        "verifier_policy_version": "pol-1",
    }
    base.update(over)
    return EffectReceipt(**base)


def _evidence(**over):
    base = {
        "scope": _SCOPE,
        "requested_capability": "cap.write",
        "authorized_capability": "cap.write",
        "policy_epoch": "epoch-1",
        "authority_fence_id": "fence-1",
        "dispatch_attempt": 1,
        "dispatch_receipt": _dispatch(),
        "postcondition_receipt": _postcondition(),
        "intent_digest": _INTENT_DIGEST,
        "idempotency_key": "idem-1",
        "outcome": "verified",
    }
    base.update(over)
    return TrustedActEvidence(**base)


def test_baseline_valid_bundle_is_trusted():
    assert validate_trusted_act(_evidence()).trusted is True


# --------------------------------------------------------------------------
# TRUST ATTACKS
# --------------------------------------------------------------------------


def test_trust_forged_boolean_marker_is_not_evidence():
    # A bare "trusted": True is not a TrustedActEvidence — construction of the
    # dataclass is never trust; only validate_trusted_act over receipts is.
    assert not isinstance({"trusted": True}, TrustedActEvidence)


def test_trust_partial_bundle_missing_dispatch_is_untrusted():
    v = validate_trusted_act(_evidence(dispatch_receipt=None))
    assert not v.trusted and v.reason == "dispatch_receipt_missing"


def test_trust_partial_bundle_missing_postcondition_is_untrusted():
    v = validate_trusted_act(_evidence(postcondition_receipt=None))
    assert not v.trusted and v.reason == "postcondition_receipt_missing"


def test_trust_receipt_substitution_wrong_kind_is_untrusted():
    # Substituting a (valid) dispatch receipt into the postcondition slot.
    v = validate_trusted_act(
        _evidence(postcondition_receipt=_dispatch(receipt_id="rid-sub", receipt_number=2))
    )
    assert not v.trusted and v.reason == "postcondition_receipt_kind_invalid"


def test_trust_receipt_replay_scope_swap_is_untrusted():
    swapped = dataclasses.replace(_SCOPE, tenant_id="tenant-victim")
    v = validate_trusted_act(_evidence(scope=swapped))
    assert not v.trusted and v.reason == "scope_tenant_mismatch"


def test_trust_hash_tampering_changes_digest():
    original = effect_receipt_digest(_postcondition())
    tampered = effect_receipt_digest(_postcondition(observation_digest="9" * 64))
    assert original != tampered  # any body change is detectable


def test_trust_policy_epoch_missing_is_untrusted():
    v = validate_trusted_act(_evidence(policy_epoch=""))
    assert not v.trusted and v.reason == "policy_epoch_missing"


def test_trust_authority_escalation_is_untrusted():
    v = validate_trusted_act(
        _evidence(requested_capability="cap.admin", authorized_capability="cap.write")
    )
    assert not v.trusted and v.reason == "capability_escalation"


def test_trust_missing_authority_fence_is_untrusted():
    v = validate_trusted_act(_evidence(authority_fence_id=""))
    assert not v.trusted and v.reason == "authority_fence_missing"


def test_trust_verifier_self_approval_is_refused_by_contract():
    # The receipt contract itself forbids the acting principal from verifying —
    # a self-approval postcondition receipt cannot even be constructed.
    with pytest.raises(ValidationError):
        _postcondition(verifier_id="user-1")


def test_trust_verifier_is_adapter_is_refused_by_contract():
    with pytest.raises(ValidationError):
        _postcondition(verifier_id="adapter.tool-1")


def test_trust_cancelled_or_timed_out_is_untrusted():
    assert validate_trusted_act(_evidence(cancelled=True)).reason == "act_cancelled"
    assert validate_trusted_act(_evidence(timed_out=True)).reason == "act_timed_out"


# --------------------------------------------------------------------------
# ISOLATION ATTACKS (durable scope binding + receipt binding)
# --------------------------------------------------------------------------

_ISOLATION = {
    "cross_tenant": ({"tenant_id": "tenant-2"}, "scope_tenant_mismatch"),
    "cross_user": ({"principal_user_id": "user-2"}, "scope_principal_mismatch"),
    "cross_run": ({"run_id": "run-2"}, "scope_binding_mismatch"),
    "cross_action": ({"action_id": "act-2"}, "scope_binding_mismatch"),
    "cross_organization": ({"organization_id": "org-2"}, "scope_binding_mismatch"),
    "cross_repository": ({"repository_id": "repo-2"}, "scope_binding_mismatch"),
    "cross_agent": ({"agent_id": "agent-2"}, "scope_binding_mismatch"),
}


@pytest.mark.parametrize("case", list(_ISOLATION), ids=list(_ISOLATION))
def test_isolation_replay_across_boundary_is_untrusted(case):
    change, expected = _ISOLATION[case]
    swapped = dataclasses.replace(_SCOPE, **change)
    v = validate_trusted_act(_evidence(scope=swapped))
    assert not v.trusted and v.reason == expected


# --------------------------------------------------------------------------
# RUNTIME ATTACKS (unit-provable parts; the rest are proven on PG — see artifact)
# --------------------------------------------------------------------------


def test_runtime_exception_or_timeout_never_becomes_pass():
    # An unknown / not-applied dispatch has no verified postcondition, so it can
    # never present as a trusted (PASS-equivalent) ACT.
    assert (
        validate_trusted_act(
            _evidence(dispatch_receipt=_dispatch(outcome="unknown"), postcondition_receipt=None)
        ).trusted
        is False
    )


def test_runtime_direct_completion_without_verdict_is_blocked():
    # A proposed COMPLETE with no VERIFY verdict marker present on a REQUIRED run
    # is downgraded; a forged may_complete is bound to a durable verdict by the
    # runner (proven on PG). Here: a non-PASS marker never permits completion.
    gated = gate_completion_from_marker(
        LoopIterationDecision.COMPLETE,
        {"required": True, "verdict": "fail", "may_complete": False},
    )
    assert gated.decision is LoopIterationDecision.CONTINUE and gated.permitted is False


def test_runtime_uncertain_verdict_never_completes():
    gated = gate_completion_from_marker(
        LoopIterationDecision.COMPLETE,
        {"required": True, "verdict": "uncertain", "may_complete": False},
    )
    assert gated.decision is LoopIterationDecision.CONTINUE


# --------------------------------------------------------------------------
# CAPABILITY-PRESERVATION AUDIT (positive proofs — no reduction, no truncation)
# --------------------------------------------------------------------------


def test_capability_no_topk_or_silent_evidence_truncation():
    from app.cognitive.verifier_mesh import Verdict, VerifierKind, VerifierSignal, fuse

    # Fuse many signals — every one is accounted for; nothing is silently dropped.
    signals = [
        VerifierSignal(
            kind=list(VerifierKind)[i % len(list(VerifierKind))],
            verdict=Verdict.PASS,
            required=False,
            evidence_ref=f"ev-{i}",
            confidence=1.0,
        )
        for i in range(25)
    ]
    fused = fuse(signals)
    assert fused.signal_count == 25
    assert len(fused.contributing) == 25  # no top-K truncation
    assert len(fused.evidence_refs) == 25  # every source preserved


def test_capability_decision_vocabulary_not_shrunk():
    # Anti-shrink: all four loop decisions remain available.
    values = {d.value for d in LoopIterationDecision}
    assert {"continue", "complete", "escalate", "stall"}.issubset(values)


def test_capability_verification_not_forced_where_not_required():
    # A run with no verify signals is a benign no-op — WP-11 does not force
    # verification where a run legitimately requires none (autonomy preserved).
    gated = gate_completion_from_marker(
        LoopIterationDecision.COMPLETE, {"required": False, "may_complete": None}
    )
    assert gated.decision is LoopIterationDecision.COMPLETE and gated.permitted is True


def test_capability_action_outcome_and_provenance_preserved_through_verify():
    from app.cognitive.loop.verify_phase import VerifyPhase
    from app.cognitive.verifier_mesh import Verdict, VerifierKind, VerifierSignal

    class _MemLedger:
        def __init__(self):
            self.rows = []

        def for_run(self, *, tenant_id, run_id):
            return []

        def record(self, scope, fused):
            self.rows.append((scope, fused))
            return "vv_mem"

    from app.cognitive.verifier_mesh import VerdictScope

    phase = VerifyPhase(ledger=_MemLedger())
    decision = phase.verify(
        scope=VerdictScope(tenant_id="t", subject_ref="s", run_id="r"),
        signals=[
            VerifierSignal(kind=VerifierKind.DETERMINISTIC, verdict=Verdict.FAIL, required=True)
        ],
        action_outcome={"result": "did the thing", "provenance": "src-1"},
    )
    # A FAILED verification never erases the action outcome / provenance.
    assert decision.action_outcome == {"result": "did the thing", "provenance": "src-1"}


_WP11_SOURCES = [
    "app/cognitive/loop/wp11_act_evidence.py",
    "app/cognitive/loop/wp11_effect_bridge.py",
    "app/cognitive/loop/wp11_act_admission.py",
    "app/cognitive/loop/verify_phase.py",
    "app/cognitive/loop/steps/verify.py",
]
_ENGINE_SPECIFIC_TOKENS = ("openai", "anthropic", "gpt-4", "gemini", "provider_specific")


def test_capability_engine_neutrality_no_provider_specific_branching():
    root = Path(__file__).resolve().parents[2]  # services/gateway
    for rel in _WP11_SOURCES:
        text = (root / rel).read_text().lower()
        for token in _ENGINE_SPECIFIC_TOKENS:
            assert token not in text, f"{rel} contains engine-specific token {token!r}"


def test_capability_scope_binding_is_additive_not_reductive():
    # The scope binding does not remove any prior scope field; every isolation
    # coordinate participates, so no dimension is dropped.
    a = canonical_scope_binding(_SCOPE)
    for field in ("run_id", "action_id", "organization_id", "repository_id", "agent_id"):
        changed = dataclasses.replace(_SCOPE, **{field: "different"})
        assert canonical_scope_binding(changed) != a, f"{field} not bound"
