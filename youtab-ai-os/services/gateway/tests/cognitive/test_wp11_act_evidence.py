"""Scope A — trusted-ACT evidence contract proofs (pure, deterministic)."""

from __future__ import annotations

import dataclasses

import pytest
from app.cognitive.loop.wp11_act_evidence import (
    ActScope,
    TrustedActEvidence,
    canonical_scope_binding,
    is_trusted_act,
    validate_trusted_act,
)
from app.effects.contracts import EffectReceipt
from pydantic import ValidationError

_DIGEST = "a" * 64
_INTENT_DIGEST = "b" * 64

#: The canonical scope every default bundle is bound to. The postcondition
#: receipt carries ``canonical_scope_binding(_SCOPE)`` on ``provider_receipt_digest``
#: so a bundle replayed into a different run/action/org/repo/agent fails closed.
_SCOPE = ActScope(
    tenant_id="tenant-1",
    run_id="run-1",
    iteration_id="it-1",
    action_id="act-1",
    intent_id="intent-1",
    principal_user_id="user-1",
)
_BINDING = canonical_scope_binding(_SCOPE)


def _dispatch_receipt(**over):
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


def _postcondition_receipt(**over):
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
        "dispatch_receipt": _dispatch_receipt(),
        "postcondition_receipt": _postcondition_receipt(),
        "intent_digest": _INTENT_DIGEST,
        "idempotency_key": "idem-1",
        "outcome": "verified",
    }
    base.update(over)
    return TrustedActEvidence(**base)


def test_valid_bundle_is_trusted():
    v = validate_trusted_act(_evidence())
    assert v.trusted is True and len(v.receipt_digests) == 2
    assert is_trusted_act(_evidence())


def test_dispatch_not_applied_is_untrusted():
    e = _evidence(dispatch_receipt=_dispatch_receipt(outcome="not_applied"))
    assert not validate_trusted_act(e).trusted


def test_postcondition_not_verified_is_untrusted():
    e = _evidence(postcondition_receipt=_postcondition_receipt(outcome="rejected"))
    v = validate_trusted_act(e)
    assert not v.trusted and "postcondition_not_verified" in v.reason


def test_non_independent_verifier_is_untrusted():
    # verifier == adapter → EffectReceipt itself refuses; verifier == principal too.
    with pytest.raises(ValidationError):
        _postcondition_receipt(verifier_id="adapter.tool-1")


def test_verifier_equal_to_scope_principal_is_untrusted():
    # A receipt whose verifier equals the acting scope principal is not independent.
    e = _evidence(
        postcondition_receipt=_postcondition_receipt(
            verifier_id="user-1", principal_user_id="other-user"
        )
    )
    # receipt-level allows verifier != receipt.principal, but scope principal is user-1
    v = validate_trusted_act(
        dataclasses.replace(
            e,
            scope=dataclasses.replace(e.scope, principal_user_id="user-1"),
        )
    )
    assert not v.trusted and "not_independent" in v.reason


def test_receipt_binding_mismatch_intent_is_untrusted():
    e = _evidence(
        postcondition_receipt=_postcondition_receipt(intent_id="intent-2", intent_digest="c" * 64)
    )
    v = validate_trusted_act(e)
    assert not v.trusted and "receipt_binding_mismatch" in v.reason


def test_scope_tenant_mismatch_is_untrusted():
    e = _evidence(
        scope=ActScope(
            tenant_id="other",
            run_id="r",
            iteration_id="i",
            action_id="a",
            intent_id="intent-1",
            principal_user_id="user-1",
        )
    )
    v = validate_trusted_act(e)
    assert not v.trusted and "scope_tenant_mismatch" in v.reason


def test_replay_across_intent_is_untrusted():
    # a receipt bound to intent-1 replayed under a scope for intent-9
    e = _evidence(
        scope=ActScope(
            tenant_id="tenant-1",
            run_id="r",
            iteration_id="i",
            action_id="a",
            intent_id="intent-9",
            principal_user_id="user-1",
        )
    )
    v = validate_trusted_act(e)
    assert not v.trusted and "scope_intent_mismatch" in v.reason


def test_intent_digest_tamper_is_untrusted():
    e = _evidence(intent_digest="d" * 64)  # bundle digest disagrees with receipts
    v = validate_trusted_act(e)
    assert not v.trusted and "intent_digest" in v.reason


def test_capability_escalation_is_untrusted():
    e = _evidence(requested_capability="cap.admin", authorized_capability="cap.write")
    v = validate_trusted_act(e)
    assert not v.trusted and "capability_escalation" in v.reason


def test_missing_authorized_capability_is_untrusted():
    assert not validate_trusted_act(_evidence(authorized_capability="")).trusted


def test_missing_fence_or_policy_epoch_is_untrusted():
    assert not validate_trusted_act(_evidence(authority_fence_id="")).trusted
    assert not validate_trusted_act(_evidence(policy_epoch="")).trusted


def test_cancelled_or_timed_out_is_untrusted():
    assert not validate_trusted_act(_evidence(cancelled=True)).trusted
    assert not validate_trusted_act(_evidence(timed_out=True)).trusted


def test_validation_is_deterministic():
    e = _evidence()
    a, b = validate_trusted_act(e), validate_trusted_act(e)
    assert (a.trusted, a.reason, a.receipt_digests) == (b.trusted, b.reason, b.receipt_digests)


def test_plain_execution_success_has_no_bundle():
    # There is no way to become trusted without a full bundle; the contract has
    # no boolean/flag path — trust requires both receipts.
    import inspect

    from app.cognitive.loop import wp11_act_evidence as m

    src = inspect.getsource(m.validate_trusted_act)
    assert "trusted=True" in src  # only one place grants trust
    assert src.count("ActTrustVerdict(trusted=True") == 1


def test_missing_dispatch_receipt_is_untrusted():
    v = validate_trusted_act(_evidence(dispatch_receipt=None))
    assert not v.trusted and v.reason == "dispatch_receipt_missing"


def test_missing_postcondition_receipt_is_untrusted():
    v = validate_trusted_act(_evidence(postcondition_receipt=None))
    assert not v.trusted and v.reason == "postcondition_receipt_missing"
