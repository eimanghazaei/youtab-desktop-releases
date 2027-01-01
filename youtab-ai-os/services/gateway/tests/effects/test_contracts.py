from datetime import UTC, datetime, timedelta

import pytest
from app.effects.contracts import (
    ApprovalBinding,
    EffectIntent,
    EffectIntentDraft,
    EffectPostcondition,
    EffectPrecondition,
    EffectReceipt,
    effect_intent_digest,
    effect_receipt_digest,
)
from pydantic import ValidationError

SHA_A, SHA_B = "a" * 64, "b" * 64
NOW = datetime(2026, 8, 19, 12, tzinfo=UTC)


def draft(**changes: object) -> EffectIntentDraft:
    pre = EffectPrecondition(
        condition_kind="resource.version",
        observation_ref="resource:invoice-1:version",
        expected_digest=SHA_A,
    )
    post = EffectPostcondition(
        condition_kind="invoice.status",
        observation_ref="resource:invoice-1:status",
        expected_digest=SHA_B,
    )
    values = {
        "intent_id": "effect:intent-1",
        "tenant_id": "tenant-1",
        "principal_user_id": "user-1",
        "actor_kind": "agent",
        "actor_id": "agent-1",
        "agent_id": "agent-1",
        "goal_run_id": "goal-run-1",
        "delegation_lease_id": "lease-1",
        "delegation_epoch": "delegation-7",
        "operation_key": "invoice.cancel",
        "operation_version": "operation-v1",
        "effect_kind": "billing.invoice.cancel",
        "operation_schema_id": "billing.invoice.cancel",
        "operation_schema_version": "v1",
        "resource_ref": "resource:invoice-1",
        "resource_version": "resource-v1",
        "arguments_ref": "effect-arguments:args-1",
        "arguments_digest": SHA_A,
        "capability": "billing.invoice.cancel",
        "delegation_authority_epoch": "authority-9",
        "policy_epoch": "policy-8",
        "adapter_id": "adapter.billing",
        "adapter_version": "v3",
        "credential_scope_ref": "credential-scope:tenant-billing",
        "credential_version": "credential-v1",
        "risk": "medium",
        "budget_microunits": 10_000,
        "preconditions": (pre,),
        "postconditions": (post,),
        "reversibility": "reversible",
        "idempotency_key": "effect-key:invoice-1:cancel:v1",
        "created_at": NOW,
    }
    values.update(changes)
    return EffectIntentDraft(**values)


def approved() -> EffectIntent:
    item = draft(risk="high")
    approval = ApprovalBinding(
        approval_request_id="approval-request-1",
        decision_id="decision-1",
        authorization_kind="human_review",
        effect_digest=effect_intent_digest(item),
        policy_epoch=item.policy_epoch,
        delegation_authority_epoch=item.delegation_authority_epoch,
        reviewer_authority_epoch="reviewer-authority-4",
        authorized_by_user_id="reviewer-2",
        machine_authority_id="not-applicable",
        machine_authority_version="not-applicable",
        expires_at=NOW + timedelta(hours=1),
    )
    return EffectIntent(**item.model_dump(), authorization=approval)


def test_digest_is_stable_and_excludes_storage_identity() -> None:
    digest = effect_intent_digest(draft())
    assert digest == effect_intent_digest(
        draft(intent_id="effect:intent-2", created_at=NOW + timedelta(minutes=1))
    )
    assert len(digest) == 64


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenant_id", "tenant-2"),
        ("principal_user_id", "user-2"),
        ("delegation_epoch", "delegation-8"),
        ("operation_version", "operation-v2"),
        ("arguments_digest", SHA_B),
        ("delegation_authority_epoch", "authority-10"),
        ("policy_epoch", "policy-9"),
        ("adapter_version", "v4"),
        ("credential_scope_ref", "credential-scope:other"),
        ("idempotency_key", "effect-key:invoice-1:cancel:v2"),
    ],
)
def test_digest_binds_every_authority_dimension(field: str, value: object) -> None:
    assert effect_intent_digest(draft()) != effect_intent_digest(draft(**{field: value}))


def test_approval_is_exact_fresh_and_not_self_approved() -> None:
    with pytest.raises(ValidationError, match="effect_requires_canonical_authorization"):
        EffectIntent(**draft(risk="high").model_dump())
    with pytest.raises(ValidationError, match="effect_requires_canonical_authorization"):
        EffectIntent(**draft(risk="low").model_dump())
    item = approved()
    assert item.authorization and item.authorization.effect_digest == effect_intent_digest(item)
    with pytest.raises(ValidationError, match="approval_effect_digest_mismatch"):
        EffectIntent(
            **item.model_dump(exclude={"authorization"}),
            authorization=item.authorization.model_copy(update={"effect_digest": SHA_B}),
        )
    with pytest.raises(ValidationError, match="cannot_self_approve"):
        EffectIntent(
            **item.model_dump(exclude={"authorization"}),
            authorization=item.authorization.model_copy(update={"authorized_by_user_id": "user-1"}),
        )


def test_policy_authorized_low_risk_effect_preserves_autonomy() -> None:
    item = draft(risk="low")
    authorization = ApprovalBinding(
        approval_request_id="authorization-request-1",
        decision_id="authorization-consumption-1",
        authorization_kind="machine_policy",
        effect_digest=effect_intent_digest(item),
        policy_epoch=item.policy_epoch,
        delegation_authority_epoch=item.delegation_authority_epoch,
        reviewer_authority_epoch="not-applicable",
        authorized_by_user_id=None,
        machine_authority_id="machine-authority-1",
        machine_authority_version="machine-v3",
        expires_at=NOW + timedelta(hours=1),
    )
    autonomous = EffectIntent(**item.model_dump(), authorization=authorization)
    assert autonomous.authorization.authorization_kind == "machine_policy"
    with pytest.raises(ValidationError, match="requires_human_review"):
        high = draft(risk="high")
        EffectIntent(
            **high.model_dump(),
            authorization=authorization.model_copy(
                update={"effect_digest": effect_intent_digest(high)}
            ),
        )


def test_legacy_epoch_cross_principal_and_raw_payload_are_rejected() -> None:
    with pytest.raises(ValidationError, match="legacy_epoch"):
        draft(policy_epoch="legacy-unversioned")
    with pytest.raises(ValidationError, match="user_actor_must_match"):
        draft(actor_kind="user", actor_id="user-2", agent_id=None)
    values = draft().model_dump()
    values["payload"] = {"authorization": "secret"}
    with pytest.raises(ValidationError, match="Extra inputs"):
        EffectIntentDraft(**values)


def test_effect_resource_bounds_are_enforced() -> None:
    with pytest.raises(ValidationError):
        draft(max_attempts=102)
    with pytest.raises(ValidationError):
        draft(budget_microunits=10**18 + 1)


def receipt(**changes: object) -> EffectReceipt:
    values = {
        "receipt_id": "receipt-1",
        "intent_id": "effect:intent-1",
        "tenant_id": "tenant-1",
        "principal_user_id": "user-1",
        "intent_digest": SHA_A,
        "attempt_number": 1,
        "receipt_number": 1,
        "receipt_kind": "dispatch_result",
        "outcome": "unknown",
        "adapter_id": "adapter.billing",
        "adapter_version": "v3",
        "observation_digest": SHA_B,
        "observed_at": NOW,
    }
    values.update(changes)
    return EffectReceipt(**values)


def test_unknown_is_durable_and_verified_requires_independent_postcondition() -> None:
    item = receipt()
    assert item.outcome == "unknown"
    assert effect_receipt_digest(item) == effect_receipt_digest(
        item.model_copy(update={"receipt_id": "receipt-2"})
    )
    with pytest.raises(ValidationError, match="dispatch_receipt_outcome_invalid"):
        receipt(outcome="verified")
    with pytest.raises(ValidationError, match="requires_independent_verifier"):
        receipt(receipt_kind="postcondition", outcome="verified")
    verified = receipt(
        receipt_kind="postcondition",
        outcome="verified",
        verifier_id="verifier.billing",
        verifier_version="v2",
        verifier_policy_version="policy-v5",
    )
    assert verified.outcome == "verified"


def test_indeterminate_classification_cannot_claim_resolution_or_verification() -> None:
    classified = receipt(receipt_kind="indeterminate_classification", outcome="unknown")
    assert classified.outcome == "unknown"
    with pytest.raises(ValidationError, match="classification_receipt_must_be_unknown"):
        receipt(receipt_kind="indeterminate_classification", outcome="applied")
    with pytest.raises(ValidationError, match="cannot_claim_verification"):
        receipt(
            receipt_kind="indeterminate_classification",
            outcome="unknown",
            verifier_id="verifier.billing",
            verifier_version="v2",
            verifier_policy_version="policy-v5",
        )
