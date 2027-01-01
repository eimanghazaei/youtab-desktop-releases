"""Adversarial proof that Gateway cannot manufacture trusted Learning evidence."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from app.core.settings import Settings
from app.learning_authority.contracts import EvidenceRegistration
from app.learning_authority.policy import (
    authenticated_learning_evidence_resolver,
)
from app.learning_authority.verifier import (
    LearningVerifierConfigurationError,
    active_verifier_signing_key,
    derive_learning_evidence_signing_key,
    encoded_public_key,
    sign_obligation_evidence,
    verifier_signing_keyring,
)

from .conftest import DIGEST_C, DIGEST_D, policy

ROOT = "independent-learning-verifier-root-0000000000000001"
OTHER_ROOT = "attacker-controlled-verifier-root-00000000000000002"
KEY_ID = "test-v1"


def _settings(*, role: str, root: str = ROOT, public_root: str = ROOT) -> Settings:
    public = encoded_public_key(derive_learning_evidence_signing_key(public_root))
    return Settings(
        process_role=role,
        learning_evidence_verify_keys=json.dumps({KEY_ID: public}),
        learning_evidence_signing_keys=json.dumps({KEY_ID: root}),
    )


def _evidence() -> EvidenceRegistration:
    now = datetime.now(UTC)
    return EvidenceRegistration(
        evidence_id="evidence-independent-signature",
        tenant_id="tenant-a",
        candidate_id="candidate-a",
        evidence_type="test_receipt",
        epistemic_class="tool_result",
        source_ref="receipt://deterministic/independent",
        source_digest=DIGEST_D,
        issuer_type="deterministic",
        issuer_id="independent-verifier",
        rights_basis="owner_consent",
        consent_ref="consent://test/1",
        evidence_digest=DIGEST_C,
        observed_at=now,
        valid_until=now + timedelta(hours=1),
        detail={"passed": True, "obligations": ["artifact-integrity"]},
    )


def test_gateway_role_cannot_load_private_signing_authority() -> None:
    with pytest.raises(
        LearningVerifierConfigurationError,
        match="learning_signing_authority_wrong_process_role",
    ):
        verifier_signing_keyring(_settings(role="gateway"))


def test_verifier_refuses_a_private_key_that_does_not_match_gateway_public_key() -> None:
    with pytest.raises(
        LearningVerifierConfigurationError,
        match="learning_signing_public_key_mismatch",
    ):
        verifier_signing_keyring(
            _settings(role="learning-verifier", root=OTHER_ROOT, public_root=ROOT)
        )


def test_verifier_allows_private_key_retirement_without_losing_historical_verification() -> None:
    current = derive_learning_evidence_signing_key(ROOT)
    retired = derive_learning_evidence_signing_key(OTHER_ROOT)
    settings = Settings(
        process_role="learning-verifier",
        learning_evidence_verify_keys=json.dumps(
            {
                "current": encoded_public_key(current),
                "retired": encoded_public_key(retired),
            }
        ),
        learning_evidence_signing_keys=json.dumps({"current": ROOT}),
    )

    assert set(verifier_signing_keyring(settings)) == {"current"}
    assert set(settings.learning_evidence_keyring()) == {"current", "retired"}


def test_rotation_refuses_multiple_private_roots_and_keeps_public_overlap() -> None:
    first = derive_learning_evidence_signing_key(ROOT)
    second = derive_learning_evidence_signing_key(OTHER_ROOT)
    settings = Settings(
        process_role="learning-verifier",
        learning_evidence_verify_keys=json.dumps(
            {"z-old": encoded_public_key(first), "a-new": encoded_public_key(second)}
        ),
        learning_evidence_signing_keys=json.dumps({"z-old": ROOT, "a-new": OTHER_ROOT}),
    )
    with pytest.raises(
        LearningVerifierConfigurationError,
        match="learning_signing_keyring_multiple_active_roots",
    ):
        active_verifier_signing_key(settings)


def test_public_only_gateway_verifies_but_cannot_forge_or_relabel_evidence() -> None:
    verifier_settings = _settings(role="learning-verifier")
    signing_key = verifier_signing_keyring(verifier_settings)[KEY_ID]
    signed = sign_obligation_evidence(
        _evidence(),
        "artifact-integrity",
        key_id=KEY_ID,
        signing_key=signing_key,
        policy=policy(),
    )
    resolver = authenticated_learning_evidence_resolver(
        keyring=verifier_settings.learning_evidence_keyring(), policy=policy()
    )
    assert resolver(signed, "artifact-integrity") is True

    # A model/Gateway can copy a valid envelope but cannot change its claim,
    # source, candidate, or outcome without invalidating the signature.
    for forged in (
        signed.model_copy(update={"candidate_id": "candidate-b"}),
        signed.model_copy(update={"source_digest": "0" * 64}),
        signed.model_copy(update={"detail": {**signed.detail, "passed": False}}),
    ):
        assert resolver(forged, "artifact-integrity") is False


def test_random_signature_text_never_becomes_verifier_evidence() -> None:
    settings = _settings(role="learning-verifier")
    evidence = _evidence().model_copy(
        update={
            "detail": {
                **_evidence().detail,
                "obligation_authentication_tags": {
                    "artifact-integrity": {
                        "algorithm": "ed25519",
                        "key_id": KEY_ID,
                        "policy_epoch": policy().policy_epoch,
                        "rule_digest": "0" * 64,
                        "signature": "this-is-model-generated-prose",
                    }
                },
            }
        }
    )
    resolver = authenticated_learning_evidence_resolver(
        keyring=settings.learning_evidence_keyring(), policy=policy()
    )
    assert resolver(evidence, "artifact-integrity") is False


def test_gateway_internal_channel_secret_cannot_fabricate_pass_evidence() -> None:
    """Transport authentication is not evidence authority, even if leaked."""

    verifier_settings = _settings(role="learning-verifier")
    attacker_key = derive_learning_evidence_signing_key(
        "gateway-internal-channel-secret-00000000000000001"
    )
    forged = sign_obligation_evidence(
        _evidence(),
        "artifact-integrity",
        key_id=KEY_ID,
        signing_key=attacker_key,
        policy=policy(),
    )
    resolver = authenticated_learning_evidence_resolver(
        keyring=verifier_settings.learning_evidence_keyring(), policy=policy()
    )
    assert resolver(forged, "artifact-integrity") is False


def test_same_epoch_policy_change_invalidates_pre_change_signature() -> None:
    settings = _settings(role="learning-verifier")
    signing_key = verifier_signing_keyring(settings)[KEY_ID]
    original = policy()
    signed = sign_obligation_evidence(
        _evidence(),
        "artifact-integrity",
        key_id=KEY_ID,
        signing_key=signing_key,
        policy=original,
    )
    first = original.obligation_evidence_rules[0]
    changed = original.model_copy(
        update={
            "obligation_evidence_rules": (
                first.model_copy(update={"source_prefixes": ("receipt://changed/",)}),
                *original.obligation_evidence_rules[1:],
            )
        }
    )
    assert changed.policy_epoch == original.policy_epoch
    assert changed.policy_digest != original.policy_digest
    assert changed.obligation_set_digest != original.obligation_set_digest

    resolver = authenticated_learning_evidence_resolver(
        keyring=settings.learning_evidence_keyring(), policy=changed
    )
    assert resolver(signed, "artifact-integrity") is False
