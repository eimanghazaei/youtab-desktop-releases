"""Verifier-only Learning evidence signing authority.

This module may be imported by the isolated ``learning-verifier`` process.  It
refuses every other process role before parsing private roots.  Gateway uses
only :func:`authenticated_learning_evidence_resolver` and public Ed25519 keys;
there is intentionally no symmetric material that lets it manufacture a
receipt it would later trust.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from typing import Any

from app.core.settings import Settings
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .contracts import semantic_digest
from .policy import LearningPolicy, learning_evidence_signature_material

_EVIDENCE_KEY_PURPOSE = b"youtab:learning-obligation-evidence:v1"


class LearningVerifierConfigurationError(RuntimeError):
    """Private/public verifier authority is absent, mixed, or mismatched."""


def derive_learning_evidence_signing_key(root_secret: str) -> Ed25519PrivateKey:
    """Derive a private Ed25519 key only in the verifier authority module."""

    if len(root_secret) < 32:
        raise ValueError("learning_evidence_root_secret_too_short")
    seed = hmac.new(root_secret.encode(), _EVIDENCE_KEY_PURPOSE, hashlib.sha256).digest()
    return Ed25519PrivateKey.from_private_bytes(seed)


def learning_evidence_signature(
    evidence: Any,
    obligation_id: str,
    *,
    signing_key: Ed25519PrivateKey,
    key_id: str,
    policy_epoch: str,
    policy_digest: str,
    rule_digest: str,
) -> str:
    """Sign the canonical payload with verifier-held private authority."""

    material = learning_evidence_signature_material(
        evidence,
        obligation_id,
        key_id=key_id,
        policy_epoch=policy_epoch,
        policy_digest=policy_digest,
        rule_digest=rule_digest,
    )
    signature = signing_key.sign(semantic_digest(material).encode())
    return base64.b64encode(signature).decode("ascii")


def verifier_signing_keyring(settings: Settings) -> dict[str, Ed25519PrivateKey]:
    """Load private keys only inside the explicitly isolated verifier role."""

    if settings.process_role != "learning-verifier":
        raise LearningVerifierConfigurationError("learning_signing_authority_wrong_process_role")
    try:
        roots = json.loads(settings.learning_evidence_signing_keys)
    except (TypeError, ValueError) as error:
        raise LearningVerifierConfigurationError("learning_signing_keyring_malformed") from error
    if not isinstance(roots, dict) or not roots:
        raise LearningVerifierConfigurationError("learning_signing_keyring_unavailable")
    # Rotation continuity is public-key overlap, not simultaneous possession of
    # multiple minting roots. Gateway retains retired public keys for durable
    # evidence while the isolated verifier holds exactly one active private root.
    if len(roots) != 1:
        raise LearningVerifierConfigurationError("learning_signing_keyring_multiple_active_roots")

    public_keys = settings.learning_evidence_keyring()
    # Signing roots may be a strict subset during rotation: Gateway keeps old
    # public keys long enough to verify durable historical evidence, while the
    # verifier can discard retired private authority immediately.
    if not set(roots).issubset(public_keys):
        raise LearningVerifierConfigurationError("learning_signing_public_key_ids_mismatch")

    signing_keys: dict[str, Ed25519PrivateKey] = {}
    for key_id, root in roots.items():
        if not isinstance(key_id, str) or not key_id or not isinstance(root, str):
            raise LearningVerifierConfigurationError("learning_signing_keyring_malformed")
        signing_key = derive_learning_evidence_signing_key(root)
        expected_public = public_keys[key_id].public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        actual_public = signing_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        if actual_public != expected_public:
            raise LearningVerifierConfigurationError("learning_signing_public_key_mismatch")
        signing_keys[key_id] = signing_key
    return signing_keys


def active_verifier_signing_key(
    settings: Settings,
) -> tuple[str, Ed25519PrivateKey]:
    """Return the sole active minting root; public keys carry rotation overlap."""

    signing_keys = verifier_signing_keyring(settings)
    return next(iter(signing_keys.items()))


def sign_obligation_evidence(
    evidence: Any,
    obligation_id: str,
    *,
    key_id: str,
    signing_key: Ed25519PrivateKey,
    policy: LearningPolicy,
) -> Any:
    """Return an immutable evidence copy carrying one verifier signature."""

    rules = {rule.obligation_id: rule for rule in policy.obligation_evidence_rules}
    rule = rules.get(obligation_id)
    if rule is None:
        raise ValueError("unknown_learning_evidence_obligation")
    rule_digest = semantic_digest(rule.model_dump(mode="json"))
    signature = learning_evidence_signature(
        evidence,
        obligation_id,
        signing_key=signing_key,
        key_id=key_id,
        policy_epoch=policy.policy_epoch,
        policy_digest=policy.policy_digest,
        rule_digest=rule_digest,
    )
    return evidence.model_copy(
        update={
            "detail": {
                **evidence.detail,
                "obligation_authentication_tags": {
                    obligation_id: {
                        "algorithm": "ed25519",
                        "key_id": key_id,
                        "policy_epoch": policy.policy_epoch,
                        "policy_digest": policy.policy_digest,
                        "rule_digest": rule_digest,
                        "signature": signature,
                    }
                },
            }
        }
    )


def encoded_public_key(signing_key: Ed25519PrivateKey) -> str:
    """Produce the public-key configuration form without exposing the private key."""

    raw = signing_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return base64.b64encode(raw).decode("ascii")
