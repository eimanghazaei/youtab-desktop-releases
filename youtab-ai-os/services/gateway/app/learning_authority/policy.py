"""Versioned policy inputs for deterministic Learning authority decisions."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import ID_PATTERN, semantic_digest


def learning_evidence_signature_material(
    evidence: Any,
    obligation_id: str,
    *,
    key_id: str,
    policy_epoch: str,
    policy_digest: str,
    rule_digest: str,
) -> dict[str, Any]:
    """Return the one canonical payload shared by signer and verifier."""

    detail = dict(evidence.detail)
    detail.pop("obligation_authentication_tags", None)
    return {
        "obligation_id": obligation_id,
        "key_id": key_id,
        "policy_epoch": policy_epoch,
        "policy_digest": policy_digest,
        "rule_digest": rule_digest,
        "evidence_id": evidence.evidence_id,
        "tenant_id": evidence.tenant_id,
        "candidate_id": evidence.candidate_id,
        "evidence_type": evidence.evidence_type,
        "epistemic_class": evidence.epistemic_class,
        "source_ref": evidence.source_ref,
        "source_digest": evidence.source_digest,
        "issuer_type": evidence.issuer_type,
        "issuer_id": evidence.issuer_id,
        "rights_basis": evidence.rights_basis,
        "consent_ref": evidence.consent_ref,
        "evidence_digest": evidence.evidence_digest,
        "observed_at": evidence.observed_at.isoformat(),
        "valid_until": evidence.valid_until.isoformat() if evidence.valid_until else None,
        "detail": detail,
    }


def authenticated_learning_evidence_resolver(
    *, keyring: dict[str, Ed25519PublicKey], policy: LearningPolicy
) -> EvidenceResolver:
    rules = {rule.obligation_id: rule for rule in policy.obligation_evidence_rules}

    def resolve(evidence: Any, obligation_id: str) -> bool:
        detail = evidence.detail
        if not isinstance(detail, dict):
            return False
        if detail.get("passed") is not True:
            return False
        obligations = detail.get("obligations")
        if not isinstance(obligations, list) or obligation_id not in obligations:
            return False
        tags = detail.get("obligation_authentication_tags")
        envelope = tags.get(obligation_id) if isinstance(tags, dict) else None
        if not isinstance(envelope, dict):
            return False
        key_id = envelope.get("key_id")
        supplied = envelope.get("signature")
        if (
            not isinstance(key_id, str)
            or key_id not in keyring
            or not isinstance(supplied, str)
            or envelope.get("algorithm") != "ed25519"
            or envelope.get("policy_epoch") != policy.policy_epoch
            or envelope.get("policy_digest") != policy.policy_digest
        ):
            return False
        rule = rules.get(obligation_id)
        rule_digest = semantic_digest(rule.model_dump(mode="json")) if rule else ""
        if envelope.get("rule_digest") != rule_digest:
            return False
        try:
            signature = base64.b64decode(supplied, validate=True)
            if len(signature) != 64:
                return False
            material = learning_evidence_signature_material(
                evidence,
                obligation_id,
                key_id=key_id,
                policy_epoch=policy.policy_epoch,
                policy_digest=policy.policy_digest,
                rule_digest=rule_digest,
            )
            keyring[key_id].verify(signature, semantic_digest(material).encode())
        except (InvalidSignature, ValueError, TypeError, binascii.Error):
            return False
        return True

    return resolve


class ObligationEvidenceRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    obligation_id: str = Field(pattern=ID_PATTERN, max_length=96)
    evidence_types: tuple[str, ...] = Field(min_length=1)
    epistemic_classes: tuple[str, ...] = Field(min_length=1)
    issuer_types: tuple[str, ...] = Field(min_length=1)
    source_prefixes: tuple[str, ...] = Field(min_length=1)


class LearningPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    policy_epoch: str = Field(pattern=ID_PATTERN, max_length=96)
    required_obligation_ids: tuple[str, ...] = Field(min_length=1)
    obligation_evidence_rules: tuple[ObligationEvidenceRule, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def stable(self) -> LearningPolicy:
        if self.required_obligation_ids != tuple(sorted(set(self.required_obligation_ids))):
            raise ValueError("required_obligation_ids_must_be_unique_and_sorted")
        rule_ids = tuple(rule.obligation_id for rule in self.obligation_evidence_rules)
        if rule_ids != self.required_obligation_ids:
            raise ValueError("obligation_evidence_rules_must_exactly_match_required_obligations")
        return self

    @property
    def obligation_set_digest(self) -> str:
        # This persisted field is the evaluation-to-eligibility policy fence.
        # Binding only the obligation names lets changed evidence rules reuse a
        # PASS evaluation under the same epoch.  Include the complete immutable
        # policy digest so the existing schema carries the stronger contract
        # without a lossy migration or an epoch-hygiene assumption.
        return semantic_digest(
            {
                "required_obligation_ids": self.required_obligation_ids,
                "policy_digest": self.policy_digest,
            }
        )

    @property
    def policy_digest(self) -> str:
        """Bind receipts to every policy field, independent of epoch hygiene."""

        return semantic_digest(self.model_dump(mode="json"))


RightsResolver = Callable[[str, str], bool]
EvidenceResolver = Callable[[Any, str], bool]


def require_current_rights(resolver: RightsResolver, tenant_id: str, candidate_id: str) -> None:
    if not resolver(tenant_id, candidate_id):
        raise PermissionError("candidate_rights_not_current")
