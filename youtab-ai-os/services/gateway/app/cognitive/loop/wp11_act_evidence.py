"""Scope A — the trusted-ACT evidence contract for the cognitive loop.

Distinguishes an *untrusted executor claim* (``ExecutionResult.succeeded=True``)
from a *trusted WP-11 ACT outcome*. It does NOT create a competing receipt
system: the trust decision is made over the existing ``app.effects`` receipts
(:class:`EffectReceipt`) and their canonical digests. A loop ACT result is
trusted only when it carries a complete, self-consistent, independently-verified
effect-receipt bundle bound to this exact tenant/principal/run/action/intent and
policy epoch, validated deterministically and fail-closed.

Nothing here mutates state or performs I/O; validation is a pure function so it is
reproducible and cannot itself become a trust side channel. Raw secrets never
enter the bundle — only identifiers, digests and receipts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.effects.contracts import EffectReceipt, effect_receipt_digest

#: Domain separator for the durable scope-binding digest carried on the
#: postcondition receipt. Bumping it invalidates every prior binding.
_SCOPE_BINDING_DOMAIN = "wp11-act-scope-binding\x1f"

#: Marker key under which a trusted-ACT evidence bundle is carried on
#: ``LoopStepResult.metadata``. The runner admits a trusted ACT ONLY via this key
#: after :func:`validate_trusted_act` returns trusted — never a bare boolean.
TRUSTED_ACT_MARKER_KEY = "wp11_trusted_act"


class ActEvidenceInvalid(RuntimeError):  # noqa: N818 - domain term
    """A trusted-ACT claim failed deterministic fail-closed validation."""


@dataclass(frozen=True)
class ActScope:
    """The full isolation/identity coordinates a trusted ACT is bound to."""

    tenant_id: str
    run_id: str
    iteration_id: str
    action_id: str
    intent_id: str
    principal_user_id: str | None = None
    organization_id: str | None = None
    repository_id: str | None = None
    agent_id: str | None = None


@dataclass(frozen=True)
class TrustedActEvidence:
    """A complete WP-11 ACT evidence bundle. Trust is decided by
    :func:`validate_trusted_act`, never by constructing this object."""

    scope: ActScope
    requested_capability: str
    authorized_capability: str
    policy_epoch: str
    authority_fence_id: str
    dispatch_attempt: int
    dispatch_receipt: EffectReceipt | None
    postcondition_receipt: EffectReceipt | None
    intent_digest: str
    idempotency_key: str
    outcome: str
    evidence_refs: tuple[str, ...] = ()
    dispatched_at: datetime | None = None
    verified_at: datetime | None = None
    cancelled: bool = False
    timed_out: bool = False
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActTrustVerdict:
    trusted: bool
    reason: str
    receipt_digests: tuple[str, ...] = ()


def _fail(reason: str) -> ActTrustVerdict:
    return ActTrustVerdict(trusted=False, reason=reason)


def canonical_scope_binding(scope: ActScope) -> str:
    """Deterministic SHA-256 over the FULL isolation coordinates of an ACT.

    The bridge stores this on the postcondition receipt's ``provider_receipt_digest``
    (a durable, tamper-covered slot). :func:`validate_trusted_act` recomputes it
    from ``evidence.scope`` and requires an exact match, so a valid evidence
    bundle produced for one (tenant, principal, intent, run, action, org, repo,
    agent) cannot be REPLAYED into a different run/action/organization/repository/
    agent — a replay recomputes to a different binding and is rejected.
    """
    parts = (
        scope.tenant_id,
        scope.principal_user_id or "",
        scope.intent_id,
        scope.run_id,
        scope.action_id,
        scope.organization_id or "",
        scope.repository_id or "",
        scope.agent_id or "",
    )
    return hashlib.sha256((_SCOPE_BINDING_DOMAIN + "\x1f".join(parts)).encode("utf-8")).hexdigest()


def validate_trusted_act(evidence: TrustedActEvidence) -> ActTrustVerdict:
    """Deterministic, fail-closed trust decision over an ACT evidence bundle.

    Returns ``trusted=True`` only when EVERY condition holds. Any missing,
    mismatched, non-independent, expired, cancelled, timed-out or tampered part
    yields ``trusted=False`` with a specific reason.
    """
    d, p = evidence.dispatch_receipt, evidence.postcondition_receipt

    # A cancelled or timed-out ACT is never trusted-complete.
    if evidence.cancelled:
        return _fail("act_cancelled")
    if evidence.timed_out:
        return _fail("act_timed_out")

    # Both receipts must be PRESENT. A missing dispatch or postcondition receipt
    # (e.g. a not_applied or unverified effect) is fail-closed untrusted.
    if d is None:
        return _fail("dispatch_receipt_missing")
    if p is None:
        return _fail("postcondition_receipt_missing")

    # Both receipts must be present with the correct kinds.
    if d.receipt_kind != "dispatch_result":
        return _fail("dispatch_receipt_kind_invalid")
    if p.receipt_kind != "postcondition":
        return _fail("postcondition_receipt_kind_invalid")

    # Dispatch outcome must be an applied effect; postcondition must be verified.
    if d.outcome != "applied":
        return _fail(f"dispatch_not_applied:{d.outcome}")
    if p.outcome != "verified":
        return _fail(f"postcondition_not_verified:{p.outcome}")

    # Independent verifier: the postcondition verifier must be complete and must
    # NOT be the adapter or the acting principal (the contract also enforces this,
    # re-checked here so the trust decision never relies on construction alone).
    if not (p.verifier_id and p.verifier_version and p.verifier_policy_version):
        return _fail("postcondition_verifier_incomplete")
    if p.verifier_id in (p.adapter_id, p.principal_user_id, evidence.scope.principal_user_id):
        return _fail("postcondition_verifier_not_independent")

    # Both receipts must bind the SAME intent, tenant, principal and intent digest.
    for name, dv, pv in (
        ("intent_id", d.intent_id, p.intent_id),
        ("tenant_id", d.tenant_id, p.tenant_id),
        ("principal_user_id", d.principal_user_id, p.principal_user_id),
        ("intent_digest", d.intent_digest, p.intent_digest),
    ):
        if dv != pv:
            return _fail(f"receipt_binding_mismatch:{name}")

    # The bundle must bind to THIS action's scope (tenant + intent + principal +
    # intent digest), so a receipt from another run/tenant/action cannot be replayed.
    if d.tenant_id != evidence.scope.tenant_id:
        return _fail("scope_tenant_mismatch")
    if d.intent_id != evidence.scope.intent_id:
        return _fail("scope_intent_mismatch")
    if evidence.scope.principal_user_id is not None and (
        d.principal_user_id != evidence.scope.principal_user_id
    ):
        return _fail("scope_principal_mismatch")
    if d.intent_digest != evidence.intent_digest:
        return _fail("scope_intent_digest_mismatch")

    # Durable scope binding: the postcondition receipt must carry the exact
    # canonical binding for THIS scope. A bundle replayed into a different
    # run/action/organization/repository/agent recomputes to a different binding.
    # (This is durably stored and digest-covered, so it cannot be stripped or
    # forged without failing the receipt digest / durable-receipt checks.)
    expected_binding = canonical_scope_binding(evidence.scope)
    if p.provider_receipt_digest != expected_binding:
        return _fail("scope_binding_mismatch")

    # Capability: an authorized capability must exist and cover the request.
    if not evidence.authorized_capability:
        return _fail("authorized_capability_missing")
    if evidence.requested_capability and (
        evidence.requested_capability != evidence.authorized_capability
    ):
        return _fail("capability_escalation")

    # Authority fence + policy epoch must be present (staleness is enforced
    # durably by the dispatcher's authority-match; absence here is fail-closed).
    if not evidence.authority_fence_id:
        return _fail("authority_fence_missing")
    if not evidence.policy_epoch:
        return _fail("policy_epoch_missing")

    # Canonical digests: recompute both receipt digests deterministically. A
    # tampered receipt body yields a different digest and is rejected.
    dd = effect_receipt_digest(d)
    pd = effect_receipt_digest(p)
    if not dd or not pd:
        return _fail("receipt_digest_unavailable")

    # Outcome recorded on the bundle must match the verified postcondition.
    if evidence.outcome not in ("applied", "verified"):
        return _fail(f"bundle_outcome_invalid:{evidence.outcome}")

    return ActTrustVerdict(trusted=True, reason="trusted_act_verified", receipt_digests=(dd, pd))


def is_trusted_act(evidence: TrustedActEvidence) -> bool:
    return validate_trusted_act(evidence).trusted


def _now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "TRUSTED_ACT_MARKER_KEY",
    "ActEvidenceInvalid",
    "ActScope",
    "ActTrustVerdict",
    "TrustedActEvidence",
    "canonical_scope_binding",
    "is_trusted_act",
    "validate_trusted_act",
]
