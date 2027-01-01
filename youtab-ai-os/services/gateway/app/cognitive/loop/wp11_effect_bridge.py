"""WP-11 Scope B — Cognitive Loop ↔ verified-effect bridge.

The cognitive loop's ACT step must not trust an executor's ``succeeded=True``.
This module drives the REAL :class:`app.effects.dispatcher.EffectDispatcher` for
an ACT and then assembles a :class:`TrustedActEvidence` bundle (Scope A) from the
**durable** effect receipts, so ACT trust is decided by
:func:`app.cognitive.loop.wp11_act_evidence.validate_trusted_act` over persisted,
tamper-checked, independently-verified evidence.

Design constraints honoured here:

* No effects logic is duplicated. Dispatch, leasing, watermarking, idempotency,
  authority-matching and the dispatch receipt are the dispatcher's job. This
  module only *reads* the durable rows it produced and adds the one thing the
  dispatcher deliberately never does — an **independent postcondition
  verification** (`EffectDispatchResult.independently_verified` is
  ``Literal[False]``).
* Receipts are reconstructed from durable rows and their canonical digest is
  re-checked against the stored ``evidence_digest``; a mutated row fails closed.
* The postcondition verifier is genuinely independent: its identity may not be
  the adapter or the acting principal, and it re-reads durable state rather than
  trusting the adapter's in-memory claim.
* Fail-closed everywhere: a refused dispatch, a not-applied effect, a rejected or
  inconclusive postcondition, a missing row or a tampered digest all yield an
  untrusted ACT — never an exception swallowed into success.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from app.cognitive.loop.wp11_act_evidence import (
    ActScope,
    ActTrustVerdict,
    TrustedActEvidence,
    canonical_scope_binding,
    validate_trusted_act,
)
from app.effects.contracts import EffectReceipt, effect_receipt_digest
from app.effects.db_models import EffectAttemptRow, EffectIntentRow, EffectReceiptRow
from app.effects.dispatcher import EffectDispatcher, EffectDispatchRefused, EffectDispatchResult
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker


class EffectBridgeError(RuntimeError):
    """A durable-state inconsistency the bridge refuses to interpret as trust."""


def _now() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# Durable row -> EffectReceipt reconstruction (with tamper check).
# ---------------------------------------------------------------------------


def reconstruct_receipt(
    row: EffectReceiptRow,
    *,
    principal_user_id: str,
    intent_digest: str,
    attempt_number: int,
) -> EffectReceipt:
    """Rebuild the canonical :class:`EffectReceipt` from its durable row and
    verify the recomputed digest equals the stored ``evidence_digest``.

    ``principal_user_id``/``intent_digest``/``attempt_number`` are not stored on
    the receipt row; they are supplied from the intent/attempt rows so the
    reconstruction is exact. Any mismatch fails closed.
    """
    observed_at = row.observed_at
    if observed_at.tzinfo is None or observed_at.utcoffset() is None:
        # The column is timezone-aware; some drivers (e.g. SQLite) return naive
        # UTC values. Restore UTC without shifting the instant, so the recomputed
        # digest matches the value the dispatcher persisted.
        observed_at = observed_at.replace(tzinfo=UTC)
    receipt = EffectReceipt(
        receipt_id=str(row.id),
        intent_id=str(row.intent_id),
        tenant_id=str(row.tenant_id),
        principal_user_id=principal_user_id,
        intent_digest=intent_digest,
        attempt_number=int(attempt_number),
        receipt_number=int(row.receipt_number),
        receipt_kind=str(row.receipt_kind),
        outcome=str(row.outcome),
        adapter_id=str(row.adapter_name),
        adapter_version=str(row.adapter_version),
        provider_effect_ref_digest=(
            str(row.provider_operation_ref_digest)
            if row.provider_operation_ref_digest is not None
            else None
        ),
        provider_receipt_digest=(
            str(row.provider_receipt_digest) if row.provider_receipt_digest is not None else None
        ),
        observation_digest=str(row.observation_digest),
        verifier_id=str(row.verifier_name) if row.verifier_name is not None else None,
        verifier_version=str(row.verifier_version) if row.verifier_version is not None else None,
        verifier_policy_version=(
            str(row.verifier_policy_version) if row.verifier_policy_version is not None else None
        ),
        observed_at=observed_at,
    )
    recomputed = effect_receipt_digest(receipt)
    if recomputed != str(row.evidence_digest):
        raise EffectBridgeError("effect_receipt_digest_tampered")
    return receipt


# ---------------------------------------------------------------------------
# Independent postcondition verification.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PostconditionJudgement:
    """An independent verifier's judgement of whether the effect truly applied."""

    outcome: str  # "verified" | "rejected" | "inconclusive"
    verifier_id: str
    verifier_version: str
    verifier_policy_version: str
    observation_digest: str
    detail: str = ""


class PostconditionVerifier(Protocol):
    """Re-verifies an applied effect from durable state, independently of the
    adapter that dispatched it. Implementations MUST NOT trust the adapter's
    in-memory claim and MUST NOT share identity with the adapter or principal."""

    def verify(
        self,
        db: Session,
        *,
        intent: EffectIntentRow,
        attempt: EffectAttemptRow,
        dispatch_receipt: EffectReceipt,
    ) -> PostconditionJudgement: ...


@dataclass(frozen=True)
class DurableStatePostconditionVerifier:
    """Reference independent verifier.

    It confirms the effect by re-reading the durable attempt/receipt watermark
    written by the dispatcher — not the adapter return value. The effect is
    ``verified`` only when the durable attempt is closed against exactly this
    dispatch receipt with a terminal ``applied`` outcome. A durable
    ``not_applied`` is ``rejected``; anything indeterminate (open attempt,
    terminal-receipt mismatch, unknown outcome) is ``inconclusive`` — never
    silently upgraded to verified.
    """

    verifier_id: str
    verifier_version: str = "1.0"
    verifier_policy_version: str = "wp11-postcondition-v1"

    def verify(
        self,
        db: Session,
        *,
        intent: EffectIntentRow,
        attempt: EffectAttemptRow,
        dispatch_receipt: EffectReceipt,
    ) -> PostconditionJudgement:
        # Independence is a hard precondition, re-checked at run time.
        if self.verifier_id in (str(intent.adapter_id), str(intent.principal_user_id)):
            raise EffectBridgeError("postcondition_verifier_not_independent")

        # Re-read the durable attempt fresh from the database (do not trust the
        # in-memory row handed in, and never the adapter observation).
        fresh = db.execute(
            select(EffectAttemptRow).where(EffectAttemptRow.id == str(attempt.id))
        ).scalar_one_or_none()
        if fresh is None:
            outcome, detail = "inconclusive", "attempt_row_absent"
        elif str(fresh.terminal_outcome or "") == "not_applied":
            outcome, detail = "rejected", "durable_terminal_not_applied"
        elif (
            str(fresh.state) == "closed"
            and str(fresh.terminal_receipt_id or "") == dispatch_receipt.receipt_id
            and str(fresh.terminal_outcome or "") == "applied"
            and dispatch_receipt.outcome == "applied"
        ):
            outcome, detail = "verified", "durable_applied_watermark_matches_receipt"
        else:
            outcome, detail = "inconclusive", "durable_state_indeterminate"

        observation = "|".join(
            (
                "wp11-postcondition",
                str(intent.id),
                dispatch_receipt.receipt_id,
                outcome,
                detail,
            )
        )
        import hashlib

        digest = hashlib.sha256(observation.encode("utf-8")).hexdigest()
        return PostconditionJudgement(
            outcome=outcome,
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            verifier_policy_version=self.verifier_policy_version,
            observation_digest=digest,
            detail=detail,
        )


#: Stable namespace for deterministic postcondition-receipt ids. A replay of the
#: same (attempt, judgement) recomputes the SAME id, so it reuses the existing
#: durable receipt instead of minting a duplicate authoritative row.
_POSTCONDITION_RECEIPT_NS = uuid.uuid5(uuid.NAMESPACE_URL, "wp11-postcondition-receipt-v1")


def postcondition_receipt_id(attempt_id: str, observation_digest: str) -> str:
    """Deterministic id for a postcondition receipt.

    The identity is ``(attempt_id, "postcondition", observation_digest)``. The
    observation digest already binds the intent, dispatch receipt, outcome and
    verifier detail, so the same independent verification of the same attempt maps
    to exactly one receipt id — replay is idempotent, never a second receipt.
    """
    return str(
        uuid.uuid5(_POSTCONDITION_RECEIPT_NS, f"{attempt_id}|postcondition|{observation_digest}")
    )


def append_postcondition_receipt(
    db: Session,
    *,
    intent: EffectIntentRow,
    attempt: EffectAttemptRow,
    judgement: PostconditionJudgement,
    scope_binding_digest: str | None = None,
) -> EffectReceipt:
    """Persist an independent postcondition receipt and return its canonical
    :class:`EffectReceipt`. The receipt row is the durable record; the returned
    model is what the trust decision is made over.

    **Idempotent.** The receipt id is deterministic
    (:func:`postcondition_receipt_id`), so a re-driven ACT (crash retry, at-least-
    once redelivery) that produces the same independent judgement reuses the
    existing durable receipt rather than minting a duplicate authoritative row. A
    concurrent double-insert loses the unique-id race and also resolves to the one
    persisted receipt. This is the only authoritative postcondition receipt for the
    attempt.

    ``scope_binding_digest`` (when supplied) is the canonical
    :func:`app.cognitive.loop.wp11_act_evidence.canonical_scope_binding` of the
    ACT scope. It is stored on ``provider_receipt_digest`` — a durable,
    digest-covered slot — so the postcondition receipt is bound to the exact
    run/action/organization/repository/agent and cannot be replayed elsewhere.
    """
    receipt_id = postcondition_receipt_id(str(attempt.id), judgement.observation_digest)

    def _reuse(row: EffectReceiptRow) -> EffectReceipt:
        return reconstruct_receipt(
            row,
            principal_user_id=str(intent.principal_user_id),
            intent_digest=str(intent.intent_digest),
            attempt_number=int(attempt.attempt_number),
        )

    existing = db.execute(
        select(EffectReceiptRow).where(EffectReceiptRow.id == receipt_id)
    ).scalar_one_or_none()
    if existing is not None:
        # Replay: the receipt already exists. Return the persisted one, tamper-
        # checked by reconstruct_receipt — no second authoritative row is written.
        return _reuse(existing)

    observed_at = _now()
    receipt = EffectReceipt(
        receipt_id=receipt_id,
        intent_id=str(intent.id),
        tenant_id=str(intent.tenant_id),
        principal_user_id=str(intent.principal_user_id),
        intent_digest=str(intent.intent_digest),
        attempt_number=int(attempt.attempt_number),
        receipt_number=2,
        receipt_kind="postcondition",
        outcome=judgement.outcome,
        adapter_id=str(intent.adapter_id),
        adapter_version=str(intent.adapter_version),
        provider_receipt_digest=scope_binding_digest,
        observation_digest=judgement.observation_digest,
        verifier_id=judgement.verifier_id,
        verifier_version=judgement.verifier_version,
        verifier_policy_version=judgement.verifier_policy_version,
        observed_at=observed_at,
    )
    row = EffectReceiptRow(
        id=receipt_id,
        attempt_id=str(attempt.id),
        intent_id=str(intent.id),
        tenant_id=str(intent.tenant_id),
        receipt_kind="postcondition",
        outcome=judgement.outcome,
        adapter_name=str(intent.adapter_id),
        adapter_version=str(intent.adapter_version),
        receipt_number=2,
        provider_operation_ref=None,
        provider_operation_ref_digest=None,
        provider_receipt_digest=scope_binding_digest,
        observation_digest=judgement.observation_digest,
        evidence_digest=effect_receipt_digest(receipt),
        verifier_name=judgement.verifier_id,
        verifier_version=judgement.verifier_version,
        verifier_policy_version=judgement.verifier_policy_version,
        observed_at=observed_at,
        created_at=observed_at,
    )
    try:
        with db.begin_nested():
            db.add(row)
            db.flush()
    except IntegrityError:
        # Concurrent writer inserted the same deterministic id first. Reuse it.
        again = db.execute(
            select(EffectReceiptRow).where(EffectReceiptRow.id == receipt_id)
        ).scalar_one_or_none()
        if again is None:  # pragma: no cover — the unique violation implies a row
            raise
        return _reuse(again)
    return receipt


# ---------------------------------------------------------------------------
# The bridge.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrustedActBridgeResult:
    """The outcome of driving a real verified effect for one ACT."""

    trusted: bool
    verdict: ActTrustVerdict
    evidence: TrustedActEvidence | None
    dispatch_result: EffectDispatchResult | None
    refusal_reason: str | None = None


class ActEffectBridge:
    """Drives the real WP-11 dispatcher for a loop ACT and produces a trusted
    (or fail-closed untrusted) ACT verdict backed by durable receipts."""

    def __init__(
        self,
        *,
        dispatcher: EffectDispatcher,
        verifier: PostconditionVerifier,
        session_factory: sessionmaker,
    ) -> None:
        self._dispatcher = dispatcher
        self._verifier = verifier
        self._session_factory = session_factory

    def dispatch_and_verify(
        self,
        *,
        scope: ActScope,
        worker_id: str,
        requested_capability: str,
        authorized_capability: str,
        policy_epoch: str,
        authority_fence_id: str,
        lease_seconds: int = 60,
    ) -> TrustedActBridgeResult:
        # 1. Real dispatch. A refusal is fail-closed untrusted, never raised
        #    into the loop as an error that could be mistaken for success.
        try:
            result = self._dispatcher.dispatch(
                tenant_id=scope.tenant_id,
                intent_id=scope.intent_id,
                worker_id=worker_id,
                lease_seconds=lease_seconds,
            )
        except EffectDispatchRefused as exc:
            verdict = ActTrustVerdict(trusted=False, reason=f"dispatch_refused:{exc}")
            return TrustedActBridgeResult(
                trusted=False,
                verdict=verdict,
                evidence=None,
                dispatch_result=None,
                refusal_reason=str(exc),
            )

        # 2. Reconstruct durable evidence and run the independent verifier.
        with self._session_factory() as db:
            intent = db.execute(
                select(EffectIntentRow).where(EffectIntentRow.id == scope.intent_id)
            ).scalar_one_or_none()
            attempt = db.execute(
                select(EffectAttemptRow).where(EffectAttemptRow.id == result.attempt_id)
            ).scalar_one_or_none()
            receipt_row = db.execute(
                select(EffectReceiptRow).where(EffectReceiptRow.id == result.receipt_id)
            ).scalar_one_or_none()
            if intent is None or attempt is None or receipt_row is None:
                verdict = ActTrustVerdict(trusted=False, reason="durable_evidence_missing")
                return TrustedActBridgeResult(
                    trusted=False, verdict=verdict, evidence=None, dispatch_result=result
                )

            dispatch_receipt = reconstruct_receipt(
                receipt_row,
                principal_user_id=str(intent.principal_user_id),
                intent_digest=str(intent.intent_digest),
                attempt_number=int(attempt.attempt_number),
            )

            postcondition_receipt: EffectReceipt | None = None
            if result.outcome == "applied":
                judgement = self._verifier.verify(
                    db, intent=intent, attempt=attempt, dispatch_receipt=dispatch_receipt
                )
                postcondition_receipt = append_postcondition_receipt(
                    db,
                    intent=intent,
                    attempt=attempt,
                    judgement=judgement,
                    scope_binding_digest=canonical_scope_binding(scope),
                )
                db.commit()

            bundle_outcome = (
                "verified"
                if postcondition_receipt is not None and postcondition_receipt.outcome == "verified"
                else result.outcome
            )
            evidence = TrustedActEvidence(
                scope=scope,
                requested_capability=requested_capability,
                authorized_capability=authorized_capability,
                policy_epoch=policy_epoch,
                authority_fence_id=authority_fence_id,
                dispatch_attempt=int(attempt.attempt_number),
                dispatch_receipt=dispatch_receipt,
                postcondition_receipt=postcondition_receipt,
                intent_digest=str(intent.intent_digest),
                idempotency_key=str(intent.idempotency_key),
                outcome=bundle_outcome,
                dispatched_at=dispatch_receipt.observed_at,
                verified_at=(postcondition_receipt.observed_at if postcondition_receipt else None),
            )

        verdict = validate_trusted_act(evidence)
        return TrustedActBridgeResult(
            trusted=verdict.trusted,
            verdict=verdict,
            evidence=evidence,
            dispatch_result=result,
        )


__all__ = [
    "ActEffectBridge",
    "DurableStatePostconditionVerifier",
    "EffectBridgeError",
    "PostconditionJudgement",
    "PostconditionVerifier",
    "TrustedActBridgeResult",
    "append_postcondition_receipt",
    "postcondition_receipt_id",
    "reconstruct_receipt",
]
