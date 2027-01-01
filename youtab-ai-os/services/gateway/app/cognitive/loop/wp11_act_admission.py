"""WP-11 Scope C — trusted ACT admission at the runner aggregation boundary.

The loop runner unconditionally quarantines a legacy ACT success
(``legacy_execution_success_quarantined``) because an executor's
``succeeded=True`` proves nothing. This module adds the *second* path: a fully
validated, receipt-bearing, durably-bound trusted ACT is admitted instead of
quarantined.

The admission decision is made HERE, over evidence — never over a boolean the
ACT step supplied. Concretely:

1. The trusted-ACT evidence bundle is read from the step result's metadata
   marker (:data:`TRUSTED_ACT_MARKER_KEY`). A missing/ill-typed marker → legacy
   quarantine.
2. :func:`validate_trusted_act` is re-run here (the runner does not trust the
   bridge's verdict field).
3. Every receipt digest in the bundle is confirmed to exist DURABLY in
   ``effect_receipts`` (bound to this tenant), so a self-consistent but fabricated
   bundle that never went through the dispatcher cannot be admitted.

Any failure is fail-closed: the result stays quarantined and an audit reason is
returned. There is no flag that shortcuts these three checks.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.cognitive.loop.wp11_act_evidence import (
    TRUSTED_ACT_MARKER_KEY,
    TrustedActEvidence,
    validate_trusted_act,
)
from app.effects.contracts import effect_receipt_digest
from app.effects.db_models import EffectReceiptRow
from sqlalchemy import select
from sqlalchemy.orm import Session


@dataclass(frozen=True)
class ActAdmissionDecision:
    """Outcome of the runner's trusted-ACT admission check."""

    admitted: bool
    reason: str
    receipt_digests: tuple[str, ...] = ()


def _durable_digests_present(db: Session, *, tenant_id: str, digests: tuple[str, ...]) -> bool:
    """Confirm every trusted digest is a real persisted receipt for this tenant."""
    if not digests:
        return False
    rows = (
        db.execute(
            select(EffectReceiptRow.evidence_digest).where(
                EffectReceiptRow.tenant_id == tenant_id,
                EffectReceiptRow.evidence_digest.in_(list(digests)),
            )
        )
        .scalars()
        .all()
    )
    return set(digests).issubset(set(rows))


def evaluate_act_admission(
    db: Session, metadata: dict, *, expected_iteration_id: str | None = None
) -> ActAdmissionDecision:
    """Decide whether a legacy-quarantinable ACT result is instead a trusted ACT.

    ``metadata`` is the ACT :class:`LoopStepResult.metadata`. Returns an
    :class:`ActAdmissionDecision`; ``admitted`` is ``True`` only when the marker
    carries a bundle that (a) re-validates as trusted here, (b) is bound to the
    current iteration, and (c) is backed by durable receipts. Everything else is
    fail-closed not-admitted.

    ``expected_iteration_id`` (supplied by the runner as ``ctx.iteration_id``)
    binds the bundle to THIS iteration. Without it, a verbatim, fully-valid,
    durably-backed bundle produced in run A could be replayed into run B's ACT
    metadata — the scope binding only defeats *relabeling* a bundle, not a
    verbatim cross-iteration replay. This closes that hole.
    """
    marker = metadata.get(TRUSTED_ACT_MARKER_KEY) if isinstance(metadata, dict) else None
    if marker is None:
        return ActAdmissionDecision(False, "trusted_act_marker_absent")
    if not isinstance(marker, TrustedActEvidence):
        return ActAdmissionDecision(False, "trusted_act_marker_malformed")

    if expected_iteration_id is not None and (marker.scope.iteration_id != expected_iteration_id):
        return ActAdmissionDecision(False, "trusted_act_iteration_mismatch")

    verdict = validate_trusted_act(marker)
    if not verdict.trusted:
        return ActAdmissionDecision(False, f"trusted_act_invalid:{verdict.reason}")

    # Bind the verdict to durable receipts: recompute the two receipt digests and
    # require them to exist in effect_receipts for this tenant. A fabricated
    # bundle that never went through the dispatcher fails here.
    d = marker.dispatch_receipt
    p = marker.postcondition_receipt
    if d is None or p is None:  # defensive; validate_trusted_act already guards
        return ActAdmissionDecision(False, "trusted_act_missing_receipt")
    digests = (effect_receipt_digest(d), effect_receipt_digest(p))
    if not _durable_digests_present(db, tenant_id=marker.scope.tenant_id, digests=digests):
        return ActAdmissionDecision(False, "trusted_act_receipts_not_durable")

    return ActAdmissionDecision(True, "trusted_act_admitted", receipt_digests=digests)


__all__ = ["ActAdmissionDecision", "evaluate_act_admission"]
