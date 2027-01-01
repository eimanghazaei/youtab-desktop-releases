"""WP-11 — production provenance for VERIFY signals.

The VERIFY phase must fuse verifier signals whose authority originates from the
**trusted ACT evidence** the runner admitted, never from caller- or test-seeded
``goal_context``. The runner admits an ACT as trusted only after re-validating a
receipt-bearing, durably-bound WP-11 evidence bundle
(:func:`app.cognitive.loop.wp11_act_admission.evaluate_act_admission`). This module
turns that trusted, independently-verified ACT outcome into the
:class:`VerifierSignal` dict(s) the VERIFY step fuses, so verification authority on
the production path is derived from durable effect evidence with explicit
tenant/run/subject binding — not arbitrary input.

Nothing here decides trust: it re-runs :func:`validate_trusted_act` (defence in
depth) and refuses to emit any signal for an ACT that is not durably trusted, so a
non-trusted or malformed ACT yields *no* production signal and VERIFY fails closed.
"""

from __future__ import annotations

from typing import Any

from app.cognitive.loop.wp11_act_evidence import (
    TRUSTED_ACT_MARKER_KEY,
    TrustedActEvidence,
    validate_trusted_act,
)
from app.effects.contracts import effect_receipt_digest

#: ACT ``LoopStepResult.metadata`` keys the runner stamps on a trusted admission.
TRUSTED_ADMISSION_KEY = "wp11_act_admission"
RECEIPT_DIGESTS_KEY = "wp11_receipt_digests"

#: The VerifierKind a trusted-ACT postcondition maps to: an independent
#: durable-state re-verification of an applied effect.
_POSTCONDITION_VERIFIER_KIND = "state"


def act_effect_reached(act_result: Any) -> bool:
    """Whether this iteration reached a completed ACT effect.

    ``True`` when the ACT step is SUCCEEDED (a trusted effect was applied and
    admitted this iteration) or SKIPPED (a trusted effect was applied and admitted
    in a prior attempt this iteration is resuming). Either way an effect exists, so
    completion is evidence-gated. A missing ACT result, or any non-terminal/failed
    ACT (a failed ACT stalls the iteration before completion is ever considered),
    is ``False``.

    This is the runner's ``evidence_required`` signal: it is derived from the step
    outcome the runner itself produced, never from a marker a step supplied.
    """
    if act_result is None:
        return False
    from app.cognitive.loop.models import LoopStepName, LoopStepStatus

    if getattr(act_result, "step", None) is not LoopStepName.ACT:
        return False
    return act_result.status in (LoopStepStatus.SUCCEEDED, LoopStepStatus.SKIPPED)


def derive_verify_signals_from_act(act_result: Any) -> list[dict] | None:
    """Derive production VERIFY signals from a trusted-ACT result, or ``None``.

    Returns a list of ``VerifierSignal`` dicts (the shape
    :class:`app.cognitive.loop.steps.verify.VerifyStepImpl` parses) when — and only
    when — the ACT result carries a durably-admitted, re-validated trusted evidence
    bundle. The single derived signal is a ``required`` ``STATE`` PASS whose
    ``evidence_ref`` is the durable postcondition receipt digest — a resolvable
    pointer to the independent verification that the effect truly applied.

    Returns ``None`` (no derivable signal) for a SKIPPED/resumed ACT (its evidence
    lives in the durable fence, reconstructed via :meth:`VerifyPhase.resume`, not in
    the step metadata) or any ACT that is not admitted-trusted here. A ``None``
    return with :func:`act_effect_reached` ``True`` is fail-closed: VERIFY records a
    ``required`` marker it cannot satisfy from fresh evidence and completion is
    withheld.
    """
    if act_result is None:
        return None
    metadata = getattr(act_result, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    if metadata.get(TRUSTED_ADMISSION_KEY) != "trusted":
        return None
    evidence = metadata.get(TRUSTED_ACT_MARKER_KEY)
    if not isinstance(evidence, TrustedActEvidence):
        return None
    # Defence in depth: never trust the admission stamp alone — re-decide.
    if not validate_trusted_act(evidence).trusted:
        return None
    postcondition = evidence.postcondition_receipt
    if postcondition is None:
        return None
    digest = effect_receipt_digest(postcondition)
    if not digest:
        return None
    return [
        {
            "kind": _POSTCONDITION_VERIFIER_KIND,
            "verdict": "pass",
            "confidence": 1.0,
            "required": True,
            "evidence_ref": digest,
        }
    ]


__all__ = [
    "RECEIPT_DIGESTS_KEY",
    "TRUSTED_ADMISSION_KEY",
    "act_effect_reached",
    "derive_verify_signals_from_act",
]
