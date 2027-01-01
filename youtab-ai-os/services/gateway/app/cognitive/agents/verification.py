"""ADR-0014 claim-verification kernel — the consumer of
``verification_required``.

:doc:`adr/0014-strict-accuracy-fail-closed-protocol` is Accepted,
2026-05-21 (operator-locked, non-negotiable). Its §Decision names four
substrate components; three of them shipped in Phase 6.6 as *shapes*
with no behaviour behind them:

* ``verification_required`` metadata (ADR 0014 component 3) was set on
  4 seed roles and read by nothing.
* ``fail_closed_marker.trigger="claim_unverified_pending_6_8"``
  (component 1) was declared in
  :class:`app.cognitive.loop.models.FailClosedMarker` docstrings and
  never populated — the single production construction of the marker
  hard-codes ``"tool_acl_denied"``.
* Audit kind ``cognitive_claim_unverified_blocked`` (component 2) was
  registered in :mod:`app.admin.safety_controls.audit_kinds` and never
  emitted.

All three were deferred to a "Phase 6.8 cost-aware model router" that
does not exist, which left ADR 0014's ``**No bypass switch**`` clause
(``:39``) true only because there was no behaviour to bypass. This
module supplies the missing decision kernel.

**Scope — this module decides nothing about authority.** It answers
one question: *is this claim substantiated?* It returns a verdict. It
does not block, does not write, does not emit, does not resolve
permissions, and does not import :mod:`app.cognitive.loop` (the
capability-graph manifest in :mod:`app.cognitive.capability_graph`
declares ``loop`` depends on ``agents``; the reverse edge would be a
cycle and is rejected at import time). Callers on the loop side own the
consequences — see
:meth:`app.cognitive.loop.steps.reason.ReasonStepImpl._check_claim_verification`.

**The three-way test** is ADR 0014 ``:9-11`` verbatim: every claim the
cognitive substrate surfaces must be either (a) backed by real-time
search, (b) backed by a verified knowledge-base reference, or (c)
explicitly flagged as unverified. Anything else is *"speculative output
presented as fact"* and is forbidden. The three ADR options map onto
:class:`ClaimVerificationOutcome` one-to-one:

===========================  =========================================
ADR 0014 option              Outcome
===========================  =========================================
(a) real-time search         :attr:`~ClaimVerificationOutcome.SUBSTANTIATED`
(b) verified knowledge base   :attr:`~ClaimVerificationOutcome.SUBSTANTIATED`
(c) flagged as unverified     :attr:`~ClaimVerificationOutcome.FLAGGED_UNVERIFIED`
none of the three            :attr:`~ClaimVerificationOutcome.BLOCKED`
===========================  =========================================

Note that (c) is a **pass**, not a block: the ADR permits surfacing an
unverified claim provided the uncertainty is surfaced with it. The
``fail_closed_marker`` is what surfaces it — ADR 0014 ``:58-61`` makes
the marker the UI contract for the *"I cannot verify this — searching
now"* shape, so the marker is attached on (c) as well as on a block.
Only a block emits the audit kind, because only a block is a
*blocked* claim.

**No bypass switch** (ADR 0014 ``:39-44``). This module reads no
environment variable, consults no feature flag, and accepts no
per-tenant override. The single dormancy path is upstream and is the
one the ADR sanctions: ``cognitive_roles_enabled=False`` means no role
resolves, so :func:`role_requires_verification` is never reached with a
verification-required role. Once the substrate is on, the protocol is
on.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.cognitive.agents.contract import VERIFICATION_REQUIRED_METADATA_KEY


# ---------------------------------------------------------------------------
# Evidence vocabulary (ADR 0014 :10-11).
# ---------------------------------------------------------------------------


VERIFICATION_PATH_REALTIME_SEARCH: str = "realtime_search"
"""ADR 0014 ``:10`` option (a) — *"backed by real-time search"*."""


VERIFICATION_PATH_VERIFIED_KB: str = "verified_knowledge_base"
"""ADR 0014 ``:10-11`` option (b) — *"backed by a verified
knowledge-base reference"*."""


SUBSTANTIATING_VERIFICATION_PATHS: frozenset[str] = frozenset(
    {
        VERIFICATION_PATH_REALTIME_SEARCH,
        VERIFICATION_PATH_VERIFIED_KB,
    }
)
"""The **closed** set of paths that substantiate a claim.

Closed deliberately: ADR 0014 ``:11-12`` forbids *"speculative output
presented as fact"*, so an unrecognised path string must not
substantiate. A future phase that adds a third genuine evidence path
adds it here, in the same commit as the code that produces it — an
unknown value arriving from data can never widen the set."""


CLAIM_VERIFICATION_PATH_KEY: str = "claim_verification_path"
"""Key under which a producing step records *how* a claim was
substantiated. Read out of the loop context's evidence-bearing block
by the reason-step gate.

The value must be a member of
:data:`SUBSTANTIATING_VERIFICATION_PATHS`; anything else (including a
plausible-looking unknown string) is treated as absent."""


CLAIM_EXPLICITLY_UNVERIFIED_KEY: str = "claim_explicitly_unverified"
"""Key a producing step sets to ``True`` to take ADR 0014 ``:11``
option (c) — surfacing the claim while flagging it as unverified.

Setting this does **not** suppress the ``fail_closed_marker``; it
selects which marker path applies. There is no value of this key that
yields an unmarked unverified claim, which is what makes ADR 0014
``:39`` (*"No bypass switch"*) structural rather than conventional."""


# ---------------------------------------------------------------------------
# Verdict shapes.
# ---------------------------------------------------------------------------


class ClaimVerificationOutcome(str, Enum):
    """The four terminal states of the ADR 0014 three-way test."""

    NOT_REQUIRED = "not_required"
    """The producing role does not carry ``verification_required``, so
    ADR 0014's claim gate does not apply. Not a pass *through* the
    gate — the gate was never entered."""

    SUBSTANTIATED = "substantiated"
    """ADR 0014 option (a) or (b). Claim may surface unmarked."""

    FLAGGED_UNVERIFIED = "flagged_unverified"
    """ADR 0014 option (c). Claim may surface, but only with the
    ``fail_closed_marker`` attached."""

    BLOCKED = "blocked"
    """None of the three options held. *"Speculative output presented
    as fact is forbidden."* Claim must not surface."""


class ClaimVerificationVerdict(BaseModel):
    """Result of :func:`evaluate_claim`.

    Frozen, and carries no authority: a verdict is evidence about a
    claim, not a decision about what the caller may do. The caller
    decides — cf. ADR 0029 ``:1193`` *"Attestation is evidence. It is
    not authority."*
    """

    model_config = ConfigDict(frozen=True)

    outcome: ClaimVerificationOutcome
    claim_id: str = Field(..., min_length=1, max_length=128)
    verification_path: str | None = Field(default=None, max_length=64)
    reason: str = Field(..., min_length=1, max_length=256)

    @property
    def blocked(self) -> bool:
        """True when the claim must not surface."""
        return self.outcome is ClaimVerificationOutcome.BLOCKED

    @property
    def requires_marker(self) -> bool:
        """True when ADR 0014 requires a ``fail_closed_marker``.

        Both the blocked path and the explicitly-flagged path surface
        uncertainty, and ADR 0014 ``:24-28`` requires the marker on
        *"every fail-closed path"*: *"Absence of the marker on a path
        that should have surfaced uncertainty is a doctrinal
        violation, not a bug."*
        """
        return self.outcome in (
            ClaimVerificationOutcome.BLOCKED,
            ClaimVerificationOutcome.FLAGGED_UNVERIFIED,
        )


# ---------------------------------------------------------------------------
# The reader ADR 0014 component 3 never had.
# ---------------------------------------------------------------------------


def role_requires_verification(metadata: Mapping[str, Any] | None) -> bool:
    """Read ``verification_required`` out of a role's metadata blob.

    This is the production reader of
    :data:`app.cognitive.agents.contract.VERIFICATION_REQUIRED_METADATA_KEY`.
    Before this function the key had no reader anywhere in the tree:
    :mod:`app.cognitive.agents.seed_roles` set it on 4 seed roles and
    nothing ever looked at it.

    Strict truth test — only ``True`` counts. A truthy-but-not-True
    value (``"false"``, ``1``, ``[]``) is a malformed marker, and
    ADR 0014 forbids guessing: a malformed marker reads as absent
    rather than as an implied requirement, so the caller falls through
    to :attr:`ClaimVerificationOutcome.NOT_REQUIRED` instead of
    silently gating on data it cannot interpret.
    """
    if not metadata:
        return False
    return metadata.get(VERIFICATION_REQUIRED_METADATA_KEY) is True


def resolve_verification_path(evidence: Mapping[str, Any] | None) -> str | None:
    """Extract a *substantiating* verification path, or ``None``.

    Returns ``None`` for a missing key, a non-string value, and — the
    load-bearing case — a string that is not in
    :data:`SUBSTANTIATING_VERIFICATION_PATHS`. An unrecognised path
    cannot substantiate a claim; that is what keeps the evidence
    vocabulary closed against data-supplied values.
    """
    if not evidence:
        return None
    candidate = evidence.get(CLAIM_VERIFICATION_PATH_KEY)
    if not isinstance(candidate, str):
        return None
    if candidate not in SUBSTANTIATING_VERIFICATION_PATHS:
        return None
    return candidate


def claim_explicitly_unverified(evidence: Mapping[str, Any] | None) -> bool:
    """Whether the producing step took ADR 0014 option (c).

    Strict ``is True`` for the same reason as
    :func:`role_requires_verification`: a malformed flag must not be
    read as a valid election of option (c), because that would let
    junk data downgrade a block into a pass.
    """
    if not evidence:
        return False
    return evidence.get(CLAIM_EXPLICITLY_UNVERIFIED_KEY) is True


# ---------------------------------------------------------------------------
# The three-way test.
# ---------------------------------------------------------------------------


def evaluate_claim(
    *,
    claim_id: str,
    verification_required: bool,
    evidence: Mapping[str, Any] | None,
) -> ClaimVerificationVerdict:
    """Apply ADR 0014 ``:9-11`` to one claim.

    ``verification_required`` comes from
    :func:`role_requires_verification` over the producing role's
    metadata. ``evidence`` is the context block a producing step
    records its grounding in — see :data:`CLAIM_VERIFICATION_PATH_KEY`
    and :data:`CLAIM_EXPLICITLY_UNVERIFIED_KEY`.

    Evaluation order is (a)/(b) → (c) → block. Substantiation is
    checked before the unverified flag so that a step which both
    grounds a claim *and* redundantly flags it is credited with the
    grounding rather than downgraded.

    Pure: no I/O, no flags, no clock, no session. Same inputs, same
    verdict — which is what makes the enforcement testable without a
    database.
    """
    if not verification_required:
        return ClaimVerificationVerdict(
            outcome=ClaimVerificationOutcome.NOT_REQUIRED,
            claim_id=claim_id,
            verification_path=None,
            reason="producing role does not carry verification_required",
        )

    path = resolve_verification_path(evidence)
    if path is not None:
        return ClaimVerificationVerdict(
            outcome=ClaimVerificationOutcome.SUBSTANTIATED,
            claim_id=claim_id,
            verification_path=path,
            reason=f"claim substantiated via {path}",
        )

    if claim_explicitly_unverified(evidence):
        return ClaimVerificationVerdict(
            outcome=ClaimVerificationOutcome.FLAGGED_UNVERIFIED,
            claim_id=claim_id,
            verification_path=None,
            reason="claim surfaced with explicit unverified flag (ADR 0014 option c)",
        )

    return ClaimVerificationVerdict(
        outcome=ClaimVerificationOutcome.BLOCKED,
        claim_id=claim_id,
        verification_path=None,
        reason=(
            "no real-time search, no verified knowledge-base reference, "
            "and no explicit unverified flag"
        ),
    )


__all__ = [
    "CLAIM_EXPLICITLY_UNVERIFIED_KEY",
    "CLAIM_VERIFICATION_PATH_KEY",
    "ClaimVerificationOutcome",
    "ClaimVerificationVerdict",
    "SUBSTANTIATING_VERIFICATION_PATHS",
    "VERIFICATION_PATH_REALTIME_SEARCH",
    "VERIFICATION_PATH_VERIFIED_KB",
    "claim_explicitly_unverified",
    "evaluate_claim",
    "resolve_verification_path",
    "role_requires_verification",
]
