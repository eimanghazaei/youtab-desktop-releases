"""Claim sharing across the existing ADR-0060 federation boundary (§5.10).

Structured claims are private Memory. When a claim is shared across a domain
boundary it must go through the **one** federation authority that already exists —
:class:`app.knowledge.authority.KnowledgeAuthority`, driven by
:class:`app.knowledge.federation.KnowledgeFederation` — never a second authority
invented here. This module does not modify, wrap or replace that authority; it
*consumes* it:

* a claim is exposed to the federation only as a governed
  :class:`~app.knowledge.federation.KnowledgeItemSource` payload provider, so the
  actual cross-domain authorization (explicit, scoped, purpose-bound, revocable,
  loop-safe, provenance-preserving) stays entirely in ``KnowledgeFederation.share``;
* a claim is *eligible* to be offered only when it is the current ACTIVE version
  and its trust source permits federation — an erased, superseded, retracted or
  AI-generated claim is never shareable, and the payload provider returns ``None``
  (fail-closed) for it, so ``share()`` refuses even if a grant somehow exists;
* private Memory is never auto-promoted: a share into a GLOBAL/org domain is
  refused unless the caller passes an explicit, non-sovereign purpose, on top of
  the authority's own grant check. Nothing here ever writes to a training sink.

The share carries the claim's provenance (source memory, trust tier, claim id) in
the payload, so a shared claim never loses its origin.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from .enums import AssertionState, TrustSource
from .models import MemoryClaimAssertion
from .scope import ClaimScope

logger = logging.getLogger(__name__)


class ClaimShareRefusedError(RuntimeError):
    """A claim share was refused before any federation effect (fail-closed)."""


@dataclass(frozen=True, slots=True)
class ShareEligibility:
    shareable: bool
    reason: str


def claim_share_eligibility(
    *, effective_state: str, system_valid_to, trust_source: str
) -> ShareEligibility:
    """Whether a claim MAY be offered to federation. Pure and fail-closed.

    Only the current ACTIVE version of a claim is shareable, and AI-generated
    material (the lowest trust tier, ADR-0024 §29) is never federated — it is not
    a fact, and letting it cross a boundary would launder an untrusted inference
    into another domain's knowledge.
    """

    if effective_state != AssertionState.ACTIVE.value:
        return ShareEligibility(False, f"not_active:{effective_state}")
    if system_valid_to is not None:
        return ShareEligibility(False, "not_current_version")
    if trust_source == TrustSource.AI_GENERATED.value:
        return ShareEligibility(False, "ai_generated_never_shared")
    return ShareEligibility(True, "eligible")


def build_claim_share_payload(assertion: MemoryClaimAssertion) -> str:
    """A provenance-preserving shareable representation of one ACTIVE claim.

    The origin (claim id, source memory, trust tier, domain) travels with the
    content so a shared claim can never lose its provenance downstream.
    """

    return json.dumps(
        {
            "kind": "memory_claim",
            "claim_id": assertion.assertion_id,
            "subject": assertion.subject,
            "predicate": assertion.predicate,
            "object": assertion.object_value,
            "polarity": assertion.polarity,
            "provenance": {
                "source_memory_id": assertion.source_memory_id,
                "trust_source": assertion.trust_source,
                "origin_domain": assertion.memory_domain,
                "tenant_id": assertion.tenant_id,
            },
        },
        sort_keys=True,
        ensure_ascii=False,
    )


class ClaimKnowledgeItemSource:
    """A governed :class:`KnowledgeItemSource` exposing shareable ACTIVE claims.

    ``get_content(source_domain_id, source_id)`` returns the provenance-preserving
    payload for the claim ``source_id`` ONLY when it is share-eligible, else
    ``None`` — so ``KnowledgeFederation.share`` (the single authority) refuses to
    federate an erased/superseded/AI-generated claim regardless of any grant.
    """

    def __init__(self, session: Session):
        self._session = session

    def get_content(self, source_domain_id: str, source_id: str) -> str | None:
        assertion = self._session.get(MemoryClaimAssertion, source_id)
        if assertion is None:
            return None
        eligibility = claim_share_eligibility(
            effective_state=assertion.effective_state,
            system_valid_to=assertion.system_valid_to,
            trust_source=assertion.trust_source,
        )
        if not eligibility.shareable:
            logger.info("memory_claims: claim %s not shareable (%s)", source_id, eligibility.reason)
            return None
        return build_claim_share_payload(assertion)


#: Domain owner types that represent a global/organisation-wide sink. Sharing a
#: private claim into one of these is auto-promotion and is refused unless the
#: caller supplies an explicit, non-sovereign purpose.
_PROMOTION_OWNER_TYPES = frozenset({"global"})


def refuse_auto_promotion(*, target_owner_type: str, explicit_purpose: str | None) -> None:
    """Raise unless a share into a global/org domain carries an explicit purpose.

    Private Memory is never *automatically* promoted to org/global Knowledge (or a
    training sink). This is a claims-side guard ON TOP OF the authority's own grant
    check — defence in depth, never a replacement for it.
    """

    if target_owner_type in _PROMOTION_OWNER_TYPES and not (explicit_purpose or "").strip():
        raise ClaimShareRefusedError(
            "auto_promotion_refused: sharing a private claim into a global domain "
            "requires an explicit non-sovereign purpose"
        )


async def share_claim(
    federation,
    *,
    session: Session,
    scope: ClaimScope,
    assertion_id: str,
    actor,
    source_domain,
    target_domain,
    explicit_purpose: str | None = None,
    lineage: tuple[str, ...] = (),
):
    """Share one ACTIVE claim across the ADR-0060 federation boundary.

    Delegates the authorization and the durable, loop-safe, provenance-preserving
    propagation to ``federation`` (a :class:`KnowledgeFederation`), which is the
    single federation authority. This function adds only the claims-specific,
    fail-closed pre-checks: the claim must exist in scope, be share-eligible, and
    the share must not auto-promote private Memory to a global domain.

    Returns the federation's :class:`PropagationOutcome`. Raises
    :class:`ClaimShareRefusedError` before any effect when a pre-check fails.
    """

    assertion = session.scalar(
        select(MemoryClaimAssertion).where(
            MemoryClaimAssertion.assertion_id == assertion_id,
            MemoryClaimAssertion.tenant_id == scope.tenant_id,
        )
    )
    if assertion is None:
        raise ClaimShareRefusedError("claim_not_found_in_scope")
    eligibility = claim_share_eligibility(
        effective_state=assertion.effective_state,
        system_valid_to=assertion.system_valid_to,
        trust_source=assertion.trust_source,
    )
    if not eligibility.shareable:
        raise ClaimShareRefusedError(f"claim_not_shareable:{eligibility.reason}")

    target_owner = getattr(getattr(target_domain, "scope", None), "owner_type", None)
    refuse_auto_promotion(
        target_owner_type=getattr(target_owner, "value", "") or "",
        explicit_purpose=explicit_purpose,
    )

    # The single authority does the actual authorization + durable propagation.
    return await federation.share(
        actor=actor,
        source=source_domain,
        target=target_domain,
        source_id=assertion_id,
        lineage=lineage,
    )


__all__ = [
    "ClaimKnowledgeItemSource",
    "ClaimShareRefusedError",
    "ShareEligibility",
    "build_claim_share_payload",
    "claim_share_eligibility",
    "refuse_auto_promotion",
    "share_claim",
]
