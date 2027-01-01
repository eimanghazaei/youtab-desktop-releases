"""Claim-level Recall over ACTIVE assertions (ADR-0068 §2.11/2.22).

Flag-gated and default OFF: with ``MEMORY_CLAIMS_RECALL_ENABLED`` unset, ordinary
Recall is unchanged and never touches the claim substrate. When on, Recall reads
only *effectively ACTIVE, current-version* assertions in the caller's scope, from
the single effective-state view — never superseded, retracted, rejected or erased
material.

The degraded path is a **bounded lexical term-overlap** over the exact
subject/predicate/value columns using SQL ``LIKE``. It is deliberately *not*
BM25 or PostgreSQL full-text search, and is labelled as term-overlap wherever it
is measured; it exists so claims remain queryable during an embedding/Qdrant
outage, not to match a ranked search engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from . import config
from .enums import AssertionState
from .models import MemoryClaimAssertion
from .scope import ClaimScope

#: How the lexical path is described in evidence and metrics. Naming it honestly
#: is a requirement, not a nicety (authorization prompt §5.7).
LEXICAL_METHOD = "sql_like_term_overlap"


@dataclass(frozen=True, slots=True)
class RecalledClaim:
    assertion_id: str
    subject: str
    predicate: str
    object_value: Any
    polarity: str
    trust_source: str
    confidence: float | None


def _scoped(query, scope: ClaimScope):
    return query.where(
        MemoryClaimAssertion.tenant_id == scope.tenant_id,
        MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value,
        MemoryClaimAssertion.system_valid_to.is_(None),
        or_(
            MemoryClaimAssertion.user_id.is_(None),
            MemoryClaimAssertion.user_id == scope.user_id,
        ),
    )


def recall_active_claims(
    session: Session,
    scope: ClaimScope,
    *,
    subject: str | None = None,
    predicate: str | None = None,
    query_text: str | None = None,
    limit: int = 20,
) -> list[RecalledClaim]:
    """Return ACTIVE claims in scope. Empty when the feature is off.

    Exact filters (subject/predicate) and a bounded lexical ``query_text`` overlap
    are supported; both read the same ACTIVE effective-state view.
    """

    if not config.recall_enabled():
        return []

    query = _scoped(select(MemoryClaimAssertion), scope)
    if subject:
        query = query.where(MemoryClaimAssertion.subject == subject)
    if predicate:
        query = query.where(MemoryClaimAssertion.predicate == predicate)
    if query_text:
        term = f"%{query_text.strip().lower()}%"
        query = query.where(
            or_(
                MemoryClaimAssertion.subject.ilike(term),
                MemoryClaimAssertion.predicate.ilike(term),
            )
        )
    rows = session.scalars(query.limit(limit)).all()
    return [
        RecalledClaim(
            assertion_id=row.assertion_id,
            subject=row.subject,
            predicate=row.predicate,
            object_value=row.object_value,
            polarity=row.polarity,
            trust_source=row.trust_source,
            confidence=row.confidence,
        )
        for row in rows
    ]
