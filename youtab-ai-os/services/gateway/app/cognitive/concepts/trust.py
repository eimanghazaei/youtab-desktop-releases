"""Phase 6.3.4 — TrustScoreReader + Bayesian update helper.

Read path: :class:`TrustScoreReaderImpl` ships production-wired
under :class:`DefaultTrustScoreReader`. Reads ``concept_trust_score``
rows via sync SQL through ``SessionLocal``.

Update path: :func:`apply_trust_observation_in_session` ships
production-wired BUT IS NOT INVOKED by 6.3.x code. Phase 6.7
approval workflow + Phase 7.6 Project Edit Mode trigger updates
on operator decisions (accept / revert / approve / reject).

**Bayesian formula** (operator-locked Q5 default, design doc section 1):

    new_score = (old_score * sample_size + observed_outcome)
                / (sample_size + 1)

Where ``observed_outcome`` ∈ {0.0, 1.0}:

* ``1.0`` — the action was accepted / succeeded (Phase 6.7 approve,
  Phase 7.6 keep diff).
* ``0.0`` — the action was rejected / reverted (Phase 6.7 reject,
  Phase 7.6 revert diff).

When no row exists for ``(tenant, user, action_class)``, the
helper seeds with ``score=0.5, sample_size=0`` THEN applies the
observation. This yields ``new = (0.5 * 0 + observation) / 1 =
observation``, so the first observation dominates. Subsequent
observations regress toward the running mean.

**Audit emission:** every update emits one
``cognitive_concept_trust_score_updated`` row with old + new + the
observed outcome for forensic traceability.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_CONCEPT_TRUST_SCORE_UPDATED,
)
from app.cognitive.concepts.models import TrustScore
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_concept_models import ConceptTrustScoreRow
from app.memory.models import MemoryAudit


SEED_SCORE: float = 0.5
"""Neutral seed score for unknown (tenant, user, action_class) pairs."""


def _row_to_trust_score(row: ConceptTrustScoreRow) -> TrustScore:
    """Rehydrate ORM row to Pydantic shape."""
    return TrustScore(
        tenant_id=row.tenant_id,
        user_id=row.user_id,
        action_class=row.action_class,
        score=row.score,
        sample_size=row.sample_size,
        last_updated_at=row.last_updated_at,
    )


# ---------------------------------------------------------------------------
# Read path.
# ---------------------------------------------------------------------------


def get_trust_score_in_session(
    db: Session,
    *,
    scope: TenantScope,
    user_id: str,
    action_class: str,
) -> TrustScore | None:
    """Read one trust score by composite key; returns None when absent."""
    row = (
        db.query(ConceptTrustScoreRow)
        .filter(
            ConceptTrustScoreRow.tenant_id == scope.tenant_id,
            ConceptTrustScoreRow.user_id == user_id,
            ConceptTrustScoreRow.action_class == action_class,
        )
        .one_or_none()
    )
    return _row_to_trust_score(row) if row is not None else None


def all_trust_scores_for_user_in_session(
    db: Session,
    *,
    scope: TenantScope,
    user_id: str,
) -> list[TrustScore]:
    """Return every action_class trust score for the given user.

    Sorted by action_class for stable ordering across tests +
    dashboards.
    """
    rows = (
        db.query(ConceptTrustScoreRow)
        .filter(
            ConceptTrustScoreRow.tenant_id == scope.tenant_id,
            ConceptTrustScoreRow.user_id == user_id,
        )
        .order_by(ConceptTrustScoreRow.action_class)
        .all()
    )
    return [_row_to_trust_score(r) for r in rows]


# ---------------------------------------------------------------------------
# Update path (Phase 6.7 + 7.6 invocation seam).
# ---------------------------------------------------------------------------


def apply_trust_observation_in_session(
    db: Session,
    *,
    scope: TenantScope,
    user_id: str,
    action_class: str,
    observed_outcome: float,
) -> TrustScore:
    """Apply one Bayesian update.

    NOT invoked by 6.3.x code. Phase 6.7 + 7.6 will call this from
    their decision-handler paths. Ships production-wired here so
    those phases can import + invoke without further substrate
    work.

    ``observed_outcome`` is clipped to [0.0, 1.0] defensively;
    callers passing 0.0 or 1.0 is the expected case.
    """
    outcome = max(0.0, min(1.0, observed_outcome))

    row = (
        db.query(ConceptTrustScoreRow)
        .filter(
            ConceptTrustScoreRow.tenant_id == scope.tenant_id,
            ConceptTrustScoreRow.user_id == user_id,
            ConceptTrustScoreRow.action_class == action_class,
        )
        .one_or_none()
    )

    now = datetime.now(timezone.utc)
    if row is None:
        # Seed at 0.5 + apply first observation in one step:
        # new = (0.5 * 0 + outcome) / 1 = outcome
        new_score = outcome
        old_score = SEED_SCORE
        new_sample_size = 1
        row = ConceptTrustScoreRow(
            tenant_id=scope.tenant_id,
            user_id=user_id,
            action_class=action_class,
            score=new_score,
            sample_size=new_sample_size,
            last_updated_at=now,
        )
        db.add(row)
    else:
        old_score = row.score
        old_sample_size = row.sample_size
        new_sample_size = old_sample_size + 1
        new_score = (old_score * old_sample_size + outcome) / new_sample_size
        row.score = new_score
        row.sample_size = new_sample_size
        row.last_updated_at = now

    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_CONCEPT_TRUST_SCORE_UPDATED,
            target_kind="concept_trust_score",
            target_id=f"{scope.tenant_id}:{user_id}:{action_class}",
            details={
                "tenant_id": scope.tenant_id,
                "user_id": user_id,
                "action_class": action_class,
                "old_score": old_score,
                "new_score": new_score,
                "observed_outcome": outcome,
                "sample_size": new_sample_size,
            },
        )
    )

    return _row_to_trust_score(row)


# ---------------------------------------------------------------------------
# TrustScoreReaderImpl — protocol production binding.
# ---------------------------------------------------------------------------


class TrustScoreReaderImpl:
    """Production TrustScoreReader. Sync DB read via SessionLocal."""

    def get(
        self,
        user_id: str,
        action_class: str,
        scope: TenantScope,
    ) -> TrustScore | None:
        from app.db.database import SessionLocal

        with SessionLocal() as db:
            return get_trust_score_in_session(
                db,
                scope=scope,
                user_id=user_id,
                action_class=action_class,
            )

    def all_for_user(
        self,
        user_id: str,
        scope: TenantScope,
    ) -> list[TrustScore]:
        from app.db.database import SessionLocal

        with SessionLocal() as db:
            return all_trust_scores_for_user_in_session(
                db, scope=scope, user_id=user_id
            )


__all__ = [
    "SEED_SCORE",
    "TrustScoreReaderImpl",
    "all_trust_scores_for_user_in_session",
    "apply_trust_observation_in_session",
    "get_trust_score_in_session",
]
