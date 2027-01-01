"""Canonical append-only contribution-rights lifecycle authority."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.db.learning_adoption_models import (
    LearningCandidate,
    LearningContributionLineage,
    LearningRightsEvent,
)
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from .contracts import RightsLifecycleRequest, semantic_digest
from .service import LearningAuthorityError


def _lock_contribution_rights(session: Session, tenant_id: str, contribution_id: str) -> None:
    """Serialize rights decisions for one contribution for this transaction."""

    if session.get_bind().dialect.name != "postgresql":
        return
    session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:identity, 0))"),
        {"identity": f"learning-rights:{tenant_id}:{contribution_id}"},
    )


def candidate_rights_are_current(session: Session, tenant_id: str, candidate_id: str) -> bool:
    """Resolve current rights while fencing concurrent lifecycle transitions."""

    contribution_ids = tuple(
        session.scalars(
            select(LearningContributionLineage.contribution_id)
            .where(
                LearningContributionLineage.tenant_id == tenant_id,
                LearningContributionLineage.candidate_id == candidate_id,
            )
            .order_by(LearningContributionLineage.contribution_id)
        ).all()
    )
    if not contribution_ids:
        return False
    for contribution_id in contribution_ids:
        _lock_contribution_rights(session, tenant_id, contribution_id)
    for contribution_id in contribution_ids:
        latest = session.scalar(
            select(LearningRightsEvent.event_kind)
            .where(
                LearningRightsEvent.tenant_id == tenant_id,
                LearningRightsEvent.contribution_id == contribution_id,
                LearningRightsEvent.effective_at <= func.now(),
            )
            .order_by(
                LearningRightsEvent.effective_at.desc(),
                LearningRightsEvent.created_at.desc(),
                LearningRightsEvent.rights_event_id.desc(),
            )
            .limit(1)
        )
        if latest != "grant":
            return False
    return True


class RightsLifecycleService:
    """Append immediate terminal rights events without mutating prior history."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def record(self, request: RightsLifecycleRequest) -> LearningRightsEvent:
        _lock_contribution_rights(self.session, request.tenant_id, request.contribution_id)
        old = self.session.scalar(
            select(LearningRightsEvent).where(
                LearningRightsEvent.tenant_id == request.tenant_id,
                LearningRightsEvent.rights_event_id == request.event_id,
            )
        )
        if old is not None:
            self._same_replay(old, request)
            return old

        contribution = self.session.scalar(
            select(LearningContributionLineage).where(
                LearningContributionLineage.tenant_id == request.tenant_id,
                LearningContributionLineage.contribution_id == request.contribution_id,
            )
        )
        if contribution is None:
            raise LearningAuthorityError("learning_contribution_not_found")
        candidate = self.session.scalar(
            select(LearningCandidate).where(
                LearningCandidate.tenant_id == request.tenant_id,
                LearningCandidate.candidate_id == contribution.candidate_id,
            )
        )
        if candidate is None:
            raise LearningAuthorityError("learning_contribution_candidate_not_found")
        self._require_owner(candidate, request)

        effective_at = self.session.scalar(select(func.now()))
        if not isinstance(effective_at, datetime):
            raise LearningAuthorityError("learning_rights_clock_unavailable")
        latest = self.session.scalar(
            select(LearningRightsEvent)
            .where(
                LearningRightsEvent.tenant_id == request.tenant_id,
                LearningRightsEvent.contribution_id == request.contribution_id,
                LearningRightsEvent.effective_at <= effective_at,
            )
            .order_by(
                LearningRightsEvent.effective_at.desc(),
                LearningRightsEvent.created_at.desc(),
                LearningRightsEvent.rights_event_id.desc(),
            )
            .limit(1)
        )
        if latest is None or latest.event_kind != "grant":
            raise LearningAuthorityError("contribution_rights_not_current")

        payload: dict[str, Any] = {
            **request.model_dump(mode="json"),
            "effective_at": effective_at.isoformat(),
        }
        row = LearningRightsEvent(
            rights_event_id=request.event_id,
            tenant_id=request.tenant_id,
            contribution_id=request.contribution_id,
            event_kind=request.event_kind.value,
            authority_ref=request.authority_ref,
            event_digest=semantic_digest(payload),
            actor_user_id=request.actor_user_id,
            actor_agent_id=request.actor_agent_id,
            reason=request.reason,
            effective_at=effective_at,
        )
        self.session.add(row)
        self.session.flush()
        return row

    @staticmethod
    def _require_owner(candidate: LearningCandidate, request: RightsLifecycleRequest) -> None:
        if candidate.owner_type == "user":
            authorized = (
                request.actor_user_id is not None
                and request.actor_user_id == candidate.owner_user_id
            )
        elif candidate.owner_type == "agent":
            authorized = (
                request.actor_agent_id is not None
                and request.actor_agent_id == f"agent:{candidate.owner_agent_id}"
            )
        else:
            # Project candidates have no authenticated project-membership
            # claim, and system candidates have no candidate-specific owner id
            # to bind. Both fail closed instead of accepting an unbound request
            # value or a prefix-only system identity.
            authorized = False
        if not authorized:
            raise PermissionError("contribution_rights_owner_authority_required")

    @staticmethod
    def _same_replay(old: LearningRightsEvent, request: RightsLifecycleRequest) -> None:
        expected = {
            "tenant_id": request.tenant_id,
            "contribution_id": request.contribution_id,
            "event_kind": request.event_kind.value,
            "authority_ref": request.authority_ref,
            "actor_user_id": request.actor_user_id,
            "actor_agent_id": request.actor_agent_id,
            "reason": request.reason,
        }
        if any(getattr(old, key) != value for key, value in expected.items()):
            raise LearningAuthorityError("rights_event_id_conflict")


__all__ = ["RightsLifecycleService", "candidate_rights_are_current"]
