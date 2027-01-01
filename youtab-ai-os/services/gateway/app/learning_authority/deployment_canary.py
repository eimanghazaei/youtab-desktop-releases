"""Reserved, non-executable Learning deployment-canary identity and recovery."""

from __future__ import annotations

from typing import Any

from app.db.learning_adoption_models import LearningAdoptionEvent, LearningCandidate
from app.learning_authority.contracts import BindingKey
from app.learning_authority.deployment_canary_identity import (
    CANARY_ARTIFACT_PREFIX,
    CANARY_BINDING_KEY,
    CANARY_PRODUCER_ID,
    CANARY_TENANT_ID,
    CANARY_VERIFIER_ID,
)
from app.learning_authority.service import LearningAuthorityError


def require_reserved_canary(candidate: Any, binding_key: str) -> None:
    if not (
        candidate is not None
        and candidate.candidate_kind == "production_probe"
        and candidate.artifact_ref.startswith(CANARY_ARTIFACT_PREFIX)
        and candidate.metadata_json.get("reserved_binding") == binding_key
    ):
        raise LearningAuthorityError("reserved_canary_binding_collision")


def recover_reserved_canary_candidate(session: Any, stream: Any, binding: BindingKey) -> Any:
    """Recover only a proven canary candidate, including from a revoked stream."""

    candidate_id = stream.current_candidate_id
    if candidate_id is None:
        candidate_id = (
            session.query(LearningAdoptionEvent.candidate_id)
            .filter_by(**binding.model_dump())
            .filter(LearningAdoptionEvent.candidate_id.is_not(None))
            .order_by(LearningAdoptionEvent.sequence.desc())
            .limit(1)
            .scalar()
        )
    if candidate_id is None:
        raise LearningAuthorityError("reserved_canary_binding_collision")
    candidate = session.get(LearningCandidate, candidate_id)
    require_reserved_canary(candidate, binding.binding_key)
    return candidate


__all__ = [
    "CANARY_ARTIFACT_PREFIX",
    "CANARY_BINDING_KEY",
    "CANARY_PRODUCER_ID",
    "CANARY_TENANT_ID",
    "CANARY_VERIFIER_ID",
    "recover_reserved_canary_candidate",
    "require_reserved_canary",
]
