"""Canonical, evidence-backed authority for governed learning adoption.

This package owns state transitions, not training or provider execution.  ORM
classes are injected into :class:`LearningAuthorityService`, keeping this slice
independent from the separately owned schema and migration.
"""

from .contracts import (
    AdoptionRequest,
    BindingKey,
    CandidateRegistration,
    CandidateState,
    EligibilityRequest,
    EvaluationDecision,
    EvaluationVerdict,
    EvidenceReference,
    RollbackRequest,
)
from .policy import LearningPolicy
from .service import LearningAuthorityModels, LearningAuthorityService

__all__ = [
    "AdoptionRequest",
    "BindingKey",
    "CandidateRegistration",
    "CandidateState",
    "EligibilityRequest",
    "EvaluationDecision",
    "EvaluationVerdict",
    "EvidenceReference",
    "LearningAuthorityModels",
    "LearningAuthorityService",
    "LearningPolicy",
    "RollbackRequest",
]
