"""Phase 6.3 Commit 6.3.1 — ORM for Human Concept Understanding.

Mirrors migration 0026. Property tests in
``tests/cognitive/test_concept_schema.py`` keep this module, the
migration, and the canonical enums in
``app.cognitive.concepts.models`` in three-way lockstep:

1. ``GoalStatus`` enum values match migration constant + this ORM constant.
2. ``GoalProvenance`` enum values match migration constant + this ORM constant.
3. ORM CheckConstraint name strings match the migration's names.

Composition discipline (ADR 0011): ``IntentSignal`` + ``StressSignal``
do NOT get ORM classes here — they persist in ``memory_episodic`` via
``metadata.signal_kind`` discriminator (Phase 6.1 substrate reuse).
"""
from __future__ import annotations

from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    func,
)

from app.db.database import Base


GOAL_STATUSES: tuple[str, ...] = (
    "active",
    "blocked",
    "completed",
    "abandoned",
    "deferred",
)

GOAL_PROVENANCES: tuple[str, ...] = (
    "user_asserted",
    "inferred",
    "decomposed",
)


def _check_in(column: str, values: tuple[str, ...], name: str) -> CheckConstraint:
    quoted = ", ".join(f"'{v}'" for v in sorted(values))
    return CheckConstraint(f"{column} IN ({quoted})", name=name)


class ConceptGoalRow(Base):
    """Persistent goal stack row.

    Phase 6.3.2 (★) wires GoalStackReader + GoalStackWriter to read
    and mutate this table. v1 has no async/sync impedance — direct
    SQLAlchemy session-bound writes match the timeline/writer.py
    pattern.
    """

    __tablename__ = "concept_goal"

    goal_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=True)
    statement = Column(String(1024), nullable=False)
    status = Column(String(16), nullable=False)
    provenance = Column(String(16), nullable=False)
    parent_goal_id = Column(String(64), nullable=True)
    priority = Column(Integer, nullable=False, server_default="50")
    declared_at = Column(DateTime(timezone=True), nullable=False)
    last_touched_at = Column(DateTime(timezone=True), nullable=False)
    deadline_id = Column(String(64), nullable=True)
    metadata_ = Column("metadata", JSON, nullable=False, server_default="{}")
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in("status", GOAL_STATUSES, "ck_concept_goal_status"),
        _check_in("provenance", GOAL_PROVENANCES, "ck_concept_goal_provenance"),
        CheckConstraint(
            "priority >= 0 AND priority <= 100",
            name="ck_concept_goal_priority_range",
        ),
        Index(
            "ix_concept_goal_tenant_status_priority",
            "tenant_id",
            "status",
            "priority",
        ),
        Index(
            "ix_concept_goal_tenant_user_status",
            "tenant_id",
            "user_id",
            "status",
        ),
        Index(
            "ix_concept_goal_tenant_deadline",
            "tenant_id",
            "deadline_id",
        ),
    )


class ConceptTrustScoreRow(Base):
    """Trust score per (tenant, user, action_class)."""

    __tablename__ = "concept_trust_score"

    tenant_id = Column(String(64), primary_key=True)
    user_id = Column(String(64), primary_key=True)
    action_class = Column(String(64), primary_key=True)
    score = Column(Float, nullable=False)
    sample_size = Column(Integer, nullable=False, server_default="0")
    last_updated_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "score >= 0.0 AND score <= 1.0",
            name="ck_concept_trust_score_range",
        ),
        CheckConstraint(
            "sample_size >= 0",
            name="ck_concept_trust_score_sample_size_nonneg",
        ),
    )


class ConceptDecisionPatternRow(Base):
    """Decision pattern per (tenant, user, dimension).

    Unique constraint on (tenant_id, user_id, dimension) ensures
    one row per user-dimension; DecisionPatternMiner.refresh
    upserts by that key.
    """

    __tablename__ = "concept_decision_pattern"

    pattern_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=False)
    dimension = Column(String(32), nullable=False)
    value = Column(String(64), nullable=False)
    confidence = Column(Float, nullable=False)
    sample_size = Column(Integer, nullable=False, server_default="0")
    last_updated_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="ck_concept_decision_pattern_confidence_range",
        ),
        CheckConstraint(
            "sample_size >= 0",
            name="ck_concept_decision_pattern_sample_size_nonneg",
        ),
        Index(
            "ux_concept_decision_pattern_tenant_user_dimension",
            "tenant_id",
            "user_id",
            "dimension",
            unique=True,
        ),
        Index(
            "ix_concept_decision_pattern_tenant_user",
            "tenant_id",
            "user_id",
        ),
    )


__all__ = [
    "ConceptDecisionPatternRow",
    "ConceptGoalRow",
    "ConceptTrustScoreRow",
    "GOAL_PROVENANCES",
    "GOAL_STATUSES",
]
