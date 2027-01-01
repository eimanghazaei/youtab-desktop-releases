"""Canonical WP-13 learning-candidate and production-adoption authority."""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    FetchedValue,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
)


def _postgres_digest_check(expression: str, name: str) -> CheckConstraint:
    """Keep PostgreSQL regex integrity checks out of SQLite-only unit fixtures."""
    return CheckConstraint(expression, name=name).ddl_if(dialect="postgresql")


class LearningCandidate(Base):
    __tablename__ = "learning_candidates"

    candidate_id = Column(String(96), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    product_id = Column(String(64), nullable=False)
    owner_type = Column(String(16), nullable=False)
    owner_user_id = Column(String(64), nullable=True)
    owner_project_id = Column(String(64), nullable=True)
    owner_agent_id = Column(String(64), nullable=True)
    learning_plane = Column(String(24), nullable=False)
    candidate_kind = Column(String(32), nullable=False)
    artifact_ref = Column(String(256), nullable=False)
    artifact_digest = Column(String(64), nullable=False)
    provenance_digest = Column(String(64), nullable=False)
    producer_principal_id = Column(String(96), nullable=False)
    initial_state = Column(String(16), nullable=False, server_default="quarantined")
    metadata_json = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("tenant_id", "candidate_id", name="uq_learning_candidate_tenant_id"),
        CheckConstraint(
            "owner_type IN ('user', 'project', 'agent', 'system')",
            name="ck_learning_candidate_owner_type",
        ),
        CheckConstraint(
            "(owner_type='user' AND owner_user_id IS NOT NULL AND owner_project_id IS NULL "
            "AND owner_agent_id IS NULL) OR "
            "(owner_type='project' AND owner_project_id IS NOT NULL AND owner_agent_id IS NULL) OR "
            "(owner_type='agent' AND owner_agent_id IS NOT NULL) OR "
            "(owner_type='system' AND owner_user_id IS NULL AND owner_project_id IS NULL "
            "AND owner_agent_id IS NULL)",
            name="ck_learning_candidate_owner_tuple",
        ),
        CheckConstraint(
            "learning_plane IN ('knowledge','skill','profile','adapter','model_weight','dataset')",
            name="ck_learning_candidate_plane",
        ),
        CheckConstraint("initial_state='quarantined'", name="ck_learning_candidate_quarantined"),
        _postgres_digest_check(
            "artifact_digest ~ '^[0-9a-f]{64}$' AND provenance_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_candidate_digests",
        ),
        Index("ix_learning_candidate_scope", "tenant_id", "product_id", "learning_plane"),
        Index("ix_learning_candidate_owner_user", "tenant_id", "owner_user_id"),
        Index("ix_learning_candidate_owner_agent", "tenant_id", "owner_agent_id"),
    )


class LearningEvidence(Base):
    __tablename__ = "learning_evidence"

    evidence_id = Column(String(96), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    candidate_id = Column(String(96), nullable=False)
    evidence_type = Column(String(32), nullable=False)
    epistemic_class = Column(String(32), nullable=False)
    source_ref = Column(String(256), nullable=False)
    source_digest = Column(String(64), nullable=False)
    issuer_type = Column(String(24), nullable=False)
    issuer_id = Column(String(96), nullable=False)
    rights_basis = Column(String(32), nullable=True)
    consent_ref = Column(String(256), nullable=True)
    evidence_digest = Column(String(64), nullable=False)
    observed_at = Column(DateTime(timezone=True), nullable=False)
    valid_until = Column(DateTime(timezone=True), nullable=True)
    detail = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("tenant_id", "evidence_id", name="uq_learning_evidence_tenant_id"),
        ForeignKeyConstraint(
            ["tenant_id", "candidate_id"],
            ["learning_candidates.tenant_id", "learning_candidates.candidate_id"],
            name="fk_learning_evidence_candidate",
        ),
        CheckConstraint(
            "epistemic_class IN ('observation','user_assertion','model_inference','hypothesis',"
            "'tool_result','external_evidence','verified_fact','disputed','unknown')",
            name="ck_learning_evidence_epistemic_class",
        ),
        _postgres_digest_check(
            "source_digest ~ '^[0-9a-f]{64}$' AND evidence_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_evidence_digests",
        ),
        CheckConstraint(
            "valid_until IS NULL OR valid_until > observed_at", name="ck_learning_evidence_validity"
        ),
        Index("ix_learning_evidence_candidate", "tenant_id", "candidate_id", "created_at"),
    )


class LearningEvaluation(Base):
    __tablename__ = "learning_evaluations"

    evaluation_id = Column(String(96), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    candidate_id = Column(String(96), nullable=False)
    artifact_digest = Column(String(64), nullable=False)
    evaluation_bundle_digest = Column(String(64), nullable=False)
    obligation_set_digest = Column(String(64), nullable=False)
    verdict = Column(String(16), nullable=False)
    evaluator_type = Column(String(24), nullable=False)
    evaluator_id = Column(String(96), nullable=False)
    producer_principal_id = Column(String(96), nullable=False)
    independent = Column(Boolean, nullable=False, server_default=false())
    policy_epoch = Column(String(96), nullable=False)
    engine_identity = Column(String(128), nullable=True)
    receipt_refs = Column(JSON, nullable=False)
    evaluated_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("tenant_id", "evaluation_id", name="uq_learning_evaluation_tenant_id"),
        UniqueConstraint(
            "tenant_id", "evaluation_id", "candidate_id", name="uq_learning_evaluation_candidate"
        ),
        ForeignKeyConstraint(
            ["tenant_id", "candidate_id"],
            ["learning_candidates.tenant_id", "learning_candidates.candidate_id"],
            name="fk_learning_evaluation_candidate",
        ),
        _postgres_digest_check(
            "verdict IN ('pass','fail','uncertain')", name="ck_learning_evaluation_verdict"
        ),
        _postgres_digest_check(
            "artifact_digest ~ '^[0-9a-f]{64}$' AND "
            "evaluation_bundle_digest ~ '^[0-9a-f]{64}$' AND "
            "obligation_set_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_evaluation_digests",
        ),
        CheckConstraint(
            "verdict <> 'pass' OR (independent AND evaluator_id <> producer_principal_id)",
            name="ck_learning_evaluation_independent_pass",
        ),
        Index("ix_learning_evaluation_candidate", "tenant_id", "candidate_id", "evaluated_at"),
    )


class LearningEligibilityReceipt(Base):
    __tablename__ = "learning_eligibility_receipts"

    eligibility_id = Column(String(96), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    candidate_id = Column(String(96), nullable=False)
    evaluation_id = Column(String(96), nullable=False)
    rights_bundle_digest = Column(String(64), nullable=False)
    provenance_bundle_digest = Column(String(64), nullable=False)
    rollback_plan_digest = Column(String(64), nullable=False)
    deployment_safety_digest = Column(String(64), nullable=False)
    authority_snapshot_digest = Column(String(64), nullable=False)
    policy_epoch = Column(String(96), nullable=False)
    issued_by = Column(String(96), nullable=False)
    valid_from = Column(DateTime(timezone=True), nullable=False)
    valid_until = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("tenant_id", "eligibility_id", name="uq_learning_eligibility_tenant_id"),
        UniqueConstraint(
            "tenant_id", "eligibility_id", "candidate_id", name="uq_learning_eligibility_candidate"
        ),
        ForeignKeyConstraint(
            ["tenant_id", "evaluation_id", "candidate_id"],
            [
                "learning_evaluations.tenant_id",
                "learning_evaluations.evaluation_id",
                "learning_evaluations.candidate_id",
            ],
            name="fk_learning_eligibility_evaluation_candidate",
        ),
        _postgres_digest_check(
            "rights_bundle_digest ~ '^[0-9a-f]{64}$' AND "
            "provenance_bundle_digest ~ '^[0-9a-f]{64}$' AND "
            "rollback_plan_digest ~ '^[0-9a-f]{64}$' AND "
            "deployment_safety_digest ~ '^[0-9a-f]{64}$' AND "
            "authority_snapshot_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_eligibility_digests",
        ),
        CheckConstraint(
            "valid_until IS NULL OR valid_until > valid_from",
            name="ck_learning_eligibility_validity",
        ),
        Index("ix_learning_eligibility_candidate", "tenant_id", "candidate_id", "valid_from"),
    )


class LearningAdoptionStream(Base):
    __tablename__ = "learning_adoption_streams"

    tenant_id = Column(String(64), primary_key=True)
    product_id = Column(String(64), primary_key=True)
    learning_plane = Column(String(24), primary_key=True)
    binding_key = Column(String(128), primary_key=True)
    generation = Column(BigInteger, nullable=False, server_default="0")
    lifecycle_state = Column(String(16), nullable=False, server_default="empty")
    current_event_id = Column(String(96), nullable=True)
    current_candidate_id = Column(String(96), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "current_candidate_id"],
            ["learning_candidates.tenant_id", "learning_candidates.candidate_id"],
            name="fk_learning_stream_candidate",
            use_alter=True,
        ),
        ForeignKeyConstraint(
            ["tenant_id", "current_event_id"],
            ["learning_adoption_events.tenant_id", "learning_adoption_events.event_id"],
            name="fk_learning_stream_current_event",
            use_alter=True,
        ),
        CheckConstraint("generation >= 0", name="ck_learning_stream_generation"),
        _postgres_digest_check(
            "lifecycle_state IN ('empty','active','disabled','revoked')",
            name="ck_learning_stream_state",
        ),
        CheckConstraint(
            "(lifecycle_state='empty' AND generation=0 AND current_event_id IS NULL "
            "AND current_candidate_id IS NULL) OR "
            "(lifecycle_state='active' AND current_event_id IS NOT NULL "
            "AND current_candidate_id IS NOT NULL) OR "
            "(lifecycle_state IN ('disabled','revoked') AND current_event_id IS NOT NULL "
            "AND current_candidate_id IS NULL)",
            name="ck_learning_stream_current_binding",
        ),
        Index("ix_learning_stream_current_candidate", "tenant_id", "current_candidate_id"),
    )


class LearningAdoptionEvent(Base):
    __tablename__ = "learning_adoption_events"

    event_id = Column(String(96), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    product_id = Column(String(64), nullable=False)
    learning_plane = Column(String(24), nullable=False)
    binding_key = Column(String(128), nullable=False)
    sequence = Column(BigInteger, nullable=False)
    event_kind = Column(String(16), nullable=False)
    candidate_id = Column(String(96), nullable=True)
    eligibility_id = Column(String(96), nullable=True)
    previous_event_id = Column(String(96), nullable=True)
    rollback_target_event_id = Column(String(96), nullable=True)
    actor_user_id = Column(String(64), nullable=True)
    actor_agent_id = Column(String(64), nullable=True)
    authority_snapshot_digest = Column(String(64), nullable=False)
    policy_epoch = Column(String(96), nullable=False)
    effect_digest = Column(String(64), nullable=False)
    idempotency_key = Column(String(128), nullable=False)
    previous_hash = Column(String(64), nullable=True)
    event_hash = Column(String(64), nullable=False)
    reason = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("tenant_id", "event_id", name="uq_learning_adoption_event_tenant_id"),
        UniqueConstraint(
            "tenant_id",
            "product_id",
            "learning_plane",
            "binding_key",
            "sequence",
            name="uq_learning_adoption_event_sequence",
        ),
        UniqueConstraint(
            "tenant_id",
            "product_id",
            "learning_plane",
            "binding_key",
            "idempotency_key",
            name="uq_learning_adoption_event_idempotency",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "product_id", "learning_plane", "binding_key"],
            [
                "learning_adoption_streams.tenant_id",
                "learning_adoption_streams.product_id",
                "learning_adoption_streams.learning_plane",
                "learning_adoption_streams.binding_key",
            ],
            name="fk_learning_adoption_event_stream",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "candidate_id"],
            ["learning_candidates.tenant_id", "learning_candidates.candidate_id"],
            name="fk_learning_adoption_event_candidate",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "eligibility_id", "candidate_id"],
            [
                "learning_eligibility_receipts.tenant_id",
                "learning_eligibility_receipts.eligibility_id",
                "learning_eligibility_receipts.candidate_id",
            ],
            name="fk_learning_adoption_event_eligibility",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "previous_event_id"],
            ["learning_adoption_events.tenant_id", "learning_adoption_events.event_id"],
            name="fk_learning_adoption_event_previous",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "rollback_target_event_id"],
            ["learning_adoption_events.tenant_id", "learning_adoption_events.event_id"],
            name="fk_learning_adoption_event_rollback",
        ),
        CheckConstraint("sequence > 0", name="ck_learning_adoption_event_sequence"),
        CheckConstraint(
            "event_kind IN ('adopt','supersede','rollback','revoke','disable')",
            name="ck_learning_adoption_event_kind",
        ),
        CheckConstraint(
            "(event_kind IN ('adopt','supersede','rollback') AND candidate_id IS NOT NULL "
            "AND eligibility_id IS NOT NULL) OR "
            "(event_kind IN ('revoke','disable') AND candidate_id IS NULL "
            "AND eligibility_id IS NULL)",
            name="ck_learning_adoption_event_target",
        ),
        CheckConstraint(
            "(sequence=1 AND previous_event_id IS NULL AND previous_hash IS NULL) OR "
            "(sequence>1 AND previous_event_id IS NOT NULL AND previous_hash IS NOT NULL)",
            name="ck_learning_adoption_event_chain",
        ),
        CheckConstraint(
            "(event_kind='rollback' AND rollback_target_event_id IS NOT NULL) OR "
            "(event_kind<>'rollback' AND rollback_target_event_id IS NULL)",
            name="ck_learning_adoption_event_rollback_target",
        ),
        CheckConstraint(
            "(actor_user_id IS NOT NULL) <> (actor_agent_id IS NOT NULL)",
            name="ck_learning_adoption_event_single_actor",
        ),
        _postgres_digest_check(
            "authority_snapshot_digest ~ '^[0-9a-f]{64}$' AND "
            "effect_digest ~ '^[0-9a-f]{64}$' AND event_hash ~ '^[0-9a-f]{64}$' AND "
            "(previous_hash IS NULL OR previous_hash ~ '^[0-9a-f]{64}$')",
            "ck_learning_adoption_event_digests",
        ),
        Index("ix_learning_adoption_event_candidate", "tenant_id", "candidate_id", "sequence"),
    )


class LearningContributionLineage(Base):
    __tablename__ = "learning_contribution_lineage"

    contribution_id = Column(String(96), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    candidate_id = Column(String(96), nullable=False)
    source_kind = Column(String(32), nullable=False)
    source_ref = Column(String(256), nullable=False)
    source_digest = Column(String(64), nullable=False)
    epistemic_class = Column(String(32), nullable=False)
    rights_basis = Column(String(32), nullable=False)
    consent_ref = Column(String(256), nullable=True)
    contribution_digest = Column(String(64), nullable=False)
    contribution_sequence = Column(Integer, nullable=False, server_default=FetchedValue())
    contribution_batch_offset = Column(Integer, nullable=False, server_default=FetchedValue())
    contribution_batch_length = Column(Integer, nullable=False, server_default=FetchedValue())
    contribution_batch_digest = Column(String(64), nullable=False, server_default=FetchedValue())
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("tenant_id", "contribution_id", name="uq_learning_contribution_tenant_id"),
        ForeignKeyConstraint(
            ["tenant_id", "candidate_id"],
            ["learning_candidates.tenant_id", "learning_candidates.candidate_id"],
            name="fk_learning_contribution_candidate",
        ),
        _postgres_digest_check(
            "source_digest ~ '^[0-9a-f]{64}$' AND contribution_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_contribution_digests",
        ),
        CheckConstraint(
            "contribution_sequence >= 0", name="ck_learning_contribution_sequence_nonnegative"
        ),
        CheckConstraint(
            "contribution_batch_offset >= 0 AND contribution_batch_length BETWEEN 1 AND 256",
            name="ck_learning_contribution_batch_bounds",
        ),
        CheckConstraint(
            "contribution_sequence >= contribution_batch_offset AND "
            "contribution_sequence < contribution_batch_offset + contribution_batch_length",
            name="ck_learning_contribution_batch_membership",
        ),
        _postgres_digest_check(
            "contribution_batch_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_contribution_batch_digest",
        ),
        UniqueConstraint(
            "tenant_id",
            "candidate_id",
            "contribution_sequence",
            name="uq_learning_contribution_candidate_sequence",
        ),
        Index("ix_learning_contribution_candidate", "tenant_id", "candidate_id"),
        Index("ix_learning_contribution_source", "tenant_id", "source_kind", "source_ref"),
    )


class LearningRightsEvent(Base):
    __tablename__ = "learning_rights_events"

    rights_event_id = Column(String(96), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    contribution_id = Column(String(96), nullable=False)
    event_kind = Column(String(16), nullable=False)
    authority_ref = Column(String(256), nullable=False)
    event_digest = Column(String(64), nullable=False)
    actor_user_id = Column(String(64), nullable=True)
    actor_agent_id = Column(String(64), nullable=True)
    reason = Column(Text, nullable=False)
    effective_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("tenant_id", "rights_event_id", name="uq_learning_rights_event_tenant_id"),
        ForeignKeyConstraint(
            ["tenant_id", "contribution_id"],
            [
                "learning_contribution_lineage.tenant_id",
                "learning_contribution_lineage.contribution_id",
            ],
            name="fk_learning_rights_event_contribution",
        ),
        CheckConstraint(
            "event_kind IN ('grant','withdraw','expire','supersede')",
            name="ck_learning_rights_event_kind",
        ),
        _postgres_digest_check(
            "event_digest ~ '^[0-9a-f]{64}$'", "ck_learning_rights_event_digest"
        ),
        Index(
            "ix_learning_rights_event_contribution", "tenant_id", "contribution_id", "effective_at"
        ),
    )


class LearningContinuationJob(Base):
    """Immutable Learning horizon bound to the canonical Agent goal authority."""

    __tablename__ = "learning_continuation_jobs"

    continuation_id = Column(String(96), primary_key=True)
    run_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), primary_key=True)
    user_id = Column(String(64), primary_key=True)
    authority_epoch = Column(BigInteger, nullable=False)
    idempotency_key = Column(String(128), nullable=False)
    processor_kind = Column(String(48), nullable=False)
    source_refs = Column(JSON, nullable=False)
    source_count = Column(BigInteger, nullable=False)
    sources_per_iteration = Column(BigInteger, nullable=False)
    source_refs_digest = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint(
            "run_id", "tenant_id", "user_id", name="uq_learning_continuation_run_identity"
        ),
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "idempotency_key",
            name="uq_learning_continuation_principal_idempotency",
        ),
        UniqueConstraint(
            "continuation_id",
            "run_id",
            "tenant_id",
            "user_id",
            name="uq_learning_continuation_identity",
        ),
        ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_learning_continuation_goal_run",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "authority_epoch >= 1 AND source_count >= 1 AND sources_per_iteration >= 1",
            name="ck_learning_continuation_bounds",
        ),
        CheckConstraint(
            "processor_kind = 'governed-source-reachability-v1'",
            name="ck_learning_continuation_processor",
        ),
        _postgres_digest_check(
            "source_refs_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_continuation_source_digest",
        ),
        _postgres_digest_check(
            "jsonb_typeof(source_refs::jsonb) = 'array' AND "
            "jsonb_array_length(source_refs::jsonb) = source_count",
            "ck_learning_continuation_source_shape",
        ),
        Index(
            "ix_learning_continuation_principal",
            "tenant_id",
            "user_id",
            "continuation_id",
        ),
    )


class LearningContinuationStep(Base):
    """Append-only result of one bounded, idempotent Learning iteration."""

    __tablename__ = "learning_continuation_steps"

    step_id = Column(String(96), primary_key=True)
    continuation_id = Column(String(96), nullable=False)
    run_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), primary_key=True)
    user_id = Column(String(64), primary_key=True)
    iteration_number = Column(BigInteger, nullable=False)
    start_offset = Column(BigInteger, nullable=False)
    end_offset = Column(BigInteger, nullable=False)
    processed_source_refs = Column(JSON, nullable=False)
    evidence_refs = Column(JSON, nullable=False)
    step_digest = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        ForeignKeyConstraint(
            ["continuation_id", "run_id", "tenant_id", "user_id"],
            [
                "learning_continuation_jobs.continuation_id",
                "learning_continuation_jobs.run_id",
                "learning_continuation_jobs.tenant_id",
                "learning_continuation_jobs.user_id",
            ],
            name="fk_learning_continuation_step_job",
            ondelete="RESTRICT",
        ),
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "continuation_id",
            "iteration_number",
            name="uq_learning_continuation_step_iteration",
        ),
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "continuation_id",
            "start_offset",
            name="uq_learning_continuation_step_offset",
        ),
        CheckConstraint(
            "iteration_number >= 1 AND start_offset >= 0 AND end_offset > start_offset",
            name="ck_learning_continuation_step_bounds",
        ),
        _postgres_digest_check(
            "step_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_continuation_step_digest",
        ),
        _postgres_digest_check(
            "jsonb_typeof(processed_source_refs::jsonb) = 'array' AND "
            "jsonb_typeof(evidence_refs::jsonb) = 'array' AND "
            "jsonb_array_length(processed_source_refs::jsonb) = end_offset - start_offset AND "
            "jsonb_array_length(evidence_refs::jsonb) = end_offset - start_offset",
            "ck_learning_continuation_step_shape",
        ),
        Index(
            "ix_learning_continuation_step_progress",
            "tenant_id",
            "user_id",
            "continuation_id",
            "iteration_number",
        ),
    )


class LearningLegacyQuarantine(Base):
    __tablename__ = "learning_legacy_quarantine"

    quarantine_id = Column(String(96), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    source_table = Column(String(32), nullable=False)
    source_id = Column(String(128), nullable=False)
    product_id = Column(String(64), nullable=True)
    snapshot_digest = Column(String(64), nullable=False)
    reason = Column(String(32), nullable=False)
    observed_metadata = Column(JSON, nullable=False)
    migration_batch_digest = Column(String(64), nullable=False)
    quarantined_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("source_table", "source_id", name="uq_learning_legacy_source"),
        CheckConstraint(
            "source_table IN ('datasets','training_jobs','model_records','model_versions','feedback_samples')",
            name="ck_learning_legacy_source_table",
        ),
        CheckConstraint(
            "reason IN ('missing_provenance','missing_rights','unverified_evaluation',"
            "'legacy_production_observation','legacy_unscoped')",
            name="ck_learning_legacy_reason",
        ),
        _postgres_digest_check(
            "snapshot_digest ~ '^[0-9a-f]{64}$' AND migration_batch_digest ~ '^[0-9a-f]{64}$'",
            "ck_learning_legacy_digests",
        ),
        Index("ix_learning_legacy_tenant", "tenant_id", "source_table"),
    )
