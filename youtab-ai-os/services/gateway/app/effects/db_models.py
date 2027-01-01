"""Tenant-safe persistence models for the typed external-effect journal.

Intents, receipts, and compensation plans are immutable evidence. Attempts are
retained mutable coordination. Only bounded references and digests are stored;
credentials, provider payloads, prompts, and tool output do not belong here.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    SmallInteger,
    String,
    UniqueConstraint,
    text,
)


def _digest_check(column: str, name: str) -> CheckConstraint:
    """Backend-portable storage shape; typed contracts enforce exact hex."""

    return CheckConstraint(f"length({column}) = 64 AND {column} = lower({column})", name=name)


class EffectIntentRow(Base):
    """Immutable authority snapshot for one exact external effect."""

    __tablename__ = "effect_intents"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    principal_user_id = Column(String(64), nullable=False)
    actor_kind = Column(String(16), nullable=False)
    actor_id = Column(String(128), nullable=False)
    agent_id = Column(String(128), nullable=True)
    agent_goal_run_id = Column(String(64), nullable=True)
    delegation_lease_id = Column(String(128), nullable=False)
    delegation_epoch = Column(String(128), nullable=False)
    operation_key = Column(String(128), nullable=False)
    operation_version = Column(String(64), nullable=False)
    effect_kind = Column(String(64), nullable=False)
    schema_id = Column(String(128), nullable=False)
    schema_version = Column(String(64), nullable=False)
    resource_ref = Column(String(256), nullable=False)
    resource_version = Column(String(64), nullable=False)
    arguments_ref = Column(String(256), nullable=False)
    arguments_digest = Column(String(64), nullable=False)
    capability = Column(String(128), nullable=False)
    delegation_authority_epoch = Column(String(128), nullable=False)
    policy_epoch = Column(String(128), nullable=False)
    adapter_id = Column(String(128), nullable=False)
    adapter_version = Column(String(64), nullable=False)
    credential_scope_ref = Column(String(128), nullable=False)
    credential_version = Column(String(64), nullable=False)
    risk = Column(String(16), nullable=False)
    budget_microunits = Column(BigInteger, nullable=False)
    preconditions_ref = Column(String(256), nullable=False)
    preconditions_digest = Column(String(64), nullable=False)
    postconditions_ref = Column(String(256), nullable=False)
    postconditions_digest = Column(String(64), nullable=False)
    reversibility = Column(String(24), nullable=False)
    approval_required = Column(Boolean, nullable=False)
    approval_checkpoint_id = Column(String(64), nullable=True)
    approval_decision_id = Column(String(64), nullable=True)
    approval_decision_kind = Column(String(32), nullable=True)
    approval_reviewer_user_id = Column(String(64), nullable=True)
    approval_effect_digest = Column(String(64), nullable=True)
    approval_policy_epoch = Column(String(128), nullable=True)
    approval_delegation_authority_epoch = Column(String(128), nullable=True)
    approval_reviewer_authority_epoch = Column(String(128), nullable=True)
    authorization_kind = Column(String(32), nullable=True)
    authorization_actor_id = Column(String(128), nullable=True)
    machine_authority_id = Column(String(128), nullable=True)
    machine_authority_version = Column(String(64), nullable=True)
    approval_expires_at = Column(DateTime(timezone=True), nullable=True)
    approval_request_id = Column(String(64), nullable=True)
    approval_consumption_id = Column(String(64), nullable=True)
    idempotency_key = Column(String(128), nullable=False)
    intent_digest = Column(String(64), nullable=False)
    max_attempts = Column(SmallInteger, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint("id", "tenant_id", name="uq_effect_intent_tenant_identity"),
        UniqueConstraint(
            "id", "tenant_id", "principal_user_id", name="uq_effect_intent_actor_identity"
        ),
        UniqueConstraint(
            "id", "tenant_id", "reversibility", name="uq_effect_intent_reversibility_identity"
        ),
        UniqueConstraint(
            "tenant_id",
            "actor_kind",
            "actor_id",
            "idempotency_key",
            name="uq_effect_intent_actor_idempotency",
        ),
        UniqueConstraint(
            "id",
            "tenant_id",
            "adapter_id",
            "adapter_version",
            name="uq_effect_intent_adapter_identity",
        ),
        UniqueConstraint("approval_consumption_id", name="uq_effect_intent_consumption_once"),
        ForeignKeyConstraint(
            ["principal_user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_effect_intent_actor_tenant",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            [
                "approval_consumption_id",
                "tenant_id",
                "approval_request_id",
                "id",
                "approval_effect_digest",
                "approval_policy_epoch",
                "approval_delegation_authority_epoch",
                "approval_reviewer_authority_epoch",
                "authorization_kind",
                "authorization_actor_id",
                "machine_authority_id",
                "machine_authority_version",
                "approval_expires_at",
            ],
            [
                "effect_approval_consumptions.id",
                "effect_approval_consumptions.tenant_id",
                "effect_approval_consumptions.approval_request_id",
                "effect_approval_consumptions.intent_id",
                "effect_approval_consumptions.intent_digest",
                "effect_approval_consumptions.policy_epoch",
                "effect_approval_consumptions.delegation_authority_epoch",
                "effect_approval_consumptions.reviewer_authority_epoch",
                "effect_approval_consumptions.authorization_kind",
                "effect_approval_consumptions.authorization_actor_id",
                "effect_approval_consumptions.machine_authority_id",
                "effect_approval_consumptions.machine_authority_version",
                "effect_approval_consumptions.approval_expires_at",
            ],
            name="fk_effect_intent_canonical_approval",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["agent_goal_run_id", "tenant_id", "principal_user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_effect_intent_goal_principal",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "actor_kind IN ('user','agent','service')", name="ck_effect_intent_actor_kind"
        ),
        CheckConstraint(
            "(actor_kind = 'user' AND actor_id = principal_user_id AND agent_id IS NULL) OR "
            "(actor_kind = 'agent' AND actor_id = agent_id AND agent_id IS NOT NULL) OR "
            "(actor_kind = 'service' AND agent_id IS NULL)",
            name="ck_effect_intent_actor_shape",
        ),
        CheckConstraint("risk IN ('low','medium','high','critical')", name="ck_effect_intent_risk"),
        CheckConstraint(
            "reversibility IN ('reversible','compensatable','irreversible')",
            name="ck_effect_intent_reversibility",
        ),
        CheckConstraint(
            "budget_microunits BETWEEN 0 AND 1000000000000000000",
            name="ck_effect_intent_budget",
        ),
        CheckConstraint(
            "policy_epoch <> 'legacy-unversioned' "
            "AND delegation_authority_epoch <> 'legacy-unversioned'",
            name="ck_effect_intent_authority_epochs",
        ),
        CheckConstraint(
            "approval_required = true AND approval_checkpoint_id IS NULL "
            "AND approval_decision_id IS NULL AND approval_decision_kind IS NULL "
            "AND approval_request_id IS NOT NULL AND approval_consumption_id IS NOT NULL "
            "AND approval_effect_digest = intent_digest "
            "AND approval_policy_epoch = policy_epoch "
            "AND approval_delegation_authority_epoch = delegation_authority_epoch "
            "AND approval_reviewer_authority_epoch IS NOT NULL "
            "AND authorization_kind IN ('human_review','machine_policy') "
            "AND authorization_actor_id IS NOT NULL "
            "AND machine_authority_id IS NOT NULL AND machine_authority_version IS NOT NULL "
            "AND approval_expires_at IS NOT NULL AND approval_expires_at > created_at "
            "AND ((authorization_kind = 'human_review' "
            "AND approval_reviewer_user_id IS NOT NULL "
            "AND approval_reviewer_user_id <> principal_user_id "
            "AND authorization_actor_id = approval_reviewer_user_id "
            "AND approval_reviewer_authority_epoch <> 'not-applicable' "
            "AND machine_authority_id = 'not-applicable' "
            "AND machine_authority_version = 'not-applicable') OR "
            "(authorization_kind = 'machine_policy' "
            "AND approval_reviewer_user_id IS NULL "
            "AND authorization_actor_id = machine_authority_id "
            "AND approval_reviewer_authority_epoch = 'not-applicable' "
            "AND machine_authority_id <> 'not-applicable' "
            "AND machine_authority_version <> 'not-applicable'))",
            name="ck_effect_intent_approval_shape",
        ),
        CheckConstraint(
            "risk NOT IN ('high','critical') OR authorization_kind = 'human_review'",
            name="ck_effect_intent_high_risk_approval",
        ),
        CheckConstraint(
            "reversibility <> 'irreversible' OR authorization_kind = 'human_review'",
            name="ck_effect_intent_irreversible_approval",
        ),
        _digest_check("arguments_digest", "ck_effect_intent_arguments_digest"),
        _digest_check("preconditions_digest", "ck_effect_intent_preconditions_digest"),
        _digest_check("postconditions_digest", "ck_effect_intent_postconditions_digest"),
        _digest_check("intent_digest", "ck_effect_intent_digest"),
        CheckConstraint(
            "approval_effect_digest IS NULL OR "
            "(length(approval_effect_digest) = 64 AND approval_effect_digest = lower(approval_effect_digest))",
            name="ck_effect_intent_approval_digest",
        ),
        CheckConstraint("max_attempts BETWEEN 1 AND 101", name="ck_effect_intent_max_attempts"),
        Index("ix_effect_intent_tenant_actor_created", "tenant_id", "actor_id", "created_at"),
        Index("ix_effect_intent_tenant_goal", "tenant_id", "agent_goal_run_id"),
        Index("ix_effect_intent_tenant_kind_created", "tenant_id", "effect_kind", "created_at"),
    )


class EffectApprovalRequestRow(Base):
    """Immutable server-reconstructed intent snapshot awaiting one reviewer decision."""

    __tablename__ = "effect_approval_requests"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    principal_user_id = Column(String(64), nullable=False)
    proposal_id = Column(String(128), nullable=False)
    intent_id = Column(String(64), nullable=False)
    authorization_kind = Column(String(32), nullable=False)
    intent_digest = Column(String(64), nullable=False)
    policy_epoch = Column(String(128), nullable=False)
    delegation_authority_epoch = Column(String(128), nullable=False)
    reviewer_authority_epoch = Column(String(128), nullable=False)
    machine_authority_id = Column(String(128), nullable=False)
    machine_authority_version = Column(String(64), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    reviewer_role_ids = Column(JSON, nullable=False)
    reviewer_user_ids = Column(JSON, nullable=False)
    draft_payload = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint("id", "tenant_id", name="uq_effect_approval_request_tenant"),
        UniqueConstraint("tenant_id", "proposal_id", name="uq_effect_approval_request_proposal"),
        UniqueConstraint(
            "id",
            "tenant_id",
            "intent_id",
            "authorization_kind",
            "intent_digest",
            "policy_epoch",
            "delegation_authority_epoch",
            "reviewer_authority_epoch",
            "machine_authority_id",
            "machine_authority_version",
            "expires_at",
            name="uq_effect_approval_request_authority",
        ),
        ForeignKeyConstraint(
            ["principal_user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_effect_approval_request_principal_tenant",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "policy_epoch <> 'legacy-unversioned'", name="ck_effect_approval_request_policy_epoch"
        ),
        CheckConstraint(
            "delegation_authority_epoch <> 'legacy-unversioned'",
            name="ck_effect_approval_request_authority_epoch",
        ),
        CheckConstraint(
            "(authorization_kind = 'human_review' "
            "AND reviewer_authority_epoch <> 'not-applicable' "
            "AND machine_authority_id = 'not-applicable' "
            "AND machine_authority_version = 'not-applicable') OR "
            "(authorization_kind = 'machine_policy' "
            "AND reviewer_authority_epoch = 'not-applicable' "
            "AND machine_authority_id <> 'not-applicable' "
            "AND machine_authority_version <> 'not-applicable')",
            name="ck_effect_approval_request_authorization_shape",
        ),
        _digest_check("intent_digest", "ck_effect_approval_request_digest"),
        Index("ix_effect_approval_request_tenant_created", "tenant_id", "created_at"),
    )


class EffectApprovalConsumptionRow(Base):
    """Immutable, one-time reviewer decision bound to one canonical request."""

    __tablename__ = "effect_approval_consumptions"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    approval_request_id = Column(String(64), nullable=False)
    intent_id = Column(String(64), nullable=False)
    authorization_kind = Column(String(32), nullable=False)
    authorization_actor_id = Column(String(128), nullable=False)
    reviewer_user_id = Column(String(64), nullable=True)
    reviewer_role_id = Column(String(64), nullable=True)
    decision = Column(String(24), nullable=False)
    intent_digest = Column(String(64), nullable=False)
    policy_epoch = Column(String(128), nullable=False)
    delegation_authority_epoch = Column(String(128), nullable=False)
    reviewer_authority_epoch = Column(String(128), nullable=False)
    machine_authority_id = Column(String(128), nullable=False)
    machine_authority_version = Column(String(64), nullable=False)
    approval_expires_at = Column(DateTime(timezone=True), nullable=False)
    consumed_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint("approval_request_id", name="uq_effect_approval_consumption_once"),
        UniqueConstraint(
            "id",
            "tenant_id",
            "approval_request_id",
            "intent_id",
            "authorization_kind",
            "authorization_actor_id",
            "intent_digest",
            "policy_epoch",
            "delegation_authority_epoch",
            "reviewer_authority_epoch",
            "machine_authority_id",
            "machine_authority_version",
            "approval_expires_at",
            name="uq_effect_approval_consumption_authority",
        ),
        ForeignKeyConstraint(
            [
                "approval_request_id",
                "tenant_id",
                "intent_id",
                "authorization_kind",
                "intent_digest",
                "policy_epoch",
                "delegation_authority_epoch",
                "reviewer_authority_epoch",
                "machine_authority_id",
                "machine_authority_version",
                "approval_expires_at",
            ],
            [
                "effect_approval_requests.id",
                "effect_approval_requests.tenant_id",
                "effect_approval_requests.intent_id",
                "effect_approval_requests.authorization_kind",
                "effect_approval_requests.intent_digest",
                "effect_approval_requests.policy_epoch",
                "effect_approval_requests.delegation_authority_epoch",
                "effect_approval_requests.reviewer_authority_epoch",
                "effect_approval_requests.machine_authority_id",
                "effect_approval_requests.machine_authority_version",
                "effect_approval_requests.expires_at",
            ],
            name="fk_effect_approval_consumption_exact_request",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["reviewer_user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_effect_approval_consumption_reviewer_tenant",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "(authorization_kind = 'human_review' AND decision = 'approved' "
            "AND reviewer_user_id IS NOT NULL AND reviewer_role_id IS NOT NULL "
            "AND authorization_actor_id = reviewer_user_id "
            "AND reviewer_authority_epoch <> 'not-applicable' "
            "AND machine_authority_id = 'not-applicable' "
            "AND machine_authority_version = 'not-applicable') OR "
            "(authorization_kind = 'machine_policy' AND decision = 'machine_authorized' "
            "AND reviewer_user_id IS NULL AND reviewer_role_id IS NULL "
            "AND authorization_actor_id = machine_authority_id "
            "AND reviewer_authority_epoch = 'not-applicable' "
            "AND machine_authority_id <> 'not-applicable' "
            "AND machine_authority_version <> 'not-applicable')",
            name="ck_effect_approval_consumption_authorization_shape",
        ),
        CheckConstraint(
            "policy_epoch <> 'legacy-unversioned'",
            name="ck_effect_approval_consumption_policy_epoch",
        ),
        CheckConstraint(
            "delegation_authority_epoch <> 'legacy-unversioned'",
            name="ck_effect_approval_consumption_authority_epoch",
        ),
        _digest_check("intent_digest", "ck_effect_approval_consumption_digest"),
    )


class EffectAuthorityFenceRow(Base):
    """Mutable current-authority pointer locked by admission and revocation."""

    __tablename__ = "effect_authority_fences"

    tenant_id = Column(String(64), primary_key=True)
    authority_kind = Column(String(32), primary_key=True)
    authority_key = Column(String(128), primary_key=True)
    current_epoch = Column(String(128), nullable=False)
    record_digest = Column(String(64), nullable=False)
    fence_version = Column(Integer, nullable=False)
    revoked = Column(Boolean, nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint(
            "authority_kind IN ('proposal','operation','resource','credential',"
            "'delegation','policy','reviewer','machine')",
            name="ck_effect_authority_fence_kind",
        ),
        CheckConstraint("fence_version >= 1", name="ck_effect_authority_fence_version"),
        CheckConstraint(
            "current_epoch <> 'legacy-unversioned'",
            name="ck_effect_authority_fence_epoch",
        ),
        _digest_check("record_digest", "ck_effect_authority_fence_digest"),
        Index(
            "ix_effect_authority_fence_tenant_revoked",
            "tenant_id",
            "revoked",
            "authority_kind",
        ),
    )


class EffectAttemptRow(Base):
    """Retained lease/CAS coordination for forward or compensation dispatch."""

    __tablename__ = "effect_attempts"

    id = Column(String(64), primary_key=True)
    intent_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    compensation_id = Column(String(64), nullable=True)
    operation_kind = Column(String(16), nullable=False)
    attempt_number = Column(SmallInteger, nullable=False)
    claim_version = Column(Integer, nullable=False)
    state = Column(String(24), nullable=False)
    lease_owner = Column(String(128), nullable=False)
    lease_token = Column(String(64), nullable=False)
    lease_expires_at = Column(DateTime(timezone=True), nullable=False)
    heartbeat_at = Column(DateTime(timezone=True), nullable=False)
    kill_switch_version = Column(Integer, nullable=False)
    authority_checked_at = Column(DateTime(timezone=True), nullable=False)
    dispatch_started_at = Column(DateTime(timezone=True), nullable=True)
    terminal_receipt_id = Column(String(64), nullable=True)
    terminal_receipt_kind = Column(String(32), nullable=True)
    terminal_outcome = Column(String(24), nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)
    closed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("id", "tenant_id", "intent_id", name="uq_effect_attempt_tenant_identity"),
        ForeignKeyConstraint(
            ["intent_id", "tenant_id"],
            ["effect_intents.id", "effect_intents.tenant_id"],
            name="fk_effect_attempt_intent_tenant",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["compensation_id", "tenant_id", "intent_id"],
            [
                "effect_compensations.id",
                "effect_compensations.tenant_id",
                "effect_compensations.intent_id",
            ],
            name="fk_effect_attempt_compensation_tenant",
            ondelete="RESTRICT",
            use_alter=True,
        ),
        ForeignKeyConstraint(
            [
                "terminal_receipt_id",
                "id",
                "tenant_id",
                "intent_id",
                "terminal_receipt_kind",
                "terminal_outcome",
            ],
            [
                "effect_receipts.id",
                "effect_receipts.attempt_id",
                "effect_receipts.tenant_id",
                "effect_receipts.intent_id",
                "effect_receipts.receipt_kind",
                "effect_receipts.outcome",
            ],
            name="fk_effect_attempt_terminal_receipt",
            ondelete="RESTRICT",
            use_alter=True,
        ),
        CheckConstraint(
            "operation_kind IN ('forward','compensation')", name="ck_effect_attempt_operation_kind"
        ),
        CheckConstraint(
            "(operation_kind = 'forward' AND compensation_id IS NULL) OR "
            "(operation_kind = 'compensation' AND compensation_id IS NOT NULL)",
            name="ck_effect_attempt_operation_shape",
        ),
        CheckConstraint(
            "state IN ('claimed','dispatching','unknown','closed')", name="ck_effect_attempt_state"
        ),
        CheckConstraint(
            "attempt_number BETWEEN 1 AND 101 AND claim_version >= 1 AND kill_switch_version >= 0",
            name="ck_effect_attempt_counters",
        ),
        CheckConstraint(
            "state NOT IN ('dispatching','unknown','closed') OR dispatch_started_at IS NOT NULL",
            name="ck_effect_attempt_dispatch_watermark",
        ),
        CheckConstraint(
            "(state = 'closed' AND terminal_receipt_id IS NOT NULL "
            "AND terminal_receipt_kind IS NOT NULL AND terminal_outcome IS NOT NULL "
            "AND closed_at IS NOT NULL) OR "
            "(state <> 'closed' AND terminal_receipt_id IS NULL "
            "AND terminal_receipt_kind IS NULL AND terminal_outcome IS NULL "
            "AND closed_at IS NULL)",
            name="ck_effect_attempt_terminal_shape",
        ),
        CheckConstraint(
            "state <> 'closed' OR terminal_outcome IN ('applied','not_applied')",
            name="ck_effect_attempt_closed_dispatch_resolved",
        ),
        CheckConstraint(
            "lease_expires_at > started_at AND heartbeat_at >= started_at "
            "AND authority_checked_at >= started_at AND updated_at >= started_at",
            name="ck_effect_attempt_time_order",
        ),
        Index(
            "ux_effect_attempt_forward_number",
            "intent_id",
            "attempt_number",
            unique=True,
            postgresql_where=text("compensation_id IS NULL"),
            sqlite_where=text("compensation_id IS NULL"),
        ),
        Index(
            "ux_effect_attempt_compensation_number",
            "compensation_id",
            "attempt_number",
            unique=True,
            postgresql_where=text("compensation_id IS NOT NULL"),
            sqlite_where=text("compensation_id IS NOT NULL"),
        ),
        Index("ix_effect_attempt_tenant_recovery", "tenant_id", "state", "lease_expires_at"),
        Index("ix_effect_attempt_tenant_intent_started", "tenant_id", "intent_id", "started_at"),
    )


class EffectReceiptRow(Base):
    """Immutable dispatch, reconciliation, or independent-verifier evidence."""

    __tablename__ = "effect_receipts"

    id = Column(String(64), primary_key=True)
    attempt_id = Column(String(64), nullable=False)
    intent_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    receipt_kind = Column(String(32), nullable=False)
    outcome = Column(String(24), nullable=False)
    adapter_name = Column(String(128), nullable=False)
    adapter_version = Column(String(64), nullable=False)
    receipt_number = Column(SmallInteger, nullable=False, server_default="1")
    provider_operation_ref = Column(String(256), nullable=True)
    provider_operation_ref_digest = Column(String(64), nullable=True)
    provider_receipt_digest = Column(String(64), nullable=True)
    observation_digest = Column(String(64), nullable=False)
    evidence_digest = Column(String(64), nullable=False)
    verifier_name = Column(String(128), nullable=True)
    verifier_version = Column(String(64), nullable=True)
    verifier_policy_version = Column(String(128), nullable=True)
    observed_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["attempt_id", "tenant_id", "intent_id"],
            ["effect_attempts.id", "effect_attempts.tenant_id", "effect_attempts.intent_id"],
            name="fk_effect_receipt_attempt_tenant",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["intent_id", "tenant_id", "adapter_name", "adapter_version"],
            [
                "effect_intents.id",
                "effect_intents.tenant_id",
                "effect_intents.adapter_id",
                "effect_intents.adapter_version",
            ],
            name="fk_effect_receipt_exact_adapter",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("id", "tenant_id", "intent_id", name="uq_effect_receipt_tenant_identity"),
        UniqueConstraint(
            "id",
            "attempt_id",
            "tenant_id",
            "intent_id",
            "receipt_kind",
            "outcome",
            name="uq_effect_receipt_terminal_identity",
        ),
        UniqueConstraint(
            "attempt_id", "receipt_kind", "evidence_digest", name="uq_effect_receipt_evidence"
        ),
        CheckConstraint(
            "receipt_kind IN ('dispatch_result','indeterminate_classification',"
            "'reconciliation','postcondition')",
            name="ck_effect_receipt_kind",
        ),
        CheckConstraint(
            "(receipt_kind IN ('dispatch_result','reconciliation') "
            "AND outcome IN ('applied','not_applied','unknown')) OR "
            "(receipt_kind = 'indeterminate_classification' AND outcome = 'unknown') OR "
            "(receipt_kind = 'postcondition' "
            "AND outcome IN ('verified','rejected','inconclusive'))",
            name="ck_effect_receipt_kind_outcome",
        ),
        CheckConstraint(
            "(receipt_kind = 'postcondition' AND verifier_name IS NOT NULL "
            "AND verifier_version IS NOT NULL AND verifier_policy_version IS NOT NULL) OR "
            "(receipt_kind <> 'postcondition' AND verifier_name IS NULL "
            "AND verifier_version IS NULL AND verifier_policy_version IS NULL)",
            name="ck_effect_receipt_verifier_shape",
        ),
        _digest_check("evidence_digest", "ck_effect_receipt_evidence_digest"),
        CheckConstraint("receipt_number BETWEEN 1 AND 1000", name="ck_effect_receipt_number"),
        CheckConstraint(
            "provider_operation_ref_digest IS NULL OR "
            "(length(provider_operation_ref_digest) = 64 "
            "AND provider_operation_ref_digest = lower(provider_operation_ref_digest))",
            name="ck_effect_receipt_provider_operation_digest",
        ),
        CheckConstraint(
            "provider_receipt_digest IS NULL OR "
            "(length(provider_receipt_digest) = 64 "
            "AND provider_receipt_digest = lower(provider_receipt_digest))",
            name="ck_effect_receipt_provider_digest",
        ),
        CheckConstraint(
            "length(observation_digest) = 64 AND observation_digest = lower(observation_digest)",
            name="ck_effect_receipt_observation_digest",
        ),
        Index(
            "ux_effect_receipt_provider_operation",
            "tenant_id",
            "adapter_name",
            "provider_operation_ref",
            unique=True,
            postgresql_where=text("provider_operation_ref IS NOT NULL"),
            sqlite_where=text("provider_operation_ref IS NOT NULL"),
        ),
        Index(
            "ux_effect_receipt_verified_postcondition",
            "intent_id",
            unique=True,
            postgresql_where=text("receipt_kind = 'postcondition' AND outcome = 'verified'"),
            sqlite_where=text("receipt_kind = 'postcondition' AND outcome = 'verified'"),
        ),
        Index("ix_effect_receipt_tenant_intent_observed", "tenant_id", "intent_id", "observed_at"),
        Index("ix_effect_receipt_tenant_attempt_kind", "tenant_id", "attempt_id", "receipt_kind"),
    )


class EffectCompensationRow(Base):
    """Immutable reverse operation, admitted only for compensatable intents."""

    __tablename__ = "effect_compensations"

    id = Column(String(64), primary_key=True)
    intent_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    intent_reversibility = Column(String(24), nullable=False, server_default="compensatable")
    effect_kind = Column(String(64), nullable=False)
    schema_id = Column(String(128), nullable=False)
    schema_version = Column(String(64), nullable=False)
    arguments_ref = Column(String(256), nullable=False)
    arguments_digest = Column(String(64), nullable=False)
    preconditions_ref = Column(String(256), nullable=False)
    preconditions_digest = Column(String(64), nullable=False)
    postconditions_ref = Column(String(256), nullable=False)
    postconditions_digest = Column(String(64), nullable=False)
    idempotency_key = Column(String(128), nullable=False)
    compensation_digest = Column(String(64), nullable=False)
    max_attempts = Column(SmallInteger, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "id", "tenant_id", "intent_id", name="uq_effect_compensation_tenant_identity"
        ),
        UniqueConstraint(
            "tenant_id", "intent_id", "idempotency_key", name="uq_effect_compensation_idempotency"
        ),
        ForeignKeyConstraint(
            ["intent_id", "tenant_id", "intent_reversibility"],
            ["effect_intents.id", "effect_intents.tenant_id", "effect_intents.reversibility"],
            name="fk_effect_compensation_intent_tenant",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "intent_reversibility = 'compensatable'", name="ck_effect_compensation_reversibility"
        ),
        CheckConstraint(
            "max_attempts BETWEEN 1 AND 101", name="ck_effect_compensation_max_attempts"
        ),
        _digest_check("arguments_digest", "ck_effect_compensation_arguments_digest"),
        _digest_check("preconditions_digest", "ck_effect_compensation_preconditions_digest"),
        _digest_check("postconditions_digest", "ck_effect_compensation_postconditions_digest"),
        _digest_check("compensation_digest", "ck_effect_compensation_digest"),
        Index(
            "ix_effect_compensation_tenant_intent_created", "tenant_id", "intent_id", "created_at"
        ),
    )


__all__ = [
    "EffectApprovalConsumptionRow",
    "EffectApprovalRequestRow",
    "EffectAttemptRow",
    "EffectAuthorityFenceRow",
    "EffectCompensationRow",
    "EffectIntentRow",
    "EffectReceiptRow",
]
