"""Durable, tenant-bound persistence records for honest agent goal runs.

The mutable ``AgentGoalRun`` row is coordination state.  Attempts,
checkpoints, and evidence are separate append-only journals so retries and
verification never rewrite history.  Deliberately absent are prompt, tool
input/output, and secret-bearing payload columns; callers persist only bounded
identifiers and SHA-256 digests here.
"""

from __future__ import annotations

from datetime import datetime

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
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

GOAL_RUN_STATES: tuple[str, ...] = (
    "queued",
    "running",
    "awaiting_approval",
    "blocked",
    "succeeded",
    "failed",
    "cancelled",
    "expired",
    # A child whose parent reached a terminal state, or whose worker died and
    # could not be recovered, is honestly terminal on its own axis: it did not
    # succeed, fail on its own merits, get cancelled by its user, or outlive a
    # deadline.  It was severed from the authority that funded it.  See
    # ``app.agents.child_runtime.reap_orphaned_child_grants``.
    "orphaned",
)
TERMINAL_GOAL_RUN_STATES: tuple[str, ...] = (
    "succeeded",
    "failed",
    "cancelled",
    "expired",
    "orphaned",
)


class AgentGoalRun(Base):
    """Mutable CAS projection for one durable goal execution."""

    __tablename__ = "agent_goal_runs"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=False)
    goal_id = Column(String(128), nullable=False)
    agent_id = Column(String(128), nullable=False)
    delegation_lease_id = Column(String(128), nullable=False)
    delegation_issued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    delegation_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    authority_epoch = Column(Integer, nullable=False)
    verifier_name = Column(String(128), nullable=False)
    verifier_version = Column(String(128), nullable=False)
    verifier_policy_version = Column(String(128), nullable=False)
    idempotency_key = Column(String(128), nullable=False)
    # Digest only: the objective itself belongs to an authorised memory or task
    # record, never to this operational table.
    goal_digest = Column(String(64), nullable=False)

    state: Mapped[str] = mapped_column(String(24), nullable=False, server_default="queued")
    version: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    max_attempts = Column(SmallInteger, nullable=False)
    max_iterations = Column(Integer, nullable=False)
    max_elapsed_seconds = Column(Integer, nullable=False)
    max_cost_microunits = Column(BigInteger, nullable=False)
    max_input_tokens = Column(BigInteger, nullable=False)
    max_output_tokens = Column(BigInteger, nullable=False)
    attempts_started = Column(SmallInteger, nullable=False, server_default="0")
    iterations_completed = Column(Integer, nullable=False, server_default="0")
    cost_microunits = Column(BigInteger, nullable=False, server_default="0")
    input_tokens = Column(BigInteger, nullable=False, server_default="0")
    output_tokens = Column(BigInteger, nullable=False, server_default="0")

    # Recursive-delegation lineage and grant conservation (ADR-0045).  A root run
    # has no parent and ``spawn_depth`` 0; a child names the run that funded it and
    # sits strictly deeper, which makes the delegation tree well-founded without a
    # depth *cap*.  A child's ``max_*`` grant columns above are a share carved from
    # its parent's remaining budget and reserved on the parent row, so the sum of a
    # whole subtree can never exceed the root grant.  ``grant_settled`` records that
    # the unused remainder of this child's carved share has been returned to its
    # parent exactly once, which is what makes crash recovery neither leak nor
    # double-charge.
    parent_run_id = Column(String(64), nullable=True)
    spawn_depth = Column(Integer, nullable=False, server_default="0")
    grant_settled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )

    lease_owner: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    cancel_requested_at = Column(DateTime(timezone=True), nullable=True)
    cancel_requested_by_user_id = Column(String(64), nullable=True)
    blocked_reason_code = Column(String(48), nullable=True)
    failure_code: Mapped[str | None] = mapped_column(String(48), nullable=True)

    verified_marker = Column(Boolean, nullable=False, server_default=text("false"))
    verifier_receipt_id = Column(String(128), nullable=True)
    verifier_receipt_digest = Column(String(64), nullable=True)
    verified_at = Column(DateTime(timezone=True), nullable=True)

    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    terminal_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "idempotency_key",
            name="uq_agent_goal_run_principal_idempotency",
        ),
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "delegation_lease_id",
            name="uq_agent_goal_run_principal_lease",
        ),
        UniqueConstraint("id", "tenant_id", "user_id", name="uq_agent_goal_run_identity"),
        CheckConstraint(
            "state IN ('queued','running','awaiting_approval','blocked',"
            "'succeeded','failed','cancelled','expired','orphaned')",
            name="ck_agent_goal_run_state",
        ),
        CheckConstraint(
            "max_attempts BETWEEN 1 AND 101 AND max_iterations BETWEEN 1 AND 10000 "
            "AND max_elapsed_seconds BETWEEN 1 AND 31536000 "
            "AND max_cost_microunits BETWEEN 0 AND 1000000000000000000 "
            "AND max_input_tokens BETWEEN 1 AND 1000000000000 "
            "AND max_output_tokens BETWEEN 1 AND 1000000000000",
            name="ck_agent_goal_run_bounds",
        ),
        CheckConstraint(
            "attempts_started BETWEEN 0 AND max_attempts "
            "AND iterations_completed BETWEEN 0 AND max_iterations "
            "AND cost_microunits BETWEEN 0 AND max_cost_microunits "
            "AND input_tokens BETWEEN 0 AND max_input_tokens "
            "AND output_tokens BETWEEN 0 AND max_output_tokens",
            name="ck_agent_goal_run_counters",
        ),
        CheckConstraint("version >= 1", name="ck_agent_goal_run_version"),
        CheckConstraint("authority_epoch >= 1", name="ck_agent_goal_run_authority_epoch"),
        CheckConstraint(
            "delegation_expires_at > delegation_issued_at",
            name="ck_agent_goal_run_delegation_window",
        ),
        CheckConstraint(
            "((state = 'running') AND lease_owner IS NOT NULL AND lease_token IS NOT NULL "
            "AND lease_expires_at IS NOT NULL AND heartbeat_at IS NOT NULL) OR "
            "((state <> 'running') AND lease_owner IS NULL AND lease_token IS NULL "
            "AND lease_expires_at IS NULL AND heartbeat_at IS NULL)",
            name="ck_agent_goal_run_lease_shape",
        ),
        CheckConstraint(
            "(state IN ('succeeded','failed','cancelled','expired','orphaned')) "
            "= (terminal_at IS NOT NULL)",
            name="ck_agent_goal_run_terminal_time",
        ),
        # Lineage is well-founded: a root funds itself (no parent, depth 0); a
        # child names its funder and is strictly deeper.  ``spawn_depth`` is an
        # ordering invariant, never compared against a fixed ceiling.
        CheckConstraint(
            "(parent_run_id IS NULL AND spawn_depth = 0) OR "
            "(parent_run_id IS NOT NULL AND spawn_depth >= 1)",
            name="ck_agent_goal_run_lineage",
        ),
        # A child may not be its own parent, which would be a zero-length cycle.
        CheckConstraint(
            "parent_run_id IS NULL OR parent_run_id <> id", name="ck_agent_goal_run_not_self_parent"
        ),
        # The unused remainder of a carved share is returned exactly once, and only
        # after the child is terminal — a still-running child's share is still live.
        CheckConstraint(
            "grant_settled = false OR state IN "
            "('succeeded','failed','cancelled','expired','orphaned')",
            name="ck_agent_goal_run_grant_settled_terminal",
        ),
        CheckConstraint(
            "state <> 'succeeded' OR (verified_marker = true "
            "AND verifier_receipt_id IS NOT NULL AND verifier_receipt_digest IS NOT NULL "
            "AND verified_at IS NOT NULL)",
            name="ck_agent_goal_run_verified_success",
        ),
        CheckConstraint(
            "state <> 'cancelled' OR cancel_requested_at IS NOT NULL",
            name="ck_agent_goal_run_cancelled_was_requested",
        ),
        ForeignKeyConstraint(
            [
                "verifier_receipt_id",
                "id",
                "tenant_id",
                "user_id",
                "verifier_name",
                "verifier_version",
                "verifier_policy_version",
            ],
            [
                "agent_goal_evidence.id",
                "agent_goal_evidence.run_id",
                "agent_goal_evidence.tenant_id",
                "agent_goal_evidence.user_id",
                "agent_goal_evidence.verifier_name",
                "agent_goal_evidence.verifier_version",
                "agent_goal_evidence.policy_version",
            ],
            name="fk_agent_goal_run_verified_receipt",
            ondelete="RESTRICT",
            use_alter=True,
        ),
        # Self-referential lineage: a child's parent is another run of the same
        # principal.  Keyed on the tenant/user identity so a child can never name a
        # parent in another tenant.  RESTRICT: an accounted parent may not be
        # deleted out from under the children whose grants it holds.  ``use_alter``
        # because a table cannot declare a foreign key onto itself at CREATE time.
        ForeignKeyConstraint(
            ["parent_run_id", "tenant_id", "user_id"],
            [
                "agent_goal_runs.id",
                "agent_goal_runs.tenant_id",
                "agent_goal_runs.user_id",
            ],
            name="fk_agent_goal_run_parent_identity",
            ondelete="RESTRICT",
            use_alter=True,
        ),
        Index("ix_agent_goal_run_tenant_user_state", "tenant_id", "user_id", "state"),
        Index("ix_agent_goal_run_expired_lease", "state", "lease_expires_at"),
        # Lineage walks (ancestry/cycle checks) and the orphan reaper both query by
        # parent within a principal.
        Index(
            "ix_agent_goal_run_parent",
            "tenant_id",
            "user_id",
            "parent_run_id",
        ),
    )


class AgentGoalAttempt(Base):
    """Immutable proof that one worker won one execution claim."""

    __tablename__ = "agent_goal_attempts"

    id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=False)
    attempt_number = Column(SmallInteger, nullable=False)
    claim_version = Column(Integer, nullable=False)
    lease_owner = Column(String(128), nullable=False)
    lease_token = Column(String(64), nullable=False)
    started_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_agent_goal_attempt_run_identity",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("run_id", "attempt_number", name="uq_agent_goal_attempt_number"),
        UniqueConstraint("run_id", "lease_token", name="uq_agent_goal_attempt_lease_token"),
        CheckConstraint("attempt_number >= 1", name="ck_agent_goal_attempt_number"),
        CheckConstraint("claim_version >= 2", name="ck_agent_goal_attempt_claim_version"),
        Index("ix_agent_goal_attempt_tenant_run", "tenant_id", "run_id"),
    )


class AgentGoalCheckpoint(Base):
    """Immutable, payload-free progress checkpoint for one completed iteration."""

    __tablename__ = "agent_goal_checkpoints"

    id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=False)
    attempt_number = Column(SmallInteger, nullable=False)
    iteration_number = Column(Integer, nullable=False)
    checkpoint_kind = Column(String(32), nullable=False)
    checkpoint_digest = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_agent_goal_checkpoint_run_identity",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("run_id", "iteration_number", name="uq_agent_goal_checkpoint_iteration"),
        CheckConstraint(
            "attempt_number >= 1 AND iteration_number >= 1",
            name="ck_agent_goal_checkpoint_numbers",
        ),
        Index("ix_agent_goal_checkpoint_tenant_run", "tenant_id", "run_id"),
    )


class AgentGoalIterationWork(Base):
    """Durable pre-effect reservation and reconciliation frontier.

    One row is created before an iteration may externalize work.  Its stable
    idempotency key lets a replacement worker reconcile an effect receipt after
    process death without reserving budget or issuing the effect a second time.
    Payloads remain outside this journal; only bounded identifiers and digests
    are retained.
    """

    __tablename__ = "agent_goal_iteration_work"

    id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=False)
    attempt_number = Column(SmallInteger, nullable=False)
    iteration_number = Column(Integer, nullable=False)
    authority_epoch = Column(Integer, nullable=False)
    state = Column(String(24), nullable=False)
    effect_idempotency_key = Column(String(128), nullable=False)
    reserved_cost_microunits = Column(BigInteger, nullable=False)
    reserved_input_tokens = Column(BigInteger, nullable=False)
    reserved_output_tokens = Column(BigInteger, nullable=False)
    effect_intent_id = Column(String(64), nullable=True)
    effect_receipt_id = Column(String(64), nullable=True)
    effect_evidence_digest = Column(String(64), nullable=True)
    observation_digest = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_agent_goal_iteration_work_run_identity",
            ondelete="RESTRICT",
        ),
        UniqueConstraint(
            "run_id", "iteration_number", name="uq_agent_goal_iteration_work_frontier"
        ),
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "effect_idempotency_key",
            name="uq_agent_goal_iteration_effect_key",
        ),
        CheckConstraint(
            "attempt_number >= 1 AND iteration_number >= 1 AND authority_epoch >= 1",
            name="ck_agent_goal_iteration_work_identity",
        ),
        CheckConstraint(
            "state IN ('reserved','observed','checkpointed')",
            name="ck_agent_goal_iteration_work_state",
        ),
        CheckConstraint(
            "reserved_cost_microunits >= 0 AND reserved_input_tokens >= 0 "
            "AND reserved_output_tokens >= 0",
            name="ck_agent_goal_iteration_work_budget",
        ),
        CheckConstraint(
            "(effect_intent_id IS NULL AND effect_receipt_id IS NULL "
            "AND effect_evidence_digest IS NULL) OR "
            "(effect_intent_id IS NOT NULL AND effect_receipt_id IS NOT NULL "
            "AND length(effect_evidence_digest) = 64 "
            "AND effect_evidence_digest = lower(effect_evidence_digest))",
            name="ck_agent_goal_iteration_effect_binding",
        ),
        CheckConstraint(
            "(state = 'reserved' AND observation_digest IS NULL) OR "
            "(state IN ('observed','checkpointed') "
            "AND length(observation_digest) = 64 "
            "AND observation_digest = lower(observation_digest))",
            name="ck_agent_goal_iteration_observation",
        ),
        Index("ix_agent_goal_iteration_work_run_state", "run_id", "state"),
    )


class AgentGoalQueueItem(Base):
    """Transactional outbox and durable lease for one continuation stage."""

    __tablename__ = "agent_goal_queue"

    id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=False)
    stage_number = Column(Integer, nullable=False)
    attempt_number = Column(SmallInteger, nullable=False)
    checkpoint_evidence_id = Column(String(64), nullable=False)
    checkpoint_digest = Column(String(64), nullable=False)
    reason_code = Column(String(48), nullable=False)
    signing_key_version = Column(Integer, nullable=False)
    authority_epoch = Column(Integer, nullable=False)
    goal_digest = Column(String(64), nullable=False)
    idempotency_key = Column(String(128), nullable=False)
    parent_run_id = Column(String(64), nullable=True)
    spawn_depth = Column(Integer, nullable=False)
    iteration_frontier = Column(Integer, nullable=False)
    cost_microunits = Column(BigInteger, nullable=False)
    input_tokens = Column(BigInteger, nullable=False)
    output_tokens = Column(BigInteger, nullable=False)
    contract_payload = Column(JSON, nullable=False)
    executor_payload_ciphertext = Column(Text, nullable=True)
    executor_payload_digest = Column(String(64), nullable=True)
    previous_envelope_digest = Column(String(64), nullable=False)
    envelope_digest = Column(String(64), nullable=False)
    envelope_signature = Column(String(64), nullable=False)
    state = Column(String(16), nullable=False)
    delivery_attempts = Column(Integer, nullable=False, server_default="0")
    available_at = Column(DateTime(timezone=True), nullable=False)
    lease_owner = Column(String(128), nullable=True)
    lease_token = Column(String(64), nullable=True)
    lease_expires_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_agent_goal_queue_run_identity",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["checkpoint_evidence_id", "run_id", "tenant_id", "user_id"],
            [
                "agent_goal_evidence.id",
                "agent_goal_evidence.run_id",
                "agent_goal_evidence.tenant_id",
                "agent_goal_evidence.user_id",
            ],
            name="fk_agent_goal_queue_checkpoint_evidence",
            ondelete="RESTRICT",
            use_alter=True,
        ),
        UniqueConstraint("run_id", "stage_number", name="uq_agent_goal_queue_stage"),
        CheckConstraint(
            "stage_number >= 2 AND attempt_number >= 1 AND signing_key_version >= 1 "
            "AND authority_epoch >= 1 "
            "AND spawn_depth >= 0 AND iteration_frontier >= 0 AND delivery_attempts >= 0",
            name="ck_agent_goal_queue_counters",
        ),
        CheckConstraint(
            "state IN ('pending','leased','completed','refused')",
            name="ck_agent_goal_queue_state",
        ),
        CheckConstraint(
            "(state = 'pending' AND lease_owner IS NULL AND lease_token IS NULL "
            "AND lease_expires_at IS NULL AND completed_at IS NULL) OR "
            "(state = 'leased' AND lease_owner IS NOT NULL AND lease_token IS NOT NULL "
            "AND lease_expires_at IS NOT NULL AND completed_at IS NULL) OR "
            "(state IN ('completed','refused') AND lease_owner IS NULL AND lease_token IS NULL "
            "AND lease_expires_at IS NULL AND completed_at IS NOT NULL)",
            name="ck_agent_goal_queue_lease_shape",
        ),
        CheckConstraint(
            "length(checkpoint_digest) = 64 AND checkpoint_digest = lower(checkpoint_digest) "
            "AND length(goal_digest) = 64 AND goal_digest = lower(goal_digest) "
            "AND length(previous_envelope_digest) = 64 "
            "AND previous_envelope_digest = lower(previous_envelope_digest) "
            "AND length(envelope_digest) = 64 AND envelope_digest = lower(envelope_digest) "
            "AND length(envelope_signature) = 64 "
            "AND envelope_signature = lower(envelope_signature)",
            name="ck_agent_goal_queue_digests",
        ),
        CheckConstraint(
            "(executor_payload_ciphertext IS NULL AND executor_payload_digest IS NULL) OR "
            "(executor_payload_ciphertext IS NOT NULL "
            "AND length(executor_payload_digest) = 64 "
            "AND executor_payload_digest = lower(executor_payload_digest))",
            name="ck_agent_goal_queue_executor_payload",
        ),
        Index("ix_agent_goal_queue_poll", "state", "available_at", "lease_expires_at"),
    )


class AgentGoalEvidence(Base):
    """Immutable digest and verdict; never raw evidence or model content."""

    __tablename__ = "agent_goal_evidence"

    id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=False)
    attempt_number = Column(SmallInteger, nullable=True)
    source_evidence_id = Column(String(128), nullable=True)
    evidence_kind = Column(String(32), nullable=False)
    evidence_digest = Column(String(64), nullable=False)
    verifier_name = Column(String(128), nullable=True)
    verifier_version = Column(String(128), nullable=True)
    policy_version = Column(String(128), nullable=True)
    verdict = Column(String(16), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_agent_goal_evidence_run_identity",
            ondelete="RESTRICT",
        ),
        UniqueConstraint(
            "run_id", "evidence_kind", "evidence_digest", name="uq_agent_goal_evidence_digest"
        ),
        UniqueConstraint(
            "id", "run_id", "tenant_id", "user_id", name="uq_agent_goal_evidence_identity"
        ),
        UniqueConstraint("run_id", "source_evidence_id", name="uq_agent_goal_evidence_source_id"),
        UniqueConstraint(
            "id",
            "run_id",
            "tenant_id",
            "user_id",
            "verifier_name",
            "verifier_version",
            "policy_version",
            name="uq_agent_goal_evidence_receipt_identity",
        ),
        CheckConstraint(
            "attempt_number IS NULL OR attempt_number >= 1",
            name="ck_agent_goal_evidence_attempt",
        ),
        CheckConstraint(
            "verdict IS NULL OR verdict IN ('verified','rejected','inconclusive')",
            name="ck_agent_goal_evidence_verdict",
        ),
        CheckConstraint(
            "evidence_kind <> 'verifier_receipt' OR "
            "(verdict = 'verified' AND verifier_name IS NOT NULL AND verifier_version IS NOT NULL "
            "AND policy_version IS NOT NULL)",
            name="ck_agent_goal_evidence_verified_receipt",
        ),
        Index("ix_agent_goal_evidence_tenant_run", "tenant_id", "run_id"),
    )


__all__ = [
    "AgentGoalAttempt",
    "AgentGoalCheckpoint",
    "AgentGoalEvidence",
    "AgentGoalIterationWork",
    "AgentGoalQueueItem",
    "AgentGoalRun",
    "GOAL_RUN_STATES",
    "TERMINAL_GOAL_RUN_STATES",
]
