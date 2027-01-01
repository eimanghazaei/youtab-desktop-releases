"""ADR-0068 structured Memory Claims: additive normalized substrate + RLS.

Creates the eleven claim tables, then, on PostgreSQL, enforces principal-scoped
Row-Level Security with a FORCE policy set mirroring migration 0096, plus a
partial unique index that makes "one current version per (source, generation,
fingerprint) per scope" a database invariant rather than only an application one.

Expand/contract and fully additive: no existing table, column, row or behaviour
is changed. With every ADR-0068 feature flag OFF (the default), these tables are
simply unused. The downgrade is data-preserving and fail-closed: it refuses
rather than dropping a populated claim table, exactly as 0096/0116 refuse to
discard Memory or verification evidence.

The claim workers connect as the existing ``youtab_memory_maintenance`` role
(NOSUPERUSER NOBYPASSRLS), reused rather than adding a new provisioned role;
this migration refuses to enable FORCE RLS unless that role is correctly
constrained, so the isolation guarantee is never silently weakened.

Self-contained by design (no application import at load time)
-------------------------------------------------------------
This module imports **only** ``sqlalchemy`` and ``alembic`` — never
``app.memory_claims`` — so the complete migration graph loads from the
repository root without ``services/gateway`` on ``sys.path``. Building Alembic's
revision map imports every migration module, so a single migration that imports
``app`` at module level makes ``scripts/ops/check_migration_ancestry.py``
(run from repo root, no ``PYTHONPATH``) fail with "No module named 'app'". A
migration is a frozen historical artifact and must not depend on live
application code, which drifts over time.

The table definitions, enum vocabularies, constants and identifiers below are
frozen copies of ``app/memory_claims/models.py`` and ``app/memory_claims/enums.py``
as of this revision, byte-for-byte equivalent to the ORM schema. Freezing loses
none of the "migration and models can never disagree" guarantee the earlier
ORM-import version relied on: the ``alembic check`` autogenerate drift gate
compares the live ORM ``Base.metadata`` against the schema this migration builds
on every CI run, so any future divergence between this frozen copy and the ORM
models fails that gate rather than passing silently.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0117_memory_claims"
down_revision = "0116_verify_loop_step"
branch_labels = None
depends_on = None

_MAINTENANCE_ROLE = "youtab_memory_maintenance"


# --- Frozen enum vocabularies (app/memory_claims/enums.py, this revision) -----
# Declaration order is preserved because ``_enum_check`` renders the CHECK's
# ``IN (...)`` list in this order; keeping it identical keeps the emitted DDL
# byte-for-byte equal to the ORM's.
_JOB_STATE = (
    "queued",
    "deferred",
    "running",
    "completed",
    "retryable_failed",
    "terminal_failed",
    "cancelled",
    "erased",
)
_ASSERTION_STATE = (
    "extracted",
    "validated",
    "active",
    "superseded",
    "rejected",
    "retracted",
    "erased",
)
_TRUST_SOURCE = (
    "user_declared",
    "user_observed",
    "imported",
    "verified",
    "ai_inferred",
    "ai_generated",
)
_POLARITY = ("positive", "negative", "unknown")
_OBJECT_TYPE = ("string", "number", "boolean", "datetime", "entity", "json")
_SUPERSESSION_EVENT_TYPE = ("supersedes", "reverses", "retracts")
_AUTHORITY_DECISION = ("activate", "reject", "supersede", "retract", "share", "erase")
_ERROR_CLASS = (
    "none",
    "provider_unavailable",
    "provider_timeout",
    "transient_db",
    "invalid_output",
    "unsupported_content",
    "stale_source",
    "erased_source",
    "policy_refused",
    "lease_lost",
)
_PROJECTION_TARGET = ("qdrant", "graph", "federation")
_PROJECTION_OP = ("upsert", "delete")
_OUTBOX_STATE = ("pending", "delivered", "dead")


def _enum_check(column: str, values: tuple[str, ...], name: str) -> sa.CheckConstraint:
    """A CHECK pinning a String column to one frozen enum vocabulary.

    Renders the exact same ``column IN ('a', 'b', ...)`` text (in declaration
    order) as the ORM's ``app.memory_claims.models._enum_check``, so this
    migration and the ORM produce identical DDL.
    """

    joined = ", ".join(f"'{value}'" for value in values)
    return sa.CheckConstraint(f"{column} IN ({joined})", name=name)


# --- Frozen table schema (app/memory_claims/models.py, this revision) ---------
# A migration-local MetaData registry, entirely separate from the live
# ``Base.metadata``. ``upgrade()`` emits DDL from these Table objects; the drift
# gate proves the result equals the ORM schema.
_metadata = sa.MetaData()

_memory_claim_extraction_jobs = sa.Table(
    "memory_claim_extraction_jobs",
    _metadata,
    sa.Column("job_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True, index=True),
    sa.Column("workspace_id", sa.String, nullable=True, index=True),
    sa.Column("agent_id", sa.String, nullable=True, index=True),
    sa.Column("memory_domain", sa.String, nullable=False, index=True),
    sa.Column("source_memory_id", sa.String, nullable=False, index=True),
    sa.Column("source_kind", sa.String, nullable=False),
    sa.Column("source_generation", sa.Integer, nullable=False, server_default=sa.text("1")),
    sa.Column("source_content_hash", sa.String(64), nullable=False),
    sa.Column("purpose", sa.String, nullable=False),
    sa.Column("eligibility_policy_generation", sa.Integer, nullable=False),
    sa.Column("schema_generation", sa.Integer, nullable=False),
    sa.Column("eligibility_reason", sa.String, nullable=True),
    sa.Column("idempotency_key", sa.String(64), nullable=False),
    sa.Column("state", sa.String, nullable=False, server_default="queued"),
    sa.Column("attempts", sa.Integer, nullable=False, server_default=sa.text("0")),
    sa.Column("max_attempts", sa.Integer, nullable=False, server_default=sa.text("5")),
    sa.Column("lease_owner", sa.String, nullable=True),
    sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("error_class", sa.String, nullable=False, server_default="none"),
    sa.Column("last_error", sa.Text, nullable=True),
    sa.Column("routing_decision", sa.JSON, nullable=True),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.Column(
        "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    sa.UniqueConstraint("job_id", "tenant_id", name="uq_claim_job_id_tenant"),
    sa.UniqueConstraint("tenant_id", "idempotency_key", name="uq_claim_job_idempotency"),
    _enum_check("state", _JOB_STATE, "ck_claim_job_state"),
    _enum_check("error_class", _ERROR_CLASS, "ck_claim_job_error_class"),
    sa.CheckConstraint("attempts >= 0", name="ck_claim_job_attempts_nonneg"),
    sa.CheckConstraint(
        "(lease_owner IS NULL) = (lease_expires_at IS NULL)",
        name="ck_claim_job_lease_pair",
    ),
    sa.Index("ix_claim_job_claimable", "state", "next_retry_at"),
    sa.Index("ix_claim_job_scope_source", "tenant_id", "source_memory_id"),
)

_memory_semantic_facts = sa.Table(
    "memory_semantic_facts",
    _metadata,
    sa.Column("fact_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True, index=True),
    sa.Column("workspace_id", sa.String, nullable=True, index=True),
    sa.Column("agent_id", sa.String, nullable=True, index=True),
    sa.Column("memory_domain", sa.String, nullable=False, index=True),
    sa.Column("fingerprint", sa.String(64), nullable=False),
    sa.Column("subject", sa.String, nullable=False),
    sa.Column("predicate", sa.String, nullable=False),
    sa.Column("object_type", sa.String, nullable=False),
    sa.Column("object_value", sa.JSON, nullable=True),
    sa.Column("polarity", sa.String, nullable=False, server_default="positive"),
    sa.Column("qualifiers", sa.JSON, nullable=False),
    sa.Column("version", sa.Integer, nullable=False, server_default=sa.text("1")),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.Column(
        "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.UniqueConstraint("fact_id", "tenant_id", name="uq_claim_fact_id_tenant"),
    sa.UniqueConstraint("tenant_id", "fingerprint", name="uq_claim_fact_fingerprint"),
    _enum_check("object_type", _OBJECT_TYPE, "ck_claim_fact_object_type"),
    _enum_check("polarity", _POLARITY, "ck_claim_fact_polarity"),
    sa.Index("ix_claim_fact_scope", "tenant_id", "memory_domain"),
)

_memory_claim_assertions = sa.Table(
    "memory_claim_assertions",
    _metadata,
    sa.Column("assertion_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True, index=True),
    sa.Column("workspace_id", sa.String, nullable=True, index=True),
    sa.Column("agent_id", sa.String, nullable=True, index=True),
    sa.Column("memory_domain", sa.String, nullable=False, index=True),
    sa.Column("job_id", sa.String, nullable=False, index=True),
    sa.Column("semantic_fact_id", sa.String, nullable=True, index=True),
    sa.Column("source_memory_id", sa.String, nullable=False, index=True),
    sa.Column("source_generation", sa.Integer, nullable=False, server_default=sa.text("1")),
    sa.Column("source_content_hash", sa.String(64), nullable=False),
    sa.Column("fingerprint", sa.String(64), nullable=False),
    sa.Column("slot_fingerprint", sa.String(64), nullable=False, index=True),
    sa.Column("subject", sa.String, nullable=False),
    sa.Column("predicate", sa.String, nullable=False),
    sa.Column("object_type", sa.String, nullable=False),
    sa.Column("object_value", sa.JSON, nullable=True),
    sa.Column("polarity", sa.String, nullable=False, server_default="positive"),
    sa.Column("qualifiers", sa.JSON, nullable=False),
    sa.Column("unit", sa.String, nullable=True),
    sa.Column("locale", sa.String, nullable=True),
    sa.Column("source_span", sa.JSON, nullable=True),
    sa.Column("evidence_map", sa.JSON, nullable=True),
    sa.Column("trust_source", sa.String, nullable=False),
    sa.Column("confidence", sa.Float, nullable=True),
    sa.Column("valid_from", sa.DateTime(timezone=True), nullable=True),
    sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
    sa.Column("observed_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("asserted_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("source_event_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column(
        "system_valid_from",
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
    ),
    sa.Column("system_valid_to", sa.DateTime(timezone=True), nullable=True),
    sa.Column("supersedes_version_of", sa.String, nullable=True),
    sa.Column("effective_state", sa.String, nullable=False, server_default="extracted"),
    # ``none_as_null`` so a cleared vector renders as SQL NULL (not the JSON
    # literal 'null'); the CHECK "embedding IS NULL OR space IS NOT NULL" relies
    # on that, and erasure sets embedding=None to remove the vector.
    sa.Column("embedding", sa.JSON(none_as_null=True), nullable=True),
    sa.Column("embedding_space_id", sa.String, nullable=True, index=True),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.Column(
        "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.UniqueConstraint("assertion_id", "tenant_id", name="uq_claim_assertion_id_tenant"),
    sa.ForeignKeyConstraint(
        ["job_id", "tenant_id"],
        ["memory_claim_extraction_jobs.job_id", "memory_claim_extraction_jobs.tenant_id"],
        name="fk_claim_assertion_job_scope",
        ondelete="RESTRICT",
    ),
    sa.ForeignKeyConstraint(
        ["semantic_fact_id", "tenant_id"],
        ["memory_semantic_facts.fact_id", "memory_semantic_facts.tenant_id"],
        name="fk_claim_assertion_fact_scope",
        ondelete="RESTRICT",
    ),
    _enum_check("object_type", _OBJECT_TYPE, "ck_claim_assertion_object_type"),
    _enum_check("polarity", _POLARITY, "ck_claim_assertion_polarity"),
    _enum_check("trust_source", _TRUST_SOURCE, "ck_claim_assertion_trust_source"),
    _enum_check("effective_state", _ASSERTION_STATE, "ck_claim_assertion_state"),
    sa.CheckConstraint(
        "embedding IS NULL OR embedding_space_id IS NOT NULL",
        name="ck_claim_assertion_vector_has_space",
    ),
    # Lookup index for the write-path dedup query. The "one current version per
    # (source generation, fingerprint) per scope" uniqueness is a PARTIAL unique
    # index created as raw SQL in ``upgrade()`` (kept out of ORM metadata to avoid
    # partial-index autogenerate drift / SQLite over-constraint).
    sa.Index(
        "ix_claim_assertion_fingerprint",
        "tenant_id",
        "source_memory_id",
        "source_generation",
        "fingerprint",
    ),
    sa.Index("ix_claim_assertion_recall", "tenant_id", "memory_domain", "effective_state"),
    sa.Index("ix_claim_assertion_fact", "tenant_id", "semantic_fact_id"),
)

_memory_claim_authority_decisions = sa.Table(
    "memory_claim_authority_decisions",
    _metadata,
    sa.Column("decision_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True),
    sa.Column("workspace_id", sa.String, nullable=True),
    sa.Column("agent_id", sa.String, nullable=True),
    sa.Column("memory_domain", sa.String, nullable=False),
    sa.Column("assertion_id", sa.String, nullable=False, index=True),
    sa.Column("decision", sa.String, nullable=False),
    sa.Column("basis", sa.JSON, nullable=True),
    sa.Column("trust_evaluation", sa.JSON, nullable=True),
    sa.Column("policy_epoch", sa.String, nullable=False),
    sa.Column("decided_by", sa.String, nullable=False, server_default="simorgh"),
    sa.Column(
        "decided_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.UniqueConstraint("decision_id", "tenant_id", name="uq_claim_decision_id_tenant"),
    sa.ForeignKeyConstraint(
        ["assertion_id", "tenant_id"],
        ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
        name="fk_claim_decision_assertion_scope",
        ondelete="RESTRICT",
    ),
    _enum_check("decision", _AUTHORITY_DECISION, "ck_claim_decision_verb"),
    sa.Index("ix_claim_decision_assertion", "tenant_id", "assertion_id"),
)

_memory_claim_supersession_events = sa.Table(
    "memory_claim_supersession_events",
    _metadata,
    sa.Column("event_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True),
    sa.Column("workspace_id", sa.String, nullable=True),
    sa.Column("agent_id", sa.String, nullable=True),
    sa.Column("memory_domain", sa.String, nullable=False),
    sa.Column("event_type", sa.String, nullable=False),
    sa.Column("superseded_assertion_id", sa.String, nullable=False, index=True),
    sa.Column("superseding_assertion_id", sa.String, nullable=True, index=True),
    sa.Column("reverses_event_id", sa.String, nullable=True),
    sa.Column("authority_decision_id", sa.String, nullable=False),
    sa.Column("valid_time_basis", sa.JSON, nullable=True),
    sa.Column("trust_basis", sa.JSON, nullable=True),
    sa.Column("evidence_strength", sa.JSON, nullable=True),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.UniqueConstraint("event_id", "tenant_id", name="uq_claim_event_id_tenant"),
    sa.ForeignKeyConstraint(
        ["superseded_assertion_id", "tenant_id"],
        ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
        name="fk_claim_event_superseded_scope",
        ondelete="RESTRICT",
    ),
    sa.ForeignKeyConstraint(
        ["superseding_assertion_id", "tenant_id"],
        ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
        name="fk_claim_event_superseding_scope",
        ondelete="RESTRICT",
    ),
    sa.ForeignKeyConstraint(
        ["authority_decision_id", "tenant_id"],
        [
            "memory_claim_authority_decisions.decision_id",
            "memory_claim_authority_decisions.tenant_id",
        ],
        name="fk_claim_event_authority_scope",
        ondelete="RESTRICT",
    ),
    sa.ForeignKeyConstraint(
        ["reverses_event_id", "tenant_id"],
        [
            "memory_claim_supersession_events.event_id",
            "memory_claim_supersession_events.tenant_id",
        ],
        name="fk_claim_event_reverses_scope",
        ondelete="RESTRICT",
    ),
    _enum_check("event_type", _SUPERSESSION_EVENT_TYPE, "ck_claim_event_type"),
    sa.CheckConstraint(
        "(event_type = 'retracts' AND superseding_assertion_id IS NULL) "
        "OR (event_type = 'supersedes' AND superseding_assertion_id IS NOT NULL) "
        "OR (event_type = 'reverses' AND reverses_event_id IS NOT NULL)",
        name="ck_claim_event_shape",
    ),
    sa.Index("ix_claim_event_superseded", "tenant_id", "superseded_assertion_id"),
)

_memory_claim_lifecycle_events = sa.Table(
    "memory_claim_lifecycle_events",
    _metadata,
    sa.Column("event_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True),
    sa.Column("workspace_id", sa.String, nullable=True),
    sa.Column("agent_id", sa.String, nullable=True),
    sa.Column("memory_domain", sa.String, nullable=False),
    sa.Column("assertion_id", sa.String, nullable=False, index=True),
    sa.Column("from_state", sa.String, nullable=True),
    sa.Column("to_state", sa.String, nullable=False),
    sa.Column("reason", sa.String, nullable=True),
    sa.Column("authority_decision_id", sa.String, nullable=True),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.UniqueConstraint("event_id", "tenant_id", name="uq_claim_lifecycle_id_tenant"),
    sa.ForeignKeyConstraint(
        ["assertion_id", "tenant_id"],
        ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
        name="fk_claim_lifecycle_assertion_scope",
        ondelete="RESTRICT",
    ),
    _enum_check("to_state", _ASSERTION_STATE, "ck_claim_lifecycle_to_state"),
    sa.Index("ix_claim_lifecycle_assertion", "tenant_id", "assertion_id"),
)

_memory_claim_derivations = sa.Table(
    "memory_claim_derivations",
    _metadata,
    sa.Column("derivation_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True),
    sa.Column("workspace_id", sa.String, nullable=True),
    sa.Column("agent_id", sa.String, nullable=True),
    sa.Column("memory_domain", sa.String, nullable=False),
    sa.Column("assertion_id", sa.String, nullable=False, index=True),
    sa.Column("job_id", sa.String, nullable=False, index=True),
    sa.Column("source_span", sa.JSON, nullable=True),
    sa.Column("extractor_impl_version", sa.String, nullable=False),
    sa.Column("extraction_schema_version", sa.Integer, nullable=False),
    sa.Column("policy_epoch", sa.String, nullable=False),
    sa.Column("provider_id", sa.String, nullable=True),
    sa.Column("model_id", sa.String, nullable=True),
    sa.Column("model_digest", sa.String, nullable=True),
    sa.Column("router_decision", sa.JSON, nullable=True),
    sa.Column("validation_evidence", sa.JSON, nullable=True),
    sa.Column("correlation_group", sa.String, nullable=True, index=True),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.UniqueConstraint("derivation_id", "tenant_id", name="uq_claim_derivation_id_tenant"),
    sa.ForeignKeyConstraint(
        ["assertion_id", "tenant_id"],
        ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
        name="fk_claim_derivation_assertion_scope",
        ondelete="RESTRICT",
    ),
    sa.ForeignKeyConstraint(
        ["job_id", "tenant_id"],
        ["memory_claim_extraction_jobs.job_id", "memory_claim_extraction_jobs.tenant_id"],
        name="fk_claim_derivation_job_scope",
        ondelete="RESTRICT",
    ),
    sa.Index("ix_claim_derivation_assertion", "tenant_id", "assertion_id"),
)

_memory_claim_projection_outbox = sa.Table(
    "memory_claim_projection_outbox",
    _metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True),
    sa.Column("workspace_id", sa.String, nullable=True),
    sa.Column("agent_id", sa.String, nullable=True),
    sa.Column("memory_domain", sa.String, nullable=False),
    sa.Column("assertion_id", sa.String, nullable=False, index=True),
    sa.Column("target", sa.String, nullable=False),
    sa.Column("operation", sa.String, nullable=False),
    sa.Column("point_identity", sa.String, nullable=False),
    sa.Column("embedding_space_id", sa.String, nullable=True),
    sa.Column("generation", sa.Integer, nullable=False, server_default=sa.text("1")),
    sa.Column("payload", sa.JSON, nullable=True),
    sa.Column("state", sa.String, nullable=False, server_default="pending"),
    sa.Column("attempts", sa.Integer, nullable=False, server_default=sa.text("0")),
    sa.Column("lease_owner", sa.String, nullable=True),
    sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("last_error", sa.Text, nullable=True),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
    sa.ForeignKeyConstraint(
        ["assertion_id", "tenant_id"],
        ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
        name="fk_claim_projection_assertion_scope",
        ondelete="RESTRICT",
    ),
    _enum_check("target", _PROJECTION_TARGET, "ck_claim_projection_target"),
    _enum_check("operation", _PROJECTION_OP, "ck_claim_projection_op"),
    _enum_check("state", _OUTBOX_STATE, "ck_claim_projection_state"),
    sa.Index("ix_claim_projection_claimable", "state", "next_retry_at"),
)

_memory_claim_embedding_jobs = sa.Table(
    "memory_claim_embedding_jobs",
    _metadata,
    sa.Column("embed_job_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True),
    sa.Column("workspace_id", sa.String, nullable=True),
    sa.Column("agent_id", sa.String, nullable=True),
    sa.Column("memory_domain", sa.String, nullable=False),
    sa.Column("assertion_id", sa.String, nullable=False, index=True),
    sa.Column("source_content_hash", sa.String(64), nullable=False),
    sa.Column("source_generation", sa.Integer, nullable=False, server_default=sa.text("1")),
    sa.Column("embedding_space_id", sa.String, nullable=True),
    sa.Column("state", sa.String, nullable=False, server_default="queued"),
    sa.Column("attempts", sa.Integer, nullable=False, server_default=sa.text("0")),
    sa.Column("max_attempts", sa.Integer, nullable=False, server_default=sa.text("5")),
    sa.Column("lease_owner", sa.String, nullable=True),
    sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("error_class", sa.String, nullable=False, server_default="none"),
    sa.Column("last_error", sa.Text, nullable=True),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.Column(
        "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.ForeignKeyConstraint(
        ["assertion_id", "tenant_id"],
        ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
        name="fk_claim_embed_assertion_scope",
        ondelete="RESTRICT",
    ),
    _enum_check("state", _JOB_STATE, "ck_claim_embed_state"),
    _enum_check("error_class", _ERROR_CLASS, "ck_claim_embed_error_class"),
    sa.Index("ix_claim_embed_claimable", "state", "next_retry_at"),
)

_memory_claim_erasure_events = sa.Table(
    "memory_claim_erasure_events",
    _metadata,
    sa.Column("erasure_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True),
    sa.Column("workspace_id", sa.String, nullable=True),
    sa.Column("agent_id", sa.String, nullable=True),
    sa.Column("memory_domain", sa.String, nullable=False),
    sa.Column("source_memory_id", sa.String, nullable=False, index=True),
    sa.Column("reason", sa.Text, nullable=True),
    sa.Column("state", sa.String, nullable=False, server_default="pending"),
    sa.Column("attempts", sa.Integer, nullable=False, server_default=sa.text("0")),
    sa.Column("lease_owner", sa.String, nullable=True),
    sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("last_error", sa.Text, nullable=True),
    sa.Column("report", sa.JSON, nullable=True),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    sa.Column("propagated_at", sa.DateTime(timezone=True), nullable=True),
    # One erasure request per source per scope; re-requesting is idempotent.
    sa.UniqueConstraint("tenant_id", "source_memory_id", name="uq_claim_erasure_source"),
    _enum_check("state", _OUTBOX_STATE, "ck_claim_erasure_state"),
    sa.Index("ix_claim_erasure_claimable", "state", "next_retry_at"),
)

_memory_claim_projection_state = sa.Table(
    "memory_claim_projection_state",
    _metadata,
    sa.Column("point_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False, index=True),
    sa.Column("user_id", sa.String, nullable=True),
    sa.Column("workspace_id", sa.String, nullable=True),
    sa.Column("last_applied_seq", sa.Integer, nullable=False, server_default=sa.text("0")),
    sa.Column("last_op", sa.String, nullable=False),
    sa.Column(
        "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    ),
    _enum_check("last_op", _PROJECTION_OP, "ck_claim_projection_state_op"),
)

#: Foreign-key dependency order; ``upgrade()`` creates these in this order and
#: drops them in reverse. Parents precede children. Frozen copy of
#: ``app.memory_claims.models.CLAIM_TABLES``.
_CLAIM_TABLES = (
    _memory_claim_extraction_jobs,
    _memory_semantic_facts,
    _memory_claim_assertions,
    _memory_claim_authority_decisions,
    _memory_claim_supersession_events,
    _memory_claim_lifecycle_events,
    _memory_claim_derivations,
    _memory_claim_projection_outbox,
    _memory_claim_embedding_jobs,
    _memory_claim_erasure_events,
    # No FK dependents, so it is created last and dropped first.
    _memory_claim_projection_state,
)

#: All memory_claim_* table names, in FK-dependency order.
_CLAIM_TABLE_NAMES = tuple(table.name for table in _CLAIM_TABLES)


def _principal_predicate(table: str) -> str:
    """Tenant + user + workspace scoping read from the transaction-local GUCs.

    A tenant-shared row (NULL user/workspace) is visible to the tenant; a
    user/workspace-scoped row only to that principal. An unset GUC resolves to
    NULL, so the equality is false and the row is invisible — fail closed.
    """

    return (
        f"{table}.tenant_id = NULLIF(current_setting('youtab.tenant_id', true), '') "
        f"AND ({table}.user_id IS NULL OR {table}.user_id = "
        f"NULLIF(current_setting('youtab.user_id', true), '')) "
        f"AND ({table}.workspace_id IS NULL OR {table}.workspace_id = "
        f"NULLIF(current_setting('youtab.workspace_id', true), ''))"
    )


def upgrade() -> None:
    bind = op.get_bind()

    # Create the tables from the frozen metadata, in FK-dependency order.
    for table in _CLAIM_TABLES:
        table.create(bind, checkfirst=False)

    if bind.dialect.name != "postgresql":
        # SQLite/dev bootstrap: tables only. RLS and the partial unique index are
        # PostgreSQL-enforced (proven by the real-PG migration test).
        return

    # Refuse to enable FORCE RLS unless the worker role is correctly constrained,
    # so the isolation guarantee can never be established on a bypass-capable role.
    role = bind.execute(
        sa.text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = :name"),
        {"name": _MAINTENANCE_ROLE},
    ).one_or_none()
    if role is None or role.rolsuper or role.rolbypassrls:
        raise RuntimeError(
            "0117 refused: provision "
            f"{_MAINTENANCE_ROLE} as NOSUPERUSER NOBYPASSRLS before enabling FORCE RLS"
        )

    # Partial unique index: at most one current version per content identity per
    # scope. Superseded versions carry system_valid_to, so they leave the index.
    op.execute(
        "CREATE UNIQUE INDEX uq_claim_assertion_current "
        "ON memory_claim_assertions "
        "(tenant_id, source_memory_id, source_generation, fingerprint) "
        "WHERE system_valid_to IS NULL"
    )

    for table in _CLAIM_TABLE_NAMES:
        predicate = _principal_predicate(table)
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY {table}_principal_select ON {table} " f"FOR SELECT USING ({predicate})"
        )
        op.execute(
            f"CREATE POLICY {table}_principal_insert ON {table} "
            f"FOR INSERT WITH CHECK ({predicate})"
        )
        op.execute(
            f"CREATE POLICY {table}_principal_update ON {table} "
            f"FOR UPDATE USING ({predicate}) WITH CHECK ({predicate})"
        )
        op.execute(
            f"CREATE POLICY {table}_principal_delete ON {table} " f"FOR DELETE USING ({predicate})"
        )
        # The claim workers connect as the exact maintenance role; neither the
        # table owner nor a role member is admitted by these policies. The worker
        # re-checks scope in application code and binds the job's principal before
        # writing child rows (defense in depth).
        for command in ("SELECT", "INSERT", "UPDATE", "DELETE"):
            suffix = command.lower()
            if command == "INSERT":
                clause = f"WITH CHECK (current_user = '{_MAINTENANCE_ROLE}')"
            elif command == "UPDATE":
                clause = (
                    f"USING (current_user = '{_MAINTENANCE_ROLE}') "
                    f"WITH CHECK (current_user = '{_MAINTENANCE_ROLE}')"
                )
            else:
                clause = f"USING (current_user = '{_MAINTENANCE_ROLE}')"
            op.execute(
                f"CREATE POLICY {table}_maintenance_{suffix} ON {table} "
                f"FOR {command} TO {_MAINTENANCE_ROLE} {clause}"
            )


def downgrade() -> None:
    bind = op.get_bind()

    if bind.dialect.name != "postgresql":
        for table in reversed(_CLAIM_TABLES):
            table.drop(bind, checkfirst=False)
        return

    # Fail-closed preservation: relax FORCE only inside this transactional
    # downgrade so the migrator can observe row existence, then refuse to drop a
    # populated claim table. A refusal rolls the whole transaction back, leaving
    # enforcement intact. Canonical claims, immutable history and audit are never
    # discarded by a schema rollback.
    populated: list[str] = []
    for table in _CLAIM_TABLE_NAMES:
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        if bind.scalar(sa.text(f"SELECT EXISTS (SELECT 1 FROM {table})")):  # noqa: S608
            populated.append(table)
    if populated:
        raise RuntimeError(
            "0117 downgrade refused: structured claim evidence exists in "
            + ", ".join(populated)
            + ". Disable the ADR-0068 feature flags and preserve the data instead "
            "of dropping it."
        )

    for table in _CLAIM_TABLE_NAMES:
        for family in ("maintenance", "principal"):
            for command in ("select", "insert", "update", "delete"):
                op.execute(f"DROP POLICY IF EXISTS {table}_{family}_{command} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.execute("DROP INDEX IF EXISTS uq_claim_assertion_current")

    for table in reversed(_CLAIM_TABLES):
        table.drop(bind, checkfirst=False)
