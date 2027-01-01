"""Durable Learning continuation on the canonical Agent queue.

Revision ID: 0113_learning_continuation
Revises: 0112_agent_definition_retirement

The Agent runtime remains the one lease/outbox/checkpoint authority.  These two
Learning-owned append-only tables retain the complete source horizon and the
idempotent result of every bounded iteration so a replacement Agent worker can
reconcile a committed stage after process death without dropping or repeating
it.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0113_learning_continuation"
down_revision = "0112_agent_definition_retirement"
branch_labels = None
depends_on = None

_TABLES = ("learning_continuation_jobs", "learning_continuation_steps")


def upgrade() -> None:
    op.create_table(
        "learning_continuation_jobs",
        sa.Column("continuation_id", sa.String(96), nullable=False),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("authority_epoch", sa.BigInteger(), nullable=False),
        sa.Column("idempotency_key", sa.String(128), nullable=False),
        sa.Column("processor_kind", sa.String(48), nullable=False),
        sa.Column("source_refs", sa.JSON(), nullable=False),
        sa.Column("source_count", sa.BigInteger(), nullable=False),
        sa.Column("sources_per_iteration", sa.BigInteger(), nullable=False),
        sa.Column("source_refs_digest", sa.String(64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.PrimaryKeyConstraint(
            "tenant_id",
            "user_id",
            "continuation_id",
            name="pk_learning_continuation_job",
        ),
        sa.UniqueConstraint(
            "run_id", "tenant_id", "user_id", name="uq_learning_continuation_run_identity"
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "user_id",
            "idempotency_key",
            name="uq_learning_continuation_principal_idempotency",
        ),
        sa.UniqueConstraint(
            "continuation_id",
            "run_id",
            "tenant_id",
            "user_id",
            name="uq_learning_continuation_identity",
        ),
        sa.ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_learning_continuation_goal_run",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "authority_epoch >= 1 AND source_count >= 1 AND sources_per_iteration >= 1",
            name="ck_learning_continuation_bounds",
        ),
        sa.CheckConstraint(
            "processor_kind = 'governed-source-reachability-v1'",
            name="ck_learning_continuation_processor",
        ),
        sa.CheckConstraint(
            "source_refs_digest ~ '^[0-9a-f]{64}$'",
            name="ck_learning_continuation_source_digest",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(source_refs::jsonb) = 'array' AND "
            "jsonb_array_length(source_refs::jsonb) = source_count",
            name="ck_learning_continuation_source_shape",
        ),
    )
    op.create_index(
        "ix_learning_continuation_principal",
        "learning_continuation_jobs",
        ["tenant_id", "user_id", "continuation_id"],
    )

    op.create_table(
        "learning_continuation_steps",
        sa.Column("step_id", sa.String(96), nullable=False),
        sa.Column("continuation_id", sa.String(96), nullable=False),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("iteration_number", sa.BigInteger(), nullable=False),
        sa.Column("start_offset", sa.BigInteger(), nullable=False),
        sa.Column("end_offset", sa.BigInteger(), nullable=False),
        sa.Column("processed_source_refs", sa.JSON(), nullable=False),
        sa.Column("evidence_refs", sa.JSON(), nullable=False),
        sa.Column("step_digest", sa.String(64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.PrimaryKeyConstraint(
            "tenant_id",
            "user_id",
            "step_id",
            name="pk_learning_continuation_step",
        ),
        sa.ForeignKeyConstraint(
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
        sa.UniqueConstraint(
            "tenant_id",
            "user_id",
            "continuation_id",
            "iteration_number",
            name="uq_learning_continuation_step_iteration",
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "user_id",
            "continuation_id",
            "start_offset",
            name="uq_learning_continuation_step_offset",
        ),
        sa.CheckConstraint(
            "iteration_number >= 1 AND start_offset >= 0 AND end_offset > start_offset",
            name="ck_learning_continuation_step_bounds",
        ),
        sa.CheckConstraint(
            "step_digest ~ '^[0-9a-f]{64}$'",
            name="ck_learning_continuation_step_digest",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(processed_source_refs::jsonb) = 'array' AND "
            "jsonb_typeof(evidence_refs::jsonb) = 'array' AND "
            "jsonb_array_length(processed_source_refs::jsonb) = end_offset - start_offset AND "
            "jsonb_array_length(evidence_refs::jsonb) = end_offset - start_offset",
            name="ck_learning_continuation_step_shape",
        ),
    )
    op.create_index(
        "ix_learning_continuation_step_progress",
        "learning_continuation_steps",
        ["tenant_id", "user_id", "continuation_id", "iteration_number"],
    )

    op.execute(
        """
        CREATE FUNCTION youtab_learning_refuse_continuation_mutation()
        RETURNS trigger AS $$
        BEGIN
          RAISE EXCEPTION 'learning continuation history is append-only'
            USING ERRCODE = '0A000';
        END;
        $$ LANGUAGE plpgsql;
        CREATE TRIGGER learning_continuation_jobs_append_only
          BEFORE UPDATE OR DELETE ON learning_continuation_jobs
          FOR EACH ROW EXECUTE FUNCTION youtab_learning_refuse_continuation_mutation();
        CREATE TRIGGER learning_continuation_steps_append_only
          BEFORE UPDATE OR DELETE ON learning_continuation_steps
          FOR EACH ROW EXECUTE FUNCTION youtab_learning_refuse_continuation_mutation();
        """
    )

    tenant = "NULLIF(current_setting('youtab.tenant_id', true), '')"
    user = "NULLIF(current_setting('youtab.user_id', true), '')"
    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    principal = f"tenant_id={tenant} AND user_id={user}"
    op.execute(
        "CREATE POLICY learning_continuation_job_principal "
        "ON learning_continuation_jobs FOR ALL "
        f"USING ({principal}) WITH CHECK ({principal})"
    )
    linked = (
        "tenant_id="  # noqa: S608 -- assembled only from closed SQL constants above
        + tenant
        + " AND user_id="
        + user
        + " AND EXISTS (SELECT 1 FROM learning_continuation_jobs j "
        "WHERE j.continuation_id=learning_continuation_steps.continuation_id "
        "AND j.run_id=learning_continuation_steps.run_id "
        "AND j.tenant_id=learning_continuation_steps.tenant_id "
        "AND j.user_id=learning_continuation_steps.user_id)"
    )
    op.execute(
        "CREATE POLICY learning_continuation_step_principal "
        "ON learning_continuation_steps FOR ALL "
        f"USING ({linked}) WITH CHECK ({linked})"
    )


def downgrade() -> None:
    bind = op.get_bind()
    # The table-owning migration role is deliberately NOBYPASSRLS. Temporarily
    # remove FORCE inside this migration transaction so the owner can inspect
    # every row without a request principal. If history exists, the exception
    # rolls this change back together with the refused downgrade.
    for table in _TABLES:
        if sa.inspect(bind).has_table(table):
            bind.execute(sa.text(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY"))
    retained = [
        table
        for table in _TABLES
        if sa.inspect(bind).has_table(table)
        and bind.scalar(sa.text(f"SELECT count(*) FROM {table}"))  # noqa: S608
    ]
    if retained:
        raise RuntimeError(
            "0113 downgrade refused: retained Learning continuation history exists in "
            + ", ".join(retained)
        )
    op.execute(
        "DROP TRIGGER IF EXISTS learning_continuation_steps_append_only "
        "ON learning_continuation_steps"
    )
    op.execute(
        "DROP TRIGGER IF EXISTS learning_continuation_jobs_append_only "
        "ON learning_continuation_jobs"
    )
    op.drop_index(
        "ix_learning_continuation_step_progress", table_name="learning_continuation_steps"
    )
    op.drop_table("learning_continuation_steps")
    op.drop_index("ix_learning_continuation_principal", table_name="learning_continuation_jobs")
    op.drop_table("learning_continuation_jobs")
    op.execute("DROP FUNCTION IF EXISTS youtab_learning_refuse_continuation_mutation()")
