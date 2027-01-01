"""agents: DB-backed registry + run journal + replay log (Phase 2.1)

Adds three additive tables for the hardened agent runtime:

- ``agent_definitions``  — versioned agent specs.
- ``agent_runs``         — per-invocation status + budget snapshot/consumption.
- ``agent_replay_log``   — append-only step-level log for deterministic replay.

The legacy static ``AGENTS`` dict lives on as a seed set; the registry's
``ensure_seeded_for_tenant`` populates ``agent_definitions`` on first call
for the default tenant. No data is dropped or moved.

Revision ID: 0003_agent_runtime
Revises: 0002_memory_first_class
Create Date: 2026-05-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003_agent_runtime"
down_revision = "0002_memory_first_class"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_definitions",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("name", sa.String(), nullable=False, index=True),
        sa.Column("version", sa.SmallInteger(), nullable=False, server_default="1"),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("system_prompt", sa.Text(), nullable=True),
        sa.Column("capabilities", sa.JSON(), nullable=False),
        sa.Column("tool_acl", sa.JSON(), nullable=False),
        sa.Column("reasoning_strategy", sa.String(), nullable=False, server_default="echo"),
        sa.Column("model_preference", sa.String(), nullable=True),
        sa.Column("token_budget", sa.Integer(), nullable=False, server_default="8000"),
        sa.Column("cost_budget_cents", sa.Integer(), nullable=False, server_default="100"),
        sa.Column("latency_budget_ms", sa.Integer(), nullable=False, server_default="60000"),
        sa.Column("memory_recall_kinds", sa.JSON(), nullable=False),
        sa.Column("memory_recall_limit", sa.SmallInteger(), nullable=False, server_default="8"),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_agent_definitions_tenant_name_version",
        "agent_definitions",
        ["tenant_id", "name", "version"],
        unique=True,
    )

    op.create_table(
        "agent_runs",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("agent_id", sa.String(), nullable=False, index=True),
        sa.Column("agent_name", sa.String(), nullable=False, index=True),
        sa.Column("agent_version", sa.SmallInteger(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column("task", sa.Text(), nullable=False),
        sa.Column("response", sa.Text(), nullable=True),
        sa.Column("status", sa.String(), nullable=False, server_default="queued", index=True),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("strategy", sa.String(), nullable=False),
        sa.Column("tokens_used", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_cents", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("token_budget", sa.Integer(), nullable=False),
        sa.Column("cost_budget_cents", sa.Integer(), nullable=False),
        sa.Column("latency_budget_ms", sa.Integer(), nullable=False),
        sa.Column("error_kind", sa.String(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "agent_replay_log",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(), nullable=False, index=True),
        sa.Column("step_idx", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_agent_replay_run_step",
        "agent_replay_log",
        ["run_id", "step_idx"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ix_agent_replay_run_step", table_name="agent_replay_log")
    op.drop_table("agent_replay_log")
    op.drop_table("agent_runs")
    op.drop_index(
        "ix_agent_definitions_tenant_name_version", table_name="agent_definitions"
    )
    op.drop_table("agent_definitions")
