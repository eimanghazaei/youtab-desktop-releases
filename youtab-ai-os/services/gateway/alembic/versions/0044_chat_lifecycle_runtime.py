"""Add the runtime conversation lifecycle, shared stream, and erasure substrate.

Revision 0044 corrects WP-A-04's earlier contract-only delivery.  It evolves the
existing Layer-1 tables in place: no replacement Chat backend and no destructive
rewrite.  Existing message positions are backfilled into the shared stream before
new lifecycle events can be admitted.

Revision ID: 0044_chat_lifecycle_runtime
Revises: 0043_oauth_flow_state
Create Date: 2026-07-19
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0044_chat_lifecycle_runtime"
down_revision = "0043_oauth_flow_state"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Expand, backfill, and admit lifecycle persistence without data loss."""

    op.add_column(
        "youtab_chat_thread",
        sa.Column("owner_user_id", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "youtab_chat_thread",
        sa.Column("lifecycle_state", sa.String(length=16), nullable=True),
    )
    op.add_column(
        "youtab_chat_thread",
        sa.Column("last_sequence", sa.Integer(), nullable=True),
    )
    op.add_column(
        "youtab_chat_thread",
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "youtab_chat_thread",
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "youtab_chat_thread",
        sa.Column("tombstone_id", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "youtab_chat_thread",
        sa.Column("content_erased_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "youtab_chat_message",
        sa.Column("content_erased_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "youtab_chat_stream_event",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("thread_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("event_kind", sa.String(length=32), nullable=False),
        sa.Column("event_ref", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "schema_version", sa.Integer(), nullable=False, server_default=sa.text("2")
        ),
        sa.ForeignKeyConstraint(
            ["thread_id", "tenant_id"],
            ["youtab_chat_thread.id", "youtab_chat_thread.tenant_id"],
            name="fk_youtab_chat_stream_event_thread_tenant",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "thread_id",
            "sequence",
            name="uq_youtab_chat_stream_event_thread_sequence",
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "event_kind",
            "event_ref",
            name="uq_youtab_chat_stream_event_ref",
        ),
        sa.CheckConstraint(
            "event_kind IN ('chat.message', 'chat.lifecycle')",
            name="ck_youtab_chat_stream_event_kind",
        ),
    )
    op.create_index(
        "ix_youtab_chat_stream_event_tenant_thread_sequence",
        "youtab_chat_stream_event",
        ["tenant_id", "thread_id", "sequence"],
    )

    op.create_table(
        "youtab_chat_lifecycle_event",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("thread_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("action", sa.String(length=16), nullable=False),
        sa.Column("from_state", sa.String(length=16), nullable=False),
        sa.Column("to_state", sa.String(length=16), nullable=False),
        sa.Column("reason", sa.String(length=32), nullable=True),
        sa.Column("authorization_ref", sa.String(length=256), nullable=True),
        sa.Column("actor_user_id", sa.String(length=64), nullable=False),
        sa.Column("tombstone_id", sa.String(length=64), nullable=True),
        sa.Column(
            "content_erased", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "schema_version", sa.Integer(), nullable=False, server_default=sa.text("2")
        ),
        sa.ForeignKeyConstraint(
            ["thread_id", "tenant_id"],
            ["youtab_chat_thread.id", "youtab_chat_thread.tenant_id"],
            name="fk_youtab_chat_lifecycle_event_thread_tenant",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "thread_id",
            "sequence",
            name="uq_youtab_chat_lifecycle_event_thread_sequence",
        ),
        sa.CheckConstraint(
            "action IN ('archive', 'unarchive', 'delete')",
            name="ck_youtab_chat_lifecycle_event_action",
        ),
        sa.CheckConstraint(
            "from_state IN ('active', 'archived') AND "
            "to_state IN ('active', 'archived', 'deleted')",
            name="ck_youtab_chat_lifecycle_event_states",
        ),
        sa.CheckConstraint(
            "(action = 'delete' AND to_state = 'deleted' AND tombstone_id IS NOT NULL "
            "AND authorization_ref IS NOT NULL AND content_erased = 1) OR "
            "(action != 'delete' AND tombstone_id IS NULL AND content_erased = 0)",
            name="ck_youtab_chat_lifecycle_event_erasure_shape",
        ),
    )
    op.create_index(
        "ix_youtab_chat_lifecycle_event_tenant_thread_sequence",
        "youtab_chat_lifecycle_event",
        ["tenant_id", "thread_id", "sequence"],
    )

    # MIGRATE: preserve every existing message sequence before runtime writers
    # start allocating lifecycle positions from the same parent-thread counter.
    op.execute(
        sa.text(
            "INSERT INTO youtab_chat_stream_event "
            "(id, thread_id, tenant_id, sequence, event_kind, event_ref, created_at, schema_version) "
            "SELECT md5(tenant_id || '-' || id || '-message'), "
            "thread_id, tenant_id, sequence, 'chat.message', id, "
            "created_at, 2 FROM youtab_chat_message"
        )
    )
    op.execute(
        sa.text(
            "UPDATE youtab_chat_thread SET last_sequence = COALESCE(("
            "SELECT MAX(m.sequence) FROM youtab_chat_message m "
            "WHERE m.thread_id = youtab_chat_thread.id AND "
            "m.tenant_id = youtab_chat_thread.tenant_id), -1), "
            "lifecycle_state = 'active', schema_version = 2"
        )
    )

    # CONTRACT: only after every legacy row has a state and cursor do writers
    # see the non-null/default/check boundary used by the runtime ORM.
    op.alter_column(
        "youtab_chat_thread",
        "lifecycle_state",
        existing_type=sa.String(length=16),
        nullable=False,
        server_default=sa.text("'active'"),
    )
    op.alter_column(
        "youtab_chat_thread",
        "last_sequence",
        existing_type=sa.Integer(),
        nullable=False,
        server_default=sa.text("-1"),
    )
    op.create_check_constraint(
        "ck_youtab_chat_thread_lifecycle_state",
        "youtab_chat_thread",
        "lifecycle_state IN ('active', 'archived', 'deleted')",
    )
    op.create_check_constraint(
        "ck_youtab_chat_thread_last_sequence",
        "youtab_chat_thread",
        "last_sequence >= -1",
    )
    op.create_check_constraint(
        "ck_youtab_chat_thread_tombstone_shape",
        "youtab_chat_thread",
        "(lifecycle_state = 'deleted' AND deleted_at IS NOT NULL "
        "AND tombstone_id IS NOT NULL AND content_erased_at IS NOT NULL) "
        "OR (lifecycle_state != 'deleted' AND deleted_at IS NULL "
        "AND tombstone_id IS NULL AND content_erased_at IS NULL)",
    )
    op.create_index(
        "ix_youtab_chat_thread_owner_state",
        "youtab_chat_thread",
        ["tenant_id", "owner_user_id", "lifecycle_state"],
    )


def downgrade() -> None:
    """Remove the additive runtime schema while preserving legacy rows."""

    op.drop_index(
        "ix_youtab_chat_lifecycle_event_tenant_thread_sequence",
        table_name="youtab_chat_lifecycle_event",
    )
    op.drop_table("youtab_chat_lifecycle_event")
    op.drop_index(
        "ix_youtab_chat_stream_event_tenant_thread_sequence",
        table_name="youtab_chat_stream_event",
    )
    op.drop_table("youtab_chat_stream_event")

    op.drop_column("youtab_chat_message", "content_erased_at")
    op.drop_index("ix_youtab_chat_thread_owner_state", table_name="youtab_chat_thread")
    op.drop_constraint(
        "ck_youtab_chat_thread_tombstone_shape",
        "youtab_chat_thread",
        type_="check",
    )
    op.drop_constraint(
        "ck_youtab_chat_thread_last_sequence",
        "youtab_chat_thread",
        type_="check",
    )
    op.drop_constraint(
        "ck_youtab_chat_thread_lifecycle_state",
        "youtab_chat_thread",
        type_="check",
    )
    for column in (
        "content_erased_at",
        "tombstone_id",
        "deleted_at",
        "archived_at",
        "last_sequence",
        "lifecycle_state",
        "owner_user_id",
    ):
        op.drop_column("youtab_chat_thread", column)
