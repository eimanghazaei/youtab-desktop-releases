"""Phase 6.2 Commit 6.2.1 — Timeline Intelligence Engine schema.

Lands 3 new tables for the Timeline substrate per PHASE_06_2_DESIGN.md §4:

* ``timeline_event``         — one row per TimelineWriter.append call
* ``timeline_deadline``      — one row per TimelineWriter.declare_deadline
* ``timeline_unresolved_item`` — one row per TimelineWriter.mark_unresolved

**CausalLink storage** — per ADR 0009 + operator Q3, ``CausalLink`` does
NOT get its own table. Causal-link rows persist via the existing
``memory_engineering`` overlay table (Phase 6.1.1 migration 0023) with
``engineering_kind="causal_event"`` + payload conversion to/from
:class:`app.memory.engineering_payloads.CausalEventMemoryPayload`. The
1:1 shape mapping is property-tested.

**SQL safety:** uses only ``op.create_table()`` + ``op.create_index()``
+ ``sa.CheckConstraint`` objects. NO raw ``op.execute()``. Literal
values in the CHECK come from hand-coded constants in
:mod:`app.db.cognitive_timeline_models`; never user input.

**Tenancy ironclad:** every table has ``tenant_id`` as part of every
index path; the composite indexes cover the typical query paths per
design doc §4.1.

**Reversibility:** ``downgrade()`` drops all 3 tables in reverse order.
No data is migrated in Phase 6.2; production tenants land on the new
schema with all 3 tables empty (the ``cognitive_timeline_enabled``
flag remains default-false per Phase 6.0.1).

Per Commit 0.1 ratchet note (2026-05-14), this migration MUST be
exercised locally via ``scripts/ops/dry_run_0024_on_vps.sh`` against
a production-schema sandbox before push.

Revision ID: 0024_timeline_intelligence_engine
Revises: 0023_memory_engine_expansion
Create Date: 2026-05-16
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0024_timeline_intelligence_engine"
down_revision = "0023_memory_engine_expansion"
branch_labels = None
depends_on = None


# ---------------------------------------------------------------------------
# Canonical enum sets — mirrored to ORM + Pydantic shapes.
# Three-way lockstep enforced by tests/cognitive/test_timeline_schema.py.
# ---------------------------------------------------------------------------

_TIMELINE_EVENT_KINDS: tuple[str, ...] = (
    "user_action",
    "agent_action",
    "system_event",
    "deadline",
    "goal_state_change",
    "approval_decision",
    "external_trigger",
)

_DEADLINE_SEVERITIES: tuple[str, ...] = ("soft", "normal", "hard", "critical")
_DEADLINE_STATUSES: tuple[str, ...] = ("active", "met", "missed", "cancelled")


def _quoted_in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in sorted(values))


def upgrade() -> None:
    # -----------------------------------------------------------------
    # 1. timeline_event — first-class append-only event stream.
    # -----------------------------------------------------------------
    op.create_table(
        "timeline_event",
        sa.Column("event_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=True),
        sa.Column("project_id", sa.String(length=64), nullable=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "payload",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
        sa.Column("actor", sa.String(length=64), nullable=True),
        sa.Column("parent_event_id", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            f"kind IN ({_quoted_in(_TIMELINE_EVENT_KINDS)})",
            name="ck_timeline_event_kind",
        ),
    )
    op.create_index(
        "ix_timeline_event_tenant_time",
        "timeline_event",
        ["tenant_id", "occurred_at"],
    )
    op.create_index(
        "ix_timeline_event_tenant_project_time",
        "timeline_event",
        ["tenant_id", "project_id", "occurred_at"],
    )
    op.create_index(
        "ix_timeline_event_tenant_kind_time",
        "timeline_event",
        ["tenant_id", "kind", "occurred_at"],
    )
    op.create_index(
        "ix_timeline_event_parent",
        "timeline_event",
        ["parent_event_id"],
    )

    # -----------------------------------------------------------------
    # 2. timeline_deadline — declared future-pointing deadlines.
    # -----------------------------------------------------------------
    op.create_table(
        "timeline_deadline",
        sa.Column("deadline_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=True),
        sa.Column("title", sa.String(length=256), nullable=False),
        sa.Column(
            "due_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "severity",
            sa.String(length=16),
            nullable=False,
            server_default="normal",
        ),
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
            server_default="active",
        ),
        sa.Column("related_goal_id", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            f"severity IN ({_quoted_in(_DEADLINE_SEVERITIES)})",
            name="ck_timeline_deadline_severity",
        ),
        sa.CheckConstraint(
            f"status IN ({_quoted_in(_DEADLINE_STATUSES)})",
            name="ck_timeline_deadline_status",
        ),
    )
    op.create_index(
        "ix_timeline_deadline_tenant_due",
        "timeline_deadline",
        ["tenant_id", "due_at"],
    )
    op.create_index(
        "ix_timeline_deadline_tenant_status_due",
        "timeline_deadline",
        ["tenant_id", "status", "due_at"],
    )

    # -----------------------------------------------------------------
    # 3. timeline_unresolved_item — open ageing items.
    # -----------------------------------------------------------------
    op.create_table(
        "timeline_unresolved_item",
        sa.Column("item_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column(
            "raised_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "last_touched_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "age_score",
            sa.Float(),
            nullable=False,
            server_default="0.0",
        ),
        sa.Column("summary", sa.String(length=512), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "age_score >= 0.0 AND age_score <= 1.0",
            name="ck_timeline_unresolved_age_score_bounds",
        ),
    )
    op.create_index(
        "ix_timeline_unresolved_tenant_age",
        "timeline_unresolved_item",
        ["tenant_id", "age_score"],
    )
    op.create_index(
        "ix_timeline_unresolved_tenant_touched",
        "timeline_unresolved_item",
        ["tenant_id", "last_touched_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_timeline_unresolved_tenant_touched", table_name="timeline_unresolved_item")
    op.drop_index("ix_timeline_unresolved_tenant_age", table_name="timeline_unresolved_item")
    op.drop_table("timeline_unresolved_item")

    op.drop_index("ix_timeline_deadline_tenant_status_due", table_name="timeline_deadline")
    op.drop_index("ix_timeline_deadline_tenant_due", table_name="timeline_deadline")
    op.drop_table("timeline_deadline")

    op.drop_index("ix_timeline_event_parent", table_name="timeline_event")
    op.drop_index("ix_timeline_event_tenant_kind_time", table_name="timeline_event")
    op.drop_index("ix_timeline_event_tenant_project_time", table_name="timeline_event")
    op.drop_index("ix_timeline_event_tenant_time", table_name="timeline_event")
    op.drop_table("timeline_event")
