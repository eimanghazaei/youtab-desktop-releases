"""Phase 6.5 Commit 6.5.1 — Multi-agent roles substrate schema.

Lands 2 new tables per PHASE_06_5_DESIGN.md section 4:

* ``agent_role_definition`` — declarative role contracts (one per role per tenant)
* ``agent_tool_registry``   — canonical tool catalog

**SQL safety:** uses only ``op.create_table()`` + ``op.create_index()``
+ ``sa.CheckConstraint`` + ``sa.UniqueConstraint`` objects. NO raw
``op.execute()``. Literal values in CHECK constraints come from
hand-coded constants in this module; never user input.

**Tenancy ironclad:** every index path includes ``tenant_id``.
Unique constraints on ``(tenant_id, name)`` for roles and
``(tenant_id, tool_name)`` for tools enforce per-tenant uniqueness.

**Reversibility:** ``downgrade()`` drops both tables. No data
migration; production tenants land on the new schema with empty
tables (``cognitive_roles_enabled`` flag default-false per Phase 6.0.1).

Per Commit 0.1 ratchet note, this migration MUST be exercised
locally via ``scripts/ops/dry_run_0027_on_vps.sh`` against a
production-schema sandbox before push.

Revision ID: 0027_multi_agent_roles
Revises: 0026_human_concept_understanding
Create Date: 2026-05-17
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0027_multi_agent_roles"
down_revision = "0026_human_concept_understanding"
branch_labels = None
depends_on = None


# ---------------------------------------------------------------------------
# Canonical enum sets — mirrored to ORM + Pydantic shapes.
# Three-way lockstep enforced by tests/cognitive/test_agent_schema.py.
# ---------------------------------------------------------------------------

_AGENT_ROLE_KINDS: tuple[str, ...] = (
    "planner",
    "researcher",
    "proposer",
    "reviewer",
    "tester",
    "debugger",
    "refactorer",
    "understander",
    "curator",
    "approver",
    "safety_reviewer",
)

_TOOL_CATEGORIES: tuple[str, ...] = (
    "file_op",
    "network",
    "shell",
    "model_call",
    "db_op",
    "memory_op",
    "timeline_op",
)

_TOOL_RISK_CLASSES: tuple[str, ...] = ("low", "medium", "high")


def _quoted_in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in sorted(values))


def upgrade() -> None:
    # -----------------------------------------------------------------
    # 1. agent_role_definition.
    # -----------------------------------------------------------------
    op.create_table(
        "agent_role_definition",
        sa.Column("role_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("description", sa.String(length=2048), nullable=False),
        sa.Column(
            "policy_payload",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
        sa.Column(
            "metadata",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "last_updated_at", sa.DateTime(timezone=True), nullable=False
        ),
        sa.CheckConstraint(
            f"kind IN ({_quoted_in(_AGENT_ROLE_KINDS)})",
            name="ck_agent_role_definition_kind",
        ),
    )
    op.create_index(
        "ix_agent_role_definition_tenant_kind",
        "agent_role_definition",
        ["tenant_id", "kind"],
    )
    op.create_index(
        "ux_agent_role_definition_tenant_name",
        "agent_role_definition",
        ["tenant_id", "name"],
        unique=True,
    )

    # -----------------------------------------------------------------
    # 2. agent_tool_registry.
    # -----------------------------------------------------------------
    op.create_table(
        "agent_tool_registry",
        sa.Column("tool_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("tool_name", sa.String(length=64), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column(
            "sandbox_default",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("TRUE"),
        ),
        sa.Column(
            "risk_class",
            sa.String(length=16),
            nullable=False,
            server_default="medium",
        ),
        sa.Column("description", sa.String(length=2048), nullable=False),
        sa.Column(
            "metadata",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            f"category IN ({_quoted_in(_TOOL_CATEGORIES)})",
            name="ck_agent_tool_registry_category",
        ),
        sa.CheckConstraint(
            f"risk_class IN ({_quoted_in(_TOOL_RISK_CLASSES)})",
            name="ck_agent_tool_registry_risk_class",
        ),
    )
    op.create_index(
        "ix_agent_tool_registry_tenant_category_risk",
        "agent_tool_registry",
        ["tenant_id", "category", "risk_class"],
    )
    op.create_index(
        "ux_agent_tool_registry_tenant_name",
        "agent_tool_registry",
        ["tenant_id", "tool_name"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "ux_agent_tool_registry_tenant_name", table_name="agent_tool_registry"
    )
    op.drop_index(
        "ix_agent_tool_registry_tenant_category_risk",
        table_name="agent_tool_registry",
    )
    op.drop_table("agent_tool_registry")
    op.drop_index(
        "ux_agent_role_definition_tenant_name",
        table_name="agent_role_definition",
    )
    op.drop_index(
        "ix_agent_role_definition_tenant_kind",
        table_name="agent_role_definition",
    )
    op.drop_table("agent_role_definition")
