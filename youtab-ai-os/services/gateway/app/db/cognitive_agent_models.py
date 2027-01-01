"""Phase 6.5 Commit 6.5.1 — ORM for Multi-agent roles substrate.

Mirrors migration 0027. Property tests in
``tests/cognitive/test_agent_schema.py`` keep this module, the
migration, and the canonical enums in
``app.cognitive.agents.models`` in three-way lockstep:

1. ``AgentRoleKind`` enum values match migration + ORM constants.
2. ``ToolCategory`` enum values match migration + ORM constants.
3. ``ToolRiskClass`` enum values match migration + ORM constants.
"""
from __future__ import annotations

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Index,
    JSON,
    String,
    func,
)

from app.db.database import Base


AGENT_ROLE_KINDS: tuple[str, ...] = (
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

TOOL_CATEGORIES: tuple[str, ...] = (
    "file_op",
    "network",
    "shell",
    "model_call",
    "db_op",
    "memory_op",
    "timeline_op",
)

TOOL_RISK_CLASSES: tuple[str, ...] = ("low", "medium", "high")


def _check_in(column: str, values: tuple[str, ...], name: str) -> CheckConstraint:
    quoted = ", ".join(f"'{v}'" for v in sorted(values))
    return CheckConstraint(f"{column} IN ({quoted})", name=name)


class AgentRoleDefinitionRow(Base):
    """One declarative role contract per (tenant, role)."""

    __tablename__ = "agent_role_definition"

    role_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    kind = Column(String(32), nullable=False)
    name = Column(String(128), nullable=False)
    description = Column(String(2048), nullable=False)
    policy_payload = Column(JSON, nullable=False, server_default="{}")
    metadata_ = Column("metadata", JSON, nullable=False, server_default="{}")
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    last_updated_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        _check_in("kind", AGENT_ROLE_KINDS, "ck_agent_role_definition_kind"),
        Index(
            "ix_agent_role_definition_tenant_kind",
            "tenant_id",
            "kind",
        ),
        Index(
            "ux_agent_role_definition_tenant_name",
            "tenant_id",
            "name",
            unique=True,
        ),
    )


class AgentToolRegistryRow(Base):
    """One canonical tool catalog row per (tenant, tool)."""

    __tablename__ = "agent_tool_registry"

    tool_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    tool_name = Column(String(64), nullable=False)
    category = Column(String(32), nullable=False)
    sandbox_default = Column(Boolean, nullable=False, server_default="1")
    risk_class = Column(String(16), nullable=False, server_default="medium")
    description = Column(String(2048), nullable=False)
    metadata_ = Column("metadata", JSON, nullable=False, server_default="{}")
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in("category", TOOL_CATEGORIES, "ck_agent_tool_registry_category"),
        _check_in(
            "risk_class", TOOL_RISK_CLASSES, "ck_agent_tool_registry_risk_class"
        ),
        Index(
            "ix_agent_tool_registry_tenant_category_risk",
            "tenant_id",
            "category",
            "risk_class",
        ),
        Index(
            "ux_agent_tool_registry_tenant_name",
            "tenant_id",
            "tool_name",
            unique=True,
        ),
    )


__all__ = [
    "AGENT_ROLE_KINDS",
    "AgentRoleDefinitionRow",
    "AgentToolRegistryRow",
    "TOOL_CATEGORIES",
    "TOOL_RISK_CLASSES",
]
