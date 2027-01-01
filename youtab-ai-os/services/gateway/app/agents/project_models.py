"""Persistent Agent Workspace projects (``agent_projects``).

A Project groups an owner's Sessions, files, and runs. Tenant+user scoped like
the rest of the Agent Runtime product surface. Kept deliberately minimal and
free of server-side defaults so the ORM matches the migration exactly (no
``alembic check`` drift); the application sets ``archived``/timestamps.
"""

from __future__ import annotations

from datetime import datetime

from app.db.database import Base
from sqlalchemy import Boolean, DateTime, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column


class AgentProject(Base):
    __tablename__ = "agent_projects"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False)
    owner_user_id: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    description: Mapped[str | None] = mapped_column(String, nullable=True)
    archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("id", "tenant_id", "owner_user_id", name="uq_agent_projects_owner_scope"),
        Index("ix_agent_projects_tenant_owner", "tenant_id", "owner_user_id"),
    )
