"""Persistent Agent Workspace sessions (``agent_sessions``).

A Session is an owner-scoped working thread that groups an Agent's runs (and,
optionally, belongs to a Project). Tenant+user scoped like the rest of the Agent
Runtime product surface. Kept deliberately minimal and free of server-side
defaults so the ORM matches the migration exactly (no ``alembic check`` drift);
the application sets ``archived``/timestamps.

Distinct from ``youtab_chat_thread`` (the portable chat-message thread module,
ADR 0017): a Session groups *runs*, carries an optional ``project_id``, and has
no message spine. Engine-owned runs associate through the authoritative
``agent_session_runs`` table; no competing association is stored on AgentRun.
"""

from __future__ import annotations

from datetime import datetime

from app.db.database import Base
from sqlalchemy import Boolean, DateTime, ForeignKeyConstraint, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column


class AgentSession(Base):
    __tablename__ = "agent_sessions"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False)
    owner_user_id: Mapped[str] = mapped_column(String, nullable=False)
    project_id: Mapped[str | None] = mapped_column(String, nullable=True)
    title: Mapped[str | None] = mapped_column(String, nullable=True)
    archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "tenant_id", "owner_user_id"],
            ["agent_projects.id", "agent_projects.tenant_id", "agent_projects.owner_user_id"],
            name="fk_agent_sessions_owned_project",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("id", "tenant_id", "owner_user_id", name="uq_agent_sessions_owner_scope"),
        Index("ix_agent_sessions_tenant_owner", "tenant_id", "owner_user_id"),
        Index("ix_agent_sessions_tenant_project", "tenant_id", "project_id"),
    )
