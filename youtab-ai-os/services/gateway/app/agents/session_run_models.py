"""Session <-> engine-run association (``agent_session_runs``).

On the canonical architecture the Youtab Agent Runtime engine OWNS runs; the
gateway is the control plane. To let an Agent Workspace Session group the runs
started inside it (and survive a reload/reopen), the gateway records a tiny
owner-scoped mapping from a Session to each engine ``run_id`` created in it.

Kept minimal and free of server-side defaults so the ORM matches the migration
exactly (no ``alembic check`` drift). Not a memory_* table — app-layer A01
(tenant_id, user_id) scoping is the isolation mechanism.
"""

from __future__ import annotations

from datetime import datetime

from app.db.database import Base
from sqlalchemy import DateTime, ForeignKeyConstraint, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column


class AgentSessionRun(Base):
    __tablename__ = "agent_session_runs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False)
    user_id: Mapped[str] = mapped_column(String, nullable=False)
    session_id: Mapped[str] = mapped_column(String, nullable=False)
    run_id: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "tenant_id", "user_id"],
            ["agent_sessions.id", "agent_sessions.tenant_id", "agent_sessions.owner_user_id"],
            name="fk_agent_session_runs_owned_session",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("tenant_id", "run_id", name="uq_agent_session_runs_run"),
        Index("ix_agent_session_runs_session", "tenant_id", "user_id", "session_id"),
        Index("ix_agent_session_runs_run", "tenant_id", "run_id"),
    )
