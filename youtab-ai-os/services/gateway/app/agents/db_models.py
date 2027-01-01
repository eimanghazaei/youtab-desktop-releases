"""Persistence for the agent runtime.

Tables
------
- ``agent_definitions``  — versioned agent specs (system prompt, capabilities,
  tool ACL, reasoning strategy, model preference, per-run budgets).
- ``agent_runs``         — one row per ``run_agent`` invocation, with status,
  budget consumption, replay seed, and final outcome.
  (Agent-run step events — model calls, tool calls, memory ops, RNG draws,
  heartbeats, lease transitions — were retired from here into the Cognitive
  Ledger's ``brain_agent_run_event`` table; see ``app.brain.agent_run_ledger``.)

Phase 2 lays down the schema and a minimal write-path; Phase 2.2 fills in
reasoning strategies; Phase 2.3 wires streaming + cancellation + HITL.
"""

from __future__ import annotations

from datetime import datetime

from app.db.database import Base
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column


class AgentDefinition(Base):
    """A versioned agent spec.

    The combination ``(tenant_id, name, version)`` is unique. ``active``
    pins which version a tenant gets when the runtime resolves an agent
    by name; older versions remain queryable for replay.
    """

    __tablename__ = "agent_definitions"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String, nullable=False, index=True)
    version: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=1)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    system_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    capabilities: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)  # list[str]
    # ADR-0047: NULL = unconfigured / inherit, an explicit [] = deny-all.
    # Nullable so the two are distinguishable; no client-side default, so an
    # explicit ``None`` is persisted as SQL NULL rather than coerced to [].
    tool_acl: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)  # list[str] | None
    reasoning_strategy: Mapped[str] = mapped_column(String, default="echo", nullable=False)
    # 'echo' (Phase 2.1 baseline) | 'react' | 'plan_and_solve' | 'reflexion' | 'tot' (Phase 2.2)

    model_preference: Mapped[str | None] = mapped_column(String, nullable=True)  # provider hint
    # OpenAI Realtime voice for phone calls. One of: alloy, ash, ballad,
    # coral, echo, sage, shimmer, verse. NULL → engine falls back to
    # OPENAI_REALTIME_VOICE env var or the hardcoded default.
    voice: Mapped[str | None] = mapped_column(String, nullable=True)
    token_budget: Mapped[int] = mapped_column(Integer, default=8000, nullable=False)
    cost_budget_cents: Mapped[int] = mapped_column(
        Integer, default=100, nullable=False
    )  # 100 c = $1
    latency_budget_ms: Mapped[int] = mapped_column(Integer, default=60_000, nullable=False)
    memory_recall_kinds: Mapped[list[str]] = mapped_column(
        JSON, default=list, nullable=False
    )  # list[str]
    memory_recall_limit: Mapped[int] = mapped_column(SmallInteger, default=8, nullable=False)

    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    # ADR-0067: product-CRUD attribution — the user who created this definition
    # through /v1/agents/definitions. Nullable; attribution ONLY, never a WHERE
    # filter (tenant_id stays the sole isolation key). Legacy /register rows and
    # pre-existing rows leave it NULL.
    created_by_user_id: Mapped[str | None] = mapped_column(String, nullable=True)

    __table_args__ = (
        Index(
            "ix_agent_definitions_tenant_name_version",
            "tenant_id",
            "name",
            "version",
            unique=True,
        ),
        # ADR-0067: at most one ACTIVE version per (tenant, name). Different
        # tenants may share a name and any number of inactive historical
        # versions may coexist; only the active slot is unique. Enforced in
        # PostgreSQL and SQLite via a partial unique index (see migration 0111).
        Index(
            "uq_agent_definitions_active_name",
            "tenant_id",
            "name",
            unique=True,
            postgresql_where=text("active"),
            sqlite_where=text("active"),
        ),
    )


class AgentDefinitionRetirement(Base):
    """Durable retirement tombstone for a ``(tenant_id, normalized_name)`` — the
    name-scoped retirement identity (ADR-0067). A row here means a tenant admin
    retired the name; it survives even when no version rows remain, and only an
    explicit tenant-admin revive clears it. ``normalized_name`` is the
    whitespace-collapsed, 200-capped, casefolded name, so casing/whitespace
    variants cannot bypass retirement. Different tenants may retire the same name
    independently (tenant_id is part of the key)."""

    __tablename__ = "agent_definition_retirement"

    tenant_id: Mapped[str] = mapped_column(String, primary_key=True)
    normalized_name: Mapped[str] = mapped_column(String, primary_key=True)
    retired_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    retired_by_user_id: Mapped[str | None] = mapped_column(String, nullable=True)


class AgentRun(Base):
    """One invocation of an agent against a task."""

    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    agent_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    agent_name: Mapped[str] = mapped_column(String, nullable=False, index=True)
    agent_version: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    task: Mapped[str] = mapped_column(Text, nullable=False)
    response: Mapped[str | None] = mapped_column(Text, nullable=True)

    status: Mapped[str] = mapped_column(String, nullable=False, default="queued", index=True)
    # 'queued' | 'running' | 'completed' | 'blocked' | 'failed' | 'cancelled' |
    # 'expired' | 'kill_switched'. Only verifier-gated runs may be 'completed'.

    seed: Mapped[int] = mapped_column(Integer, nullable=False)  # RNG seed for replay
    strategy: Mapped[str] = mapped_column(String, nullable=False)  # snapshot of the strategy used

    # Budget consumption (post-hoc)
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cost_cents: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Budget caps (snapshot from definition at run-start, so future edits
    # to the definition don't change the historical record).
    token_budget: Mapped[int] = mapped_column(Integer, nullable=False)
    cost_budget_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_budget_ms: Mapped[int] = mapped_column(Integer, nullable=False)

    error_kind: Mapped[str | None] = mapped_column(
        String, nullable=True
    )  # 'budget_exceeded' | 'tool_error' | ...
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# The legacy per-run replay model was retired by the Cognitive Ledger
# convergence. Agent-run step events now live in the Ledger-owned
# ``brain_agent_run_event`` table (``BrainAgentRunEventRow`` in
# ``app.db.brain_models``), written through the one replay authority
# ``app.brain.agent_run_ledger``. See migration 0102 for the table drop and
# ``tests/ci_hardening`` for the guard that keeps it retired.
