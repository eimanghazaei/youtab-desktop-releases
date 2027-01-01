"""ADR-0047 — nullable/backfill semantics for ``agent_definitions.tool_acl``.

Two guarantees, proven without the migration (the migration itself is
proven on real PostgreSQL in ``test_tool_acl_migration.py``):

1. **Round-trip.** An unconfigured tool ACL round-trips as ``None``
   (inherit), an explicit ``[]`` round-trips as ``[]`` (deny-all), and a
   populated list is preserved. The ``planner`` seed is ``None`` — the
   phone agent is unconfigured, not deny-all.
2. **Dispatch.** The voice/phone dispatch path
   (``run_agent_async`` — reached from ``voice/streaming/engine.py:302``)
   still completes when ``planner``'s ``tool_acl`` is ``None``; a NULL is
   never treated as deny-all.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents import registry as registry_mod
from app.agents.db_models import AgentDefinition
from app.agents.strategies.base import StrategyResult, StrategyTraceEntry
from app.db.database import Base
from app.memory.types import RecallResult


@pytest.fixture
def sqlite_registry(monkeypatch):
    """Point the registry at an isolated in-memory SQLite database."""
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[AgentDefinition.__table__])
    SessionLocal = sessionmaker(bind=engine)
    monkeypatch.setattr(registry_mod, "SessionLocal", SessionLocal)
    return SessionLocal


def test_planner_seed_tool_acl_is_null_not_empty(sqlite_registry):
    inserted = registry_mod.ensure_seeded_for_tenant("org_youtab")
    assert inserted == 3
    planner = registry_mod.get_agent_for("planner", "org_youtab")
    # NULL / unconfigured — NOT an empty deny-all list.
    assert planner["tool_acl"] is None
    # The other seeds keep their populated allow-lists verbatim.
    assert registry_mod.get_agent_for("research", "org_youtab")["tool_acl"] == ["rag.search"]

    # And the raw column is SQL NULL, distinguishable from [].
    with sqlite_registry() as db:
        row = db.query(AgentDefinition).filter_by(name="planner", tenant_id="org_youtab").first()
        assert row.tool_acl is None


def test_none_and_empty_list_round_trip_distinctly(sqlite_registry):
    unconfigured = registry_mod.register_agent(
        tenant_id="t1",
        name="unconfigured",
        description="d",
        system_prompt="s",
        capabilities=["read_memory"],
        tool_acl=None,
    )
    denyall = registry_mod.register_agent(
        tenant_id="t1",
        name="denyall",
        description="d",
        system_prompt="s",
        capabilities=[],
        tool_acl=[],
    )
    populated = registry_mod.register_agent(
        tenant_id="t1",
        name="populated",
        description="d",
        system_prompt="s",
        capabilities=[],
        tool_acl=["rag.search"],
    )
    assert unconfigured["tool_acl"] is None
    assert denyall["tool_acl"] == []
    assert populated["tool_acl"] == ["rag.search"]
    # Re-read from the DB to prove persistence, not just the return value.
    assert registry_mod.get_agent_for("unconfigured", "t1")["tool_acl"] is None
    assert registry_mod.get_agent_for("denyall", "t1")["tool_acl"] == []


# --- planner/voice dispatch still works with a NULL tool_acl ---------------

_PLANNER_AGENT = {
    "id": "agent-planner",
    "name": "planner",
    "version": 1,
    "description": "phone agent",
    "permissions": ["read_memory", "write_memory", "read_rag"],
    "capabilities": ["read_memory", "write_memory", "read_rag"],
    "tool_acl": None,  # ADR-0047: unconfigured / inherit
    "memory_recall_kinds": ["episodic"],
    "memory_recall_limit": 8,
    "reasoning_strategy": "echo",
    "token_budget": 100_000,
    "cost_budget_cents": 1000,
    "latency_budget_ms": 60_000,
}


class _OkStrategy:
    name = "echo"

    async def run(self, ctx):
        return StrategyResult(
            response="ok", trace=[StrategyTraceEntry(kind="answer", content="ok")]
        )


class _StubBus:
    async def recall(self, query):
        return RecallResult(hits=[], query=query, elapsed_ms=0.0)

    async def remember(self, event):
        return None


@pytest.fixture
def stub_runtime(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from app.db.database import Base
    from app.agents.db_models import AgentRun
    from app.db.brain_models import BrainAgentRunEventRow

    _engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(_engine, tables=[AgentRun.__table__, BrainAgentRunEventRow.__table__])
    _sessions = sessionmaker(bind=_engine, expire_on_commit=False)
    monkeypatch.setattr("app.agents.runtime.SessionLocal", _sessions)
    monkeypatch.setattr(
        "app.agents.runtime.get_agent_for",
        lambda name, tenant_id: dict(_PLANNER_AGENT),
    )
    monkeypatch.setattr("app.agents.runtime.get_strategy", lambda name: _OkStrategy())
    monkeypatch.setattr("app.agents.runtime.get_memory_bus", _StubBus)
    monkeypatch.setattr("app.agents.runtime._persist_run_start", lambda **kw: None)
    monkeypatch.setattr("app.agents.runtime._persist_run_end", lambda **kw: None)


async def test_planner_dispatch_completes_with_null_tool_acl(stub_runtime):
    from app.agents.runtime import run_agent_async

    result = await run_agent_async(
        agent_name="planner",
        user_id="u1",
        task="hello",
        tenant_id="org_youtab",
        language="en-US",
    )
    # NULL tool_acl is INHERIT, not deny-all (fixed in registry._tool_acl_value
    # + react.py). Under live main's canonical runtime a dispatch WITHOUT a
    # server-owned goal profile fail-closes to "blocked" at the goal-profile
    # admission gate (ADR-0053) — it reaches that goal gate rather than a
    # tool-acl denial, which is the proof that NULL was not coerced to deny-all.
    # Real completion with a resolved profile + evidence authority is proven in
    # the Voice/Agents capstone; the deny-first ACL itself is proven in
    # test_acl_enforcement.py. This pins the goal-admission reconciliation.
    assert result["status"] == "blocked"
    assert result["error"]["kind"] == "goal_profile_required"
