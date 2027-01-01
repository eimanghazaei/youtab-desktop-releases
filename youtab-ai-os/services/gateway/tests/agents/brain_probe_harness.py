"""Shared setup for the ADR-0044 Agent-to-One-Brain proofs.

Not named ``test_*`` so pytest does not collect it.

These proofs drive the *real* :func:`app.agents.runtime.run_agent_async` against a
*real* :class:`app.memory.bus.MemoryBus` over real PostgreSQL, and read the
verdict from the database. Nothing below the Brain is mocked: the point of the
capstone is that an Agent run enters the same owner-scoped memory namespace Chat
uses, and a fake bus that filtered in Python (as an earlier chat double did)
would prove nothing about the SQL predicate production runs.

The one injected component is the importance scorer, fixed high so selective
memory never silently drops a fixture row — which would turn "Chat's fact
reached the agent" into "the fact was never stored", a pass for the wrong
reason (the same reasoning as ``tests/brain/test_memory_user_isolation_pg``).
"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any

from app.agents.db_models import AgentDefinition
from app.agents.strategies.base import StrategyContext, StrategyResult, StrategyTraceEntry
from app.agents.strategies.registry import register_strategy
from app.brain.contracts import MemoryNamespace
from app.brain.memory_link import BrainMemory
from app.db.database import SessionLocal
from app.memory.bus import MemoryBus
from app.memory.embeddings import HashFallbackProvider
from app.memory.store import MemoryStore
from app.memory.types import EventSource, MemoryEvent, MemoryKind, MemoryScope, RecallQuery
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

POSTGRES_URL = os.getenv("DATABASE_URL", "")
IS_POSTGRES = POSTGRES_URL.startswith(("postgresql://", "postgresql+psycopg2://"))
SKIP_REASON = (
    "the Agent-to-One-Brain proofs read a SQL isolation/continuity predicate; "
    "proving them needs the real database that executes it. CI runs PostgreSQL."
)

#: Strategy name every probe agent uses.
PROBE_STRATEGY = "adr44_brain_probe"

_MARK_RE = re.compile(r"MARK=(\S+)")
_EXPECTED_AGENT_VERDICTS: dict[str, bool] = {}


class _FixedImportance:
    """Scores every write above the persistence threshold (see module docstring)."""

    name = "fixed-high"

    def score(self, event) -> float:
        return 9.0


class _ProbeStrategy:
    """A deterministic strategy that makes the Brain connection observable.

    * It reports the Brain-recalled memory it was handed (``ctx.recalled``) so a
      test can assert that Chat's fact reached the agent — recall happened
      through the Brain, before the agent reasoned.
    * It emits a **response-only** marker derived from the task's ``MARK=<id>``
      token (``AGENT-DID <id>``). The marker is absent from the task text, so a
      later Chat recall that finds it proves the *agent's produced result* — not
      the task — was written to the shared namespace.
    * It records whether it saw an engine on the context, so a test can show the
      engine choice was routed through the Brain.
    """

    name = PROBE_STRATEGY

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        match = _MARK_RE.search(ctx.task or "")
        mark = match.group(1) if match else "nomark"
        recalled = " || ".join(str(item.get("content", "")) for item in ctx.recalled)
        has_engine = ctx.provider is not None
        response = f"AGENT-DID {mark} ENGINE[{has_engine}] RECALLED[{recalled}]"
        return StrategyResult(
            response=response,
            trace=[StrategyTraceEntry(kind="answer", content=response, meta={"mark": mark})],
        )


# Registered at import so a probe agent's ``reasoning_strategy`` resolves.
register_strategy(PROBE_STRATEGY, _ProbeStrategy)


def make_bus() -> MemoryBus:
    """A real MemoryBus over the real PostgreSQL schema (deterministic writes)."""

    engine = create_engine(POSTGRES_URL, future=True)
    factory = sessionmaker(bind=engine, future=True)
    store = MemoryStore(session_factory=factory)
    return MemoryBus(
        store=store,
        embeddings=HashFallbackProvider(dim=384),
        importance=_FixedImportance(),
    )


def unique_tenant() -> str:
    return f"adr44-{uuid.uuid4().hex[:10]}"


def unique_user() -> str:
    return f"adr44-u{uuid.uuid4().hex[:10]}"


def register_probe_agent(
    *,
    tenant_id: str,
    name: str | None = None,
    capabilities: list[str] | None = None,
    strategy: str = PROBE_STRATEGY,
    token_budget: int = 100_000,
    cost_budget_cents: int = 10_000,
    latency_budget_ms: int = 3_600_000,
    tool_acl: list[str] | None = None,
    expected_obligation_satisfied: bool = True,
) -> dict[str, Any]:
    """Insert one probe agent definition. Returns ``{"id","name"}``."""

    agent_name = name or f"probe_{uuid.uuid4().hex[:8]}"
    agent_id = f"agentdef-{uuid.uuid4().hex}"
    with SessionLocal() as db:
        db.add(
            AgentDefinition(
                id=agent_id,
                tenant_id=tenant_id,
                name=agent_name,
                version=1,
                description="ADR-0044 one-brain proof probe",
                system_prompt="probe",
                capabilities=capabilities or ["read_rag", "read_memory", "write_memory"],
                tool_acl=tool_acl if tool_acl is not None else [],
                reasoning_strategy=strategy,
                token_budget=token_budget,
                cost_budget_cents=cost_budget_cents,
                latency_budget_ms=latency_budget_ms,
                memory_recall_kinds=["episodic", "reflective"],
                memory_recall_limit=8,
                active=True,
            )
        )
        db.commit()
    # Independent test oracle declared before execution. Runtime-produced
    # response/trace content cannot promote or alter this verdict.
    _EXPECTED_AGENT_VERDICTS[agent_id] = expected_obligation_satisfied
    return {"id": agent_id, "name": agent_name}


async def chat_writes(bus: MemoryBus, *, tenant: str, user: str, content: str):
    """One memory written the way the Chat surface writes it.

    A ``chat`` surface episodic write under the owner ``(tenant, user)`` scope —
    the exact ``MemoryEvent`` :meth:`BrainMemory.remember_turn` constructs when
    Chat completes a turn. Returns the store receipt so a test can take the row
    id (needed for a correction/supersession).
    """

    from app.memory.authority import (
        MemoryConsentBasis,
        MemoryOperation,
        MemoryPurpose,
        MemoryRetentionClass,
        personal_write_authority,
    )

    return await bus.remember(
        MemoryEvent(
            scope=MemoryScope(tenant_id=tenant, user_id=user),
            authority=personal_write_authority(
                tenant_id=tenant,
                user_id=user,
                agent_id=None,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.CONVERSATION_CONTINUITY,
                consent_basis=MemoryConsentBasis.AUTHENTICATED_INTERACTION,
                retention_class=MemoryRetentionClass.STANDARD,
                source_surface="agent-brain-probe:chat",
                correlation_id=f"chat-probe:{user}",
            ),
            kind=MemoryKind.EPISODIC,
            source=EventSource.CHAT_TURN,
            content=content,
            tags=["turn", "assistant", "chat"],
            provenance={"brain": "Simorgh", "surface": "chat"},
        )
    )


async def chat_recall(bus: MemoryBus, *, tenant: str, user: str, query: str, limit: int = 20):
    """What the Chat surface would recall for this user (owner-scoped)."""

    namespace = MemoryNamespace(tenant_id=tenant, user_id=user, surface="chat")
    recalled, degradation = await BrainMemory(bus=bus).recall(
        namespace=namespace, query_text=query, limit=limit
    )
    return recalled, degradation


async def raw_recall(bus: MemoryBus, *, tenant: str, user: str, query: str, limit: int = 20):
    """A direct scope recall, for asserting cross-user/cross-tenant isolation."""

    return await bus.recall(
        RecallQuery(
            scope=MemoryScope(tenant_id=tenant, user_id=user),
            query_text=query,
            kinds=[MemoryKind.EPISODIC, MemoryKind.REFLECTIVE],
            limit=limit,
        )
    )


def recalled_contents(run_result: dict[str, Any]) -> list[str]:
    """The contents the agent run recalled, from its response payload."""

    return [str(item.get("content", "")) for item in run_result.get("recalled", [])]


def install_real_goal_admission(monkeypatch, *, bus, engine_holder=None):
    """Admit the REAL ``run_agent_async`` path on the test bus by relaxing only
    the two fail-closed admission gates.

    Unlike :func:`tests.agents._agent_brain_pg_harness.install_verified_goal`,
    this keeps ``get_agent_for`` and ``get_strategy`` *real*, so a run resolves
    the actual :class:`AgentDefinition` registered by :func:`register_probe_agent`
    and the actual strategy from the registry — required by the recursion proofs,
    where a parent and its children run *different* registered strategies. It
    installs a permissive goal-profile resolver and an accepting,
    observation-recording evidence authority on both the parent runtime and the
    child runtime, and keeps the real ``drive_verified_goal`` so delegation and
    conserved-grant accounting execute for real. Returns the evidence authority.
    """

    from app.agents.goal_runtime import drive_verified_goal as durable_driver

    from tests.agents._agent_brain_pg_harness import ENGINE_A, RecordingEngine, _verified_contract
    from tests.agents.runtime_evidence import LocalTestRuntimeObservationEvidenceAuthority

    evidence = LocalTestRuntimeObservationEvidenceAuthority()
    _EXPECTED_AGENT_VERDICTS.clear()
    holder = engine_holder or {"identity": ENGINE_A}

    class _Resolver:
        async def resolve(self, request):
            # The root grant is the agent's own token budget (split input/output),
            # so a recursion tree draws real, conserved headroom from it — not a
            # fixed 500/500 that would starve later children. A child then carves
            # from the parent's *remaining* share (reserve_child_share).
            from app.agents.registry import get_agent_for

            agent = get_agent_for(request.agent_name, tenant_id=request.tenant_id) or {}
            budget = max(2, int(agent.get("token_budget", 1000)))
            cost = max(1, int(agent.get("cost_budget_cents", 1))) * 10_000
            return _verified_contract(
                tenant_id=request.tenant_id,
                user_id=request.user_id,
                agent_id=request.agent_id,
                task=request.task,
                max_input_tokens=max(1, budget // 2),
                max_output_tokens=max(1, budget // 2),
                max_cost_microunits=cost,
            )

    async def _driver(goal_contract, **kwargs):
        execute_iteration = kwargs.pop("execute_iteration")

        async def observed(run_id, iteration):
            observation = await execute_iteration(run_id, iteration)
            evidence.record_executor_observation(
                response=observation.response,
                trace_kinds=observation.trace_kinds,
                # Test-only simulation of a separate obligation verifier. This
                # value is queued independently from response presence so the
                # adversarial runtime test can prove that prose cannot certify
                # completion. Production has no executor-derived adapter.
                obligation_satisfied=_EXPECTED_AGENT_VERDICTS.get(goal_contract.agent_id, False),
            )
            return observation

        return await durable_driver(goal_contract, execute_iteration=observed, **kwargs)

    monkeypatch.setattr("app.agents.runtime.get_memory_bus", lambda: bus)
    monkeypatch.setattr(
        "app.core.router.get_provider",
        lambda _purpose: RecordingEngine(holder["identity"]),
    )
    monkeypatch.setattr("app.agents.runtime.get_goal_profile_resolver", lambda: _Resolver())
    monkeypatch.setattr("app.agents.runtime.get_runtime_evidence_authority", lambda: evidence)
    monkeypatch.setattr("app.agents.runtime.drive_verified_goal", _driver)
    # The child runtime carries its own bindings to the same fail-closed gates;
    # a delegated child must admit and verify through the same relaxed authority.
    monkeypatch.setattr("app.agents.child_runtime.get_runtime_evidence_authority", lambda: evidence)
    monkeypatch.setattr("app.agents.child_runtime.drive_verified_goal", _driver)
    # The orchestration layer (delegate_async) resolves the evidence authority
    # through its own binding when a caller does not thread one; a delegated
    # child must verify through the same relaxed authority as the root.
    monkeypatch.setattr("app.agents.orchestration.get_runtime_evidence_authority", lambda: evidence)
    return evidence
