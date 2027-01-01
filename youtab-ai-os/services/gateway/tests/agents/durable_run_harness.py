"""Shared setup for the kill-and-resume proof.

Imported by both halves of the proof, which are deliberately two different
processes: ``_durable_kill_worker.py`` (the worker that gets SIGKILLed) and
``test_durable_kill_and_resume.py`` (the parent that kills it, reaps the run
and resumes it). Neither half may reach into the other's memory — that is the
whole point, since a durability claim that only holds inside one process is
not a durability claim.

Not named ``test_*`` so pytest does not collect it.
"""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.db_models import AgentDefinition
from app.agents.strategies.base import StrategyContext, StrategyResult, StrategyTraceEntry
from app.agents.strategies.registry import register_strategy
from app.db.database import SessionLocal

PROBE_STRATEGY = "durable_probe"
"""Registered under the same name in both processes, with a different body in
each: the worker's blocks forever waiting to be killed, the parent's finishes.
That asymmetry is the test — the resumed run is genuinely picked up by other
code, not by the dead worker's own continuation."""

PRE_KILL_ENTRIES = 3
"""Replay entries the worker appends before it announces it is ready to die."""

POST_RESUME_ENTRIES = 2
"""Replay entries the resuming worker appends."""


class _StubRecall:
    hits: list[Any] = []
    elapsed_ms: int = 0


class StubMemoryBus:
    """A memory bus that touches nothing.

    The proof is about ``agent_runs`` and ``brain_agent_run_event``. Wiring real
    Qdrant recall into it would add a second failure mode without adding any
    evidence, and would make the worker's death ambiguous.
    """

    async def recall(self, _query: Any) -> _StubRecall:
        return _StubRecall()

    async def remember(self, _event: Any) -> None:
        return None


def install_stub_memory_bus(runtime_module) -> None:
    runtime_module.get_memory_bus = lambda: StubMemoryBus()


def register_probe_agent(*, tenant_id: str, agent_name: str) -> str:
    """Insert one agent definition wired to :data:`PROBE_STRATEGY`.

    ``capabilities`` is ``["read_rag"]`` only: enough for the runtime's
    permission check, and short of ``write_memory`` so the run makes no memory
    writes at all.
    """
    agent_id = f"agentdef-{uuid.uuid4().hex}"
    with SessionLocal() as db:
        db.add(
            AgentDefinition(
                id=agent_id,
                tenant_id=tenant_id,
                name=agent_name,
                version=1,
                description="durability proof probe",
                system_prompt="probe",
                capabilities=["read_rag"],
                tool_acl=[],
                reasoning_strategy=PROBE_STRATEGY,
                token_budget=8000,
                cost_budget_cents=100,
                latency_budget_ms=3_600_000,
                memory_recall_kinds=["episodic"],
                memory_recall_limit=1,
                active=True,
            )
        )
        db.commit()
    return agent_id


def register_finishing_probe() -> None:
    """The resuming worker's strategy: append and return."""

    class _Finishing:
        async def run(self, ctx: StrategyContext) -> StrategyResult:
            for i in range(POST_RESUME_ENTRIES):
                ctx.replay.append("note", {"event": "post_resume", "i": i})
            return StrategyResult(
                response="resumed and finished",
                trace=[StrategyTraceEntry(kind="answer", content="resumed and finished")],
            )

    register_strategy(PROBE_STRATEGY, _Finishing)


__all__ = [
    "POST_RESUME_ENTRIES",
    "PRE_KILL_ENTRIES",
    "PROBE_STRATEGY",
    "StubMemoryBus",
    "install_stub_memory_bus",
    "register_finishing_probe",
    "register_probe_agent",
]
