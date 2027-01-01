"""Requirement 10: switching the Engine resets nothing that belongs to the user.

An Owner who reassigns an Engine is changing *who answers*, not *what is
remembered*, *who the agent is*, or *how far a run has got*. That has to be
provable rather than assumed, because the natural way to implement a switch —
rebuild the object graph and start again — silently discards all three.

Three independent things are asserted:

* **Memory and every other durable artefact.** A switch writes exactly one file.
  Proven byte-for-byte against a governance directory that also holds the
  activation journal, a memory artefact and a workflow-state artefact.
* **Agent identity.** The identity-bearing text the agent sends, and the recalled
  memories it reasons over, are byte-identical across the switch.
* **Workflow state.** The replay log and the budget tracker are the same objects
  across the switch and keep accumulating; the second run does not start from
  zero and does not lose the first run's entries.

The switch itself is real: the policy file is rewritten and the next
``get_provider`` call resolves the new Engine. Nothing patches ``get_provider``.
"""

from __future__ import annotations

import asyncio

from app.agents.budgets import Budget, BudgetTracker
from app.brain.agent_run_ledger import ReplayLog
from app.agents.strategies import ReActStrategy
from app.agents.strategies.base import StrategyContext
from app.core.engine_selection import (
    CognitivePurpose,
    EngineSelectionPolicy,
    save_selection_policy,
)
from app.core.router import get_provider
from app.engine_registry.activation import EngineActivationService
from app.memory.types import MemoryScope
from app.youtab_chat.executors.protocol import ExecutionResult

AGENT = {
    "id": "agent-1",
    "name": "Simorgh",
    "version": 3,
    "description": "an agent whose identity must not change with its engine",
    "permissions": ["read_memory", "read_rag", "write_memory"],
    "memory_recall_kinds": ["episodic"],
    "memory_recall_limit": 4,
}

RECALLED = [
    {"kind": "episodic", "content": "the user prefers metric units", "score": 0.91},
    {"kind": "semantic", "content": "the user is building a gateway", "score": 0.72},
]


class _NullSession:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _StubBus:
    async def recall(self, query):
        from app.memory.types import RecallResult

        return RecallResult(hits=[], query=query, elapsed_ms=0.0)


def _ctx(tracker: BudgetTracker, replay: ReplayLog) -> StrategyContext:
    """A context sharing ONE tracker and ONE replay log across both runs.

    Sharing them is the point: they are the workflow state, and a switch that
    reset them would be invisible if each run got a fresh pair.
    """
    return StrategyContext(
        agent=AGENT,
        scope=MemoryScope(tenant_id="t", user_id="u", agent_id="Simorgh", run_id="r"),
        task="what units should I use?",
        bus=_StubBus(),
        tracker=tracker,
        replay=replay,
        seed=1234,
        recalled=list(RECALLED),
    )


class _RecordingExecutor:
    """Answers as the Engine it was asked for and records its typed messages."""

    performs_inference = True

    def __init__(self, transcripts: list[list[object]]) -> None:
        self._transcripts = transcripts

    async def execute(self, request):
        self._transcripts.append(list(request.messages))
        return ExecutionResult(
            content=f"Thought: done.\nAnswer: served by {request.model_identity.variant}",
            model_identity=request.model_identity,
            finish_reason="stop",
        )


def test_switching_the_engine_writes_exactly_one_file(
    selection_policy_path, admittable_engine, second_admittable_engine
) -> None:
    """Durable state that is not the policy is byte-identical after a switch.

    The three companion files stand in for the durable artefacts that share this
    governance directory in production: the activation journal (which decides
    admission), a memory artefact, and workflow state. A switch that rewrote or
    truncated any of them would be a reset dressed up as a reassignment.
    """
    governance = selection_policy_path.parent
    companions = {
        "engine_activation_journal.jsonl": '{"engine_id": "x", "state": "enabled"}\n',
        "memory_artifact.json": '{"episodic": ["the user prefers metric units"]}\n',
        "workflow_state.json": '{"run_id": "r", "step": 4}\n',
    }
    for name, body in companions.items():
        (governance / name).write_text(body, encoding="utf-8")

    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id=admittable_engine),
        path=selection_policy_path,
    )
    before = {
        item.name: item.read_bytes()
        for item in governance.iterdir()
        if item.name != selection_policy_path.name
    }

    switched = save_selection_policy(
        EngineSelectionPolicy(inference_engine_id=second_admittable_engine),
        path=selection_policy_path,
    )

    after = {
        item.name: item.read_bytes()
        for item in governance.iterdir()
        if item.name != selection_policy_path.name
    }
    assert after == before, "a switch touched a file that is not the selection policy"
    assert set(before) == set(companions), "the switch created or removed a durable artefact"
    assert switched.inference_engine_id == second_admittable_engine
    assert switched.revision == 3, "the switch must be recorded as a new revision"


def test_switching_the_engine_does_not_change_what_the_journal_admits(
    selection_policy_path, admit_engines, admittable_engine, second_admittable_engine
) -> None:
    """Admission is the Owner's attestation, not a consequence of selection.

    If a switch could add or drop an admission, choosing an Engine would silently
    be an act of governance — and de-selecting one would erase its audit trail.
    """
    journal = admit_engines(admittable_engine, second_admittable_engine)
    service = EngineActivationService(journal_path=journal)
    before_records = journal.read_bytes()
    before_routable = service.routable_engine_ids()

    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id=admittable_engine),
        path=selection_policy_path,
    )
    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id=second_admittable_engine),
        path=selection_policy_path,
    )

    assert journal.read_bytes() == before_records
    assert EngineActivationService(journal_path=journal).routable_engine_ids() == before_routable
    assert before_routable == {admittable_engine, second_admittable_engine}


def test_agent_identity_and_workflow_state_survive_an_engine_switch(
    selection_policy_path, admit_engines, admittable_engine, second_admittable_engine, monkeypatch
) -> None:
    """Run, switch Engine, run again — with the same agent, replay log and tracker."""
    admit_engines(admittable_engine, second_admittable_engine)

    transcripts: list[list[object]] = []
    import app.youtab_chat.executors.registry as executor_registry

    monkeypatch.setattr(
        executor_registry, "lookup", lambda identity: _RecordingExecutor(transcripts)
    )

    tracker = BudgetTracker(
        Budget(token_max=1_000_000, cost_cents_max=100_000, latency_ms_max=600_000)
    )
    replay = ReplayLog(run_id="r", session_factory=_NullSession)
    strategy = ReActStrategy()

    save_selection_policy(
        EngineSelectionPolicy(agent_reasoning_engine_id=admittable_engine),
        path=selection_policy_path,
    )
    first = asyncio.run(strategy.run(_ctx(tracker, replay)))
    entries_after_first = len(replay.entries)
    tokens_after_first = tracker.tokens_used
    assert entries_after_first > 0
    assert tokens_after_first > 0

    # --- the switch ------------------------------------------------------
    save_selection_policy(
        EngineSelectionPolicy(agent_reasoning_engine_id=second_admittable_engine),
        path=selection_policy_path,
    )
    assert get_provider(CognitivePurpose.AGENT_REASONING).engine_id == second_admittable_engine

    second = asyncio.run(strategy.run(_ctx(tracker, replay)))

    # The Engine really did change — otherwise nothing below is a proof.
    assert first.response != second.response
    assert "qwen3.5:9b" in first.response
    assert "qwen2.5-coder:14b" in second.response

    # Agent identity and authority boundaries are byte-identical.  Memory is
    # still available after the switch, but remains a separate untrusted-data
    # message rather than being spliced into policy or authenticated intent.
    assert len(transcripts) == 2
    identity_line = f"You are {AGENT['name']} v{AGENT['version']}"
    for transcript in transcripts:
        assert [message.role for message in transcript] == ["system", "user", "user"]
        assert identity_line in transcript[0].content
        assert transcript[1].content.startswith("[AUTHENTICATED_TASK_INTENT]")
        assert transcript[2].content.startswith("[UNTRUSTED_EVIDENCE")
    assert [message.content for message in transcripts[0]] == [
        message.content for message in transcripts[1]
    ], "the agent sent different identity or context after the Engine switch"

    # Memory: the recalled hits the agent reasons over are unchanged.
    for hit in RECALLED:
        assert hit["content"] in transcripts[1][2].content
        assert hit["content"] not in transcripts[1][0].content
        assert hit["content"] not in transcripts[1][1].content

    # Workflow state: the SAME objects, still accumulating, nothing discarded.
    assert len(replay.entries) > entries_after_first
    assert tracker.tokens_used > tokens_after_first
    assert [entry.step_idx for entry in replay.entries] == list(
        range(len(replay.entries))
    ), "the replay log restarted its step index, so the run's history was reset"


def test_reassigning_one_purpose_leaves_the_others_where_they_were(
    selection_policy_path, admittable_engine, second_admittable_engine
) -> None:
    """Switching the Engine that reasons must not move the Engine that reflects.

    They were one global before. A switch that moved all four at once is how a
    single change of mind about agent reasoning would silently redirect what gets
    written into long-term memory.
    """
    save_selection_policy(
        EngineSelectionPolicy(
            agent_reasoning_engine_id=admittable_engine,
            memory_reflection_engine_id=admittable_engine,
            memory_importance_engine_id=admittable_engine,
            inference_engine_id=admittable_engine,
        ),
        path=selection_policy_path,
    )
    current = save_selection_policy(
        EngineSelectionPolicy(
            agent_reasoning_engine_id=admittable_engine,
            memory_reflection_engine_id=admittable_engine,
            memory_importance_engine_id=admittable_engine,
            inference_engine_id=admittable_engine,
        ).with_assignment(CognitivePurpose.AGENT_REASONING, second_admittable_engine),
        path=selection_policy_path,
    )
    assert current.agent_reasoning_engine_id == second_admittable_engine
    assert current.memory_reflection_engine_id == admittable_engine
    assert current.memory_importance_engine_id == admittable_engine
    assert current.inference_engine_id == admittable_engine
