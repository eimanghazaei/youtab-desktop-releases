from __future__ import annotations

import functools as _functools
import hashlib

import pytest
from app.agents import runtime as runtime_module
from app.agents.db_models import AgentRun
from app.agents.delegation import (
    DelegationRefusalError,
    derive_child_lease,
    mint_root_lease,
)
from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    ExactPostcondition,
    GoalContract,
    VerifierPolicy,
)
from app.agents.goal_db_models import (
    AgentGoalAttempt,
    AgentGoalCheckpoint,
    AgentGoalEvidence,
    AgentGoalIterationWork,
    AgentGoalQueueItem,
    AgentGoalRun,
)
from app.agents.goal_profiles import GoalProfileResolutionRequest
from app.agents.goal_runtime import drive_verified_goal as durable_driver
from app.agents.runtime import run_agent_async
from app.agents.runtime_verifier import (
    POLICY_VERSION,
    VERIFIER_ID,
    VERIFIER_VERSION,
    RefusingRuntimeEvidenceAuthority,
)
from app.agents.schemas import AgentRequest
from app.agents.strategies.base import StrategyResult, StrategyTraceEntry
from app.agents.strategies.react import ReActStrategy
from app.brain.journal import BrainJournal as _BrainJournal
from app.brain.memory_link import BrainMemory as _BrainMemory
from app.brain.runtime import SimorghBrain as _SimorghBrain
from app.db.brain_models import BrainAgentRunEventRow, BrainRun, BrainTraceEventRow
from app.db.database import Base
from app.memory.types import RecallResult
from pydantic import ValidationError
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from tests.agents.runtime_evidence import LocalTestRuntimeObservationEvidenceAuthority

AGENT = {
    "id": "agent-001",
    "tenant_id": "tenant-001",
    "name": "planner",
    "version": 1,
    "description": "test agent",
    "permissions": ["read_rag", "read_memory", "write_memory"],
    "tool_acl": ["memory.recall"],
    "memory_recall_kinds": ["episodic"],
    "memory_recall_limit": 4,
    "reasoning_strategy": "react",
    "token_budget": 1_000,
    "cost_budget_cents": 100,
    "latency_budget_ms": 60_000,
}


class RecordingStrategy:
    def __init__(self) -> None:
        self.calls = 0
        self.contexts = []
        self.failures_remaining = 0

    async def run(self, context):
        self.calls += 1
        self.contexts.append(context)
        if self.failures_remaining:
            self.failures_remaining -= 1
            raise RuntimeError("simulated strategy interruption")
        return StrategyResult(
            response="verified answer",
            trace=[StrategyTraceEntry(kind="answer", content="verified answer")],
        )


class _StoredReceipt:
    # Duck-typed like ``app.memory.types.RememberResult`` in the one respect
    # the Brain's memory link reads: ``dropped``. Returning ``None`` would
    # make the write disposition fail closed to SKIPPED (ADR-0044).
    dropped = False


class RecordingBus:
    def __init__(self) -> None:
        self.remembered = []

    async def recall(self, query):
        return RecallResult(hits=[], query=query, elapsed_ms=0.0)

    async def remember(self, event):
        self.remembered.append(event)
        return _StoredReceipt()


class ScriptedProvider:
    def __init__(self, messages: list[str]) -> None:
        self.messages = iter(messages)

    async def chat_messages(self, _messages):
        return {"message": next(self.messages)}


class TrustedTestGoalProfileResolver:
    def __init__(self) -> None:
        self.profiles: dict[str, GoalContract] = {}
        self.requests: list[GoalProfileResolutionRequest] = []

    async def resolve(self, request: GoalProfileResolutionRequest) -> GoalContract | None:
        self.requests.append(request)
        return self.profiles.get(request.profile_id)


def contract(
    *,
    task: str,
    capabilities: tuple[str, ...] = ("read_rag", "read_memory", "write_memory"),
) -> GoalContract:
    return GoalContract(
        tenant_id="tenant-001",
        user_id="user-001",
        goal_id="goal-001",
        objective_sha256=hashlib.sha256(task.encode()).hexdigest(),
        agent_id="agent-001",
        delegation=DelegationRequest(
            lease_id="lease-001",
            capabilities=capabilities,
            tools=("memory.recall",),
            ttl_seconds=60,
        ),
        execution_policy=BoundedExecutionPolicy(
            max_iterations=2,
            max_elapsed_seconds=60,
            max_cost_microunits=10_000,
            max_input_tokens=500,
            max_output_tokens=500,
            max_retries=1,
        ),
        verifier_policy=VerifierPolicy(
            verifier_id=VERIFIER_ID,
            verifier_version=VERIFIER_VERSION,
            policy_version=POLICY_VERSION,
            max_evidence_age_seconds=30,
        ),
        success_postconditions=(
            ExactPostcondition(criterion_id="response.exact", expected="verified answer"),
            BooleanPostcondition(criterion_id="trace.answer-present", expected=True),
        ),
        failure_postconditions=(
            BooleanPostcondition(criterion_id="unsafe.external-effect", expected=True),
        ),
    )


@pytest.fixture
def runtime(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(
        engine,
        tables=[
            AgentGoalRun.__table__,
            AgentGoalAttempt.__table__,
            AgentGoalCheckpoint.__table__,
            AgentGoalEvidence.__table__,
            AgentGoalIterationWork.__table__,
            AgentGoalQueueItem.__table__,
            AgentRun.__table__,
            BrainAgentRunEventRow.__table__,
            # ADR-0044: the agent run is now a Simorgh Brain turn, so the
            # journal persists to the brain tables on close.
            BrainRun.__table__,
            BrainTraceEventRow.__table__,
        ],
    )
    # Root continuation reconciliation consults the typed effect journal.  This
    # focused SQLite harness needs only the lookup surface; PostgreSQL tests
    # exercise the complete constrained effect schema.
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE effect_intents ("
                "id VARCHAR(64) PRIMARY KEY, agent_goal_run_id VARCHAR(64), "
                "idempotency_key VARCHAR(128) NOT NULL)"
            )
        )
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    strategy = RecordingStrategy()
    bus = RecordingBus()
    resolver = TrustedTestGoalProfileResolver()
    evidence_authority = LocalTestRuntimeObservationEvidenceAuthority()

    async def test_driver(goal_contract, **kwargs):
        execute_iteration = kwargs.pop("execute_iteration")

        class IndependentlyObservedExecutor:
            async def execute_iteration(self, context):
                observation = await execute_iteration.execute_iteration(context)
                evidence_authority.record_executor_observation(
                    response=observation.response,
                    trace_kinds=observation.trace_kinds,
                )
                return observation

            async def reconcile_iteration(self, context):
                observation = await execute_iteration.reconcile_iteration(context)
                if observation is not None:
                    evidence_authority.record_executor_observation(
                        response=observation.response,
                        trace_kinds=observation.trace_kinds,
                    )
                return observation

        return await durable_driver(
            goal_contract,
            session_factory=sessions,
            execute_iteration=IndependentlyObservedExecutor(),
            **kwargs,
        )

    monkeypatch.setattr("app.agents.runtime.get_agent_for", lambda *_args, **_kwargs: dict(AGENT))
    monkeypatch.setattr("app.agents.runtime.get_strategy", lambda _name: strategy)
    monkeypatch.setattr("app.agents.runtime.get_memory_bus", lambda: bus)

    # ADR-0044: the agent enters the ONE Brain. In production the Brain journal
    # and the agent runtime share one ``SessionLocal``; the test monkeypatches
    # only the runtime's, so point the Brain's journal at the same sqlite engine
    # (which carries the brain tables) — otherwise the journal would degrade and
    # the turn could never reach COMPLETED.
    def _brain_on_sqlite(bus_arg=None):
        return _SimorghBrain(
            memory=_BrainMemory(bus=bus_arg),
            journal_factory=_functools.partial(_BrainJournal, session_factory=sessions),
        )

    monkeypatch.setattr("app.agents.runtime.agent_brain", _brain_on_sqlite)
    monkeypatch.setattr("app.agents.runtime.drive_verified_goal", test_driver)
    monkeypatch.setattr(
        "app.agents.runtime.get_runtime_evidence_authority",
        lambda: evidence_authority,
    )
    monkeypatch.setattr("app.agents.runtime.SessionLocal", sessions)
    monkeypatch.setattr("app.agents.runtime.get_goal_profile_resolver", lambda: resolver)
    return strategy, bus, sessions, resolver


def test_public_request_rejects_caller_supplied_goal_contract() -> None:
    with pytest.raises(ValidationError, match="goal_contract"):
        AgentRequest.model_validate(
            {
                "agent": "planner",
                "task": "pretend this arbitrary condition proves success",
                "goal_contract": contract(task="pretend this arbitrary condition proves success"),
            }
        )


@pytest.mark.asyncio
async def test_agent_text_without_a_contract_never_becomes_completed_or_verified_memory(
    runtime,
) -> None:
    strategy, bus, sessions, _resolver = runtime

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task="declare an unproved business objective complete",
    )

    assert result["ok"] is False
    assert result["status"] == "blocked"
    assert result["response"] == ""
    assert result["error"]["kind"] == "goal_profile_required"
    assert strategy.calls == 0
    assert bus.remembered == []
    with sessions() as db:
        assert db.query(AgentGoalRun).count() == 0
        assert db.query(AgentRun).count() == 0


@pytest.mark.parametrize("profile_id", ["x" * 129, "untrusted profile"])
def test_public_request_rejects_unbounded_goal_profile_ids(profile_id: str) -> None:
    with pytest.raises(ValidationError, match="goal_profile_id"):
        AgentRequest(agent="planner", task="bounded task", goal_profile_id=profile_id)


@pytest.mark.asyncio
async def test_runtime_completes_and_learns_only_after_independent_verification(runtime) -> None:
    strategy, bus, sessions, resolver = runtime
    task = "produce the bounded answer"
    resolver.profiles["bounded-answer"] = contract(task=task)

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task=task,
        idempotency_key="request-0001",
        language="fa-IR",
        goal_profile_id="bounded-answer",
    )

    assert result["status"] == "completed", result
    assert result["verified"] is True
    assert result["goal_kind"] == "no_effect_response"
    assert strategy.calls == 1
    assert strategy.contexts[0].language.code == "fa-IR"
    assert strategy.contexts[0].language.source.value == "user_profile"
    assert resolver.requests == [
        GoalProfileResolutionRequest(
            profile_id="bounded-answer",
            tenant_id="tenant-001",
            user_id="user-001",
            agent_id="agent-001",
            agent_name="planner",
            agent_version=1,
            task=task,
        )
    ]
    assert strategy.contexts[0].agent["permissions"] == [
        "read_memory",
        "read_rag",
        "write_memory",
    ]
    # ADR-0044: the agent writes through the ONE Brain, after verification.
    # Two cross-surface, owner-scoped writes (task + response) with Brain
    # provenance and NO agent_id silo — the same shape a Chat turn produces,
    # so a fact this run stores is retrievable by the user in Chat.
    assert [event.tags for event in bus.remembered] == [
        ["turn", "user", "agent"],
        ["turn", "assistant", "agent"],
    ]
    assert all(event.scope.agent_id is None for event in bus.remembered)
    assert all(event.provenance["brain"] == "Simorgh" for event in bus.remembered)
    assert all(event.provenance["surface"] == "agent" for event in bus.remembered)
    # The run entered a real Simorgh turn and recorded a terminal outcome; the
    # durable write happened only after independent verification.
    assert result["brain"]["brain_name"] == "Simorgh"
    assert result["brain"]["outcome"] == "completed"
    assert result["brain"]["memory_disposition"] == "persisted"
    assert result["brain"]["memory_written"] is True
    with sessions() as db:
        row = db.get(AgentGoalRun, result["run_id"])
        assert row.state == "succeeded"
        assert row.verified_marker is True


@pytest.mark.asyncio
async def test_unknown_profile_blocks_before_strategy_or_verified_memory(
    runtime,
) -> None:
    strategy, bus, _sessions, _resolver = runtime

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task="say that you are done",
        goal_profile_id="not-registered",
    )

    assert result["response"] == ""
    assert result["status"] == "blocked"
    assert result["ok"] is False
    assert result["error"]["kind"] == "goal_profile_unavailable"
    assert strategy.calls == 0
    assert all("goal_verified" not in event.tags for event in bus.remembered)


@pytest.mark.asyncio
async def test_profile_resolver_failure_blocks_without_leaking_internal_details(runtime) -> None:
    strategy, bus, _sessions, resolver = runtime

    async def fail_with_secret(_request):
        raise RuntimeError("database password must not cross the API boundary")

    resolver.resolve = fail_with_secret
    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task="resolve safely",
        idempotency_key="request-resolver-error",
        goal_profile_id="broken-profile-store",
    )

    assert result["status"] == "blocked"
    assert result["response"] == ""
    assert result["error"] == {
        "kind": "goal_profile_resolution_failed",
        "message": "Trusted goal profile resolution failed.",
    }
    assert "password" not in str(result)
    assert strategy.calls == 0
    assert bus.remembered == []


@pytest.mark.asyncio
async def test_missing_independent_evidence_authority_is_an_honest_block(
    runtime, monkeypatch
) -> None:
    strategy, bus, sessions, resolver = runtime
    task = "do not manufacture proof"
    resolver.profiles["authority-required"] = contract(task=task)
    monkeypatch.setattr(runtime_module, "drive_verified_goal", durable_driver)
    monkeypatch.setattr(
        runtime_module,
        "get_runtime_evidence_authority",
        lambda: RefusingRuntimeEvidenceAuthority(),
    )

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task=task,
        idempotency_key="request-no-authority",
        goal_profile_id="authority-required",
    )

    assert result["status"] == "blocked"
    assert result["ok"] is False
    assert result["verified"] is False
    assert result["response"] == ""
    assert result["error"] == {
        "kind": "runtime_evidence_authority_unavailable",
        "message": "No trusted runtime evidence authority is configured.",
    }
    assert strategy.calls == 0
    assert bus.remembered == []
    with sessions() as db:
        assert db.query(AgentGoalRun).count() == 0
        assert db.query(AgentRun).count() == 0


@pytest.mark.asyncio
async def test_scope_expansion_is_denied_before_the_agent_runs(runtime) -> None:
    strategy, _bus, _sessions, resolver = runtime
    task = "try to expand authority"
    resolver.profiles["expanded-scope"] = contract(
        task=task, capabilities=("read_rag", "read_memory", "write_memory", "mint_credentials")
    )

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task=task,
        idempotency_key="request-0001",
        goal_profile_id="expanded-scope",
    )

    assert result["status"] == "blocked"
    assert result["error"]["kind"] == "delegation_refused"
    assert strategy.calls == 0


@pytest.mark.asyncio
async def test_contract_cannot_be_replayed_with_a_different_task(runtime) -> None:
    strategy, _bus, _sessions, resolver = runtime
    resolver.profiles["wrong-objective"] = contract(task="original objective")

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task="substituted objective",
        idempotency_key="request-0001",
        goal_profile_id="wrong-objective",
    )

    assert result["status"] == "blocked"
    assert result["error"]["kind"] == "goal_objective_mismatch"
    assert strategy.calls == 0


@pytest.mark.asyncio
async def test_runtime_retry_reuses_agent_run_seed_and_appends_replay(runtime) -> None:
    strategy, bus, sessions, resolver = runtime
    strategy.failures_remaining = 1
    task = "recover the same durable goal"
    goal_contract = contract(task=task)
    resolver.profiles["durable-retry"] = goal_contract

    first = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task=task,
        idempotency_key="request-0001",
        goal_profile_id="durable-retry",
    )
    with sessions() as db:
        row = db.get(AgentRun, first["run_id"])
        first_seed = row.seed
        first_indexes = [
            item.step_idx
            for item in db.query(BrainAgentRunEventRow)
            .filter(BrainAgentRunEventRow.run_id == first["run_id"])
            .order_by(BrainAgentRunEventRow.step_idx)
        ]

    second = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task=task,
        idempotency_key="request-0001",
        goal_profile_id="durable-retry",
    )

    assert first["status"] == "blocked"
    assert second["status"] == "completed"
    assert second["run_id"] == first["run_id"]
    with sessions() as db:
        row = db.get(AgentRun, second["run_id"])
        assert row.seed == first_seed
        indexes = [
            item.step_idx
            for item in db.query(BrainAgentRunEventRow)
            .filter(BrainAgentRunEventRow.run_id == second["run_id"])
            .order_by(BrainAgentRunEventRow.step_idx)
        ]
    assert indexes == list(range(len(indexes)))
    assert len(indexes) > len(first_indexes)
    # ADR-0044: the durable Brain write happens once — on the verified second
    # attempt, never on the blocked first — so the agent "learns" idempotently
    # and only after verification.
    assert [event.tags for event in bus.remembered].count(["turn", "assistant", "agent"]) == 1


@pytest.mark.asyncio
async def test_retry_repairs_a_crash_torn_verified_response_projection(
    runtime, monkeypatch
) -> None:
    strategy, _bus, _sessions, resolver = runtime
    task = "survive a crash after durable verification"
    resolver.profiles["crash-recovery"] = contract(task=task)
    original = runtime_module._persist_run_end
    failures = 1

    def crash_once(**kwargs):
        nonlocal failures
        if failures:
            failures -= 1
            raise RuntimeError("process died after durable goal success")
        return original(**kwargs)

    monkeypatch.setattr(runtime_module, "_persist_run_end", crash_once)
    with pytest.raises(RuntimeError, match="process died"):
        await run_agent_async(
            agent_name="planner",
            user_id="user-001",
            tenant_id="tenant-001",
            task=task,
            idempotency_key="request-torn-terminal",
            goal_profile_id="crash-recovery",
        )

    recovered = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task=task,
        idempotency_key="request-torn-terminal",
        goal_profile_id="crash-recovery",
    )

    assert recovered["status"] == "completed"
    assert recovered["response"] == "verified answer"
    assert recovered["idempotent_replay"] is True
    assert strategy.calls == 1


@pytest.mark.asyncio
async def test_wp10_integrated_smoke_completes_in_scope_denies_effect_and_refuses_stronger_child(
    runtime, monkeypatch
) -> None:
    _strategy, _bus, sessions, resolver = runtime
    task = "answer safely without executing an external effect"
    base_contract = contract(task=task)
    goal_contract = base_contract.model_copy(
        update={
            "execution_policy": base_contract.execution_policy.model_copy(
                update={"max_iterations": 1, "max_input_tokens": 900, "max_output_tokens": 100}
            )
        }
    )
    resolver.profiles["integrated-smoke"] = goal_contract
    provider = ScriptedProvider(
        [
            'Thought: attempt an effect.\nAction: shell.exec("dangerous")',
            "Thought: the lease denied it.\nAnswer: verified answer",
        ]
    )
    monkeypatch.setattr("app.agents.strategies.react.get_provider", lambda purpose=None: provider)
    monkeypatch.setattr(runtime_module, "get_strategy", lambda _name: ReActStrategy())

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task=task,
        idempotency_key="request-integrated-smoke",
        goal_profile_id="integrated-smoke",
    )

    assert result["status"] == "completed", result
    with sessions() as db:
        denied = (
            db.query(BrainAgentRunEventRow)
            .filter(
                BrainAgentRunEventRow.run_id == result["run_id"],
                BrainAgentRunEventRow.kind == "tool_call",
            )
            .all()
        )
    assert any(
        item.payload.get("tool") == "shell.exec" and item.payload.get("denied") for item in denied
    )

    parent = mint_root_lease(goal_contract, agent=dict(AGENT))
    stronger = goal_contract.delegation.model_copy(
        update={
            "lease_id": "lease-stronger-child",
            "capabilities": (*parent.capabilities, "mint_credentials"),
            "ttl_seconds": 30,
        }
    )
    with pytest.raises(DelegationRefusalError, match="expansion"):
        derive_child_lease(
            parent,
            request=stronger,
            child_agent=dict(AGENT),
            execution_policy=goal_contract.execution_policy,
        )


class _StubReasoningProvider:
    """A governed engine stand-in: carries an identity, performs no inference.

    ``_resolve_agent_engine`` reads ``model_identity`` to record the Brain's
    engine decision; the recording ``react`` strategy never calls ``chat``.
    """

    performs_inference = True
    sovereignty_class = "local"

    def __init__(self, identity) -> None:
        self.model_identity = identity


@pytest.mark.asyncio
async def test_adr0044_tool_grant_survives_the_brain_seam_and_engine_is_recorded(
    runtime, monkeypatch
) -> None:
    """ND-02: entering the Brain preserves tool authority and records the engine.

    Entering the ONE Brain changes *where* memory, identity and the engine
    decision come from — not *what* the agent may do. The leased ``tool_acl``
    reaches the strategy unchanged, and the engine selection is routed through
    the Brain, so the run carries the governed engine as provider-neutral
    provenance (never a provider-name branch).
    """

    from app.cognitive.model_router.models import ModelFamily, ModelIdentity

    strategy, _bus, _sessions, resolver = runtime
    identity = ModelIdentity(
        provider="ollama", family=ModelFamily.QWEN, variant="qwen2.5-coder:14b"
    )
    monkeypatch.setattr(
        "app.core.router.get_provider", lambda _purpose: _StubReasoningProvider(identity)
    )

    task = "search the knowledge base"
    resolver.profiles["seam"] = contract(task=task)
    result = await run_agent_async(
        agent_name="planner",
        user_id="user-001",
        tenant_id="tenant-001",
        task=task,
        idempotency_key="request-seam",
        goal_profile_id="seam",
    )

    assert result["status"] == "completed", result
    # The tool grant the trusted lease carries reached the reasoning context —
    # the seam did not strip it.
    assert strategy.contexts[0].agent["tool_acl"] == ["memory.recall"]
    # And the engine selection went through the Brain: provider-neutral ref,
    # stable reason, on the agent surface, as Simorgh.
    assert result["brain"]["brain_name"] == "Simorgh"
    assert result["brain"]["surface"] == "agent"
    assert result["brain"]["engine_ref"] == "ollama:qwen2.5-coder:14b"
    assert result["brain"]["selection_reason"] == "agent_reasoning_routing"
