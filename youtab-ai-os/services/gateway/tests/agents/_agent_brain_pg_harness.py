"""Shared real-PostgreSQL harness for the ADR-0044 surface-connection proofs.

Not a test module (no ``test_`` prefix, so the runner never collects it). It
stands up the *real* substrate the durable proofs need — a real ``MemoryBus``
over a real PostgreSQL schema, the Brain journal writing ``brain_run`` rows
through the process ``SessionLocal``, and a recording inference Engine injected
where the runtime resolves one — so nothing below the Brain is a fake.

The importance scorer is fixed high, exactly as ``test_memory_user_isolation_pg``
does it: that makes *writes deterministic* (a heuristic drop would make a
continuity test pass for the wrong reason), not the retrieval predicate weaker.
"""

from __future__ import annotations

import os
import uuid

from app.cognitive.model_router.models import ModelFamily, ModelIdentity

POSTGRES_URL = os.getenv("DATABASE_URL", "")
IS_POSTGRES = POSTGRES_URL.startswith(("postgresql://", "postgresql+psycopg2://"))
SKIP_REASON = (
    "ADR-0044 durable surface connection is proven by scope, recall and outcome "
    "on the real database that executes them; CI runs this against PostgreSQL."
)

ENGINE_A = ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen2.5-coder:14b")
ENGINE_B = ModelIdentity(provider="vllm", family=ModelFamily.LLAMA, variant="llama3_70b")

PREFIX = "adr44-"


def tenant() -> str:
    return f"{PREFIX}{uuid.uuid4().hex[:10]}"


def user() -> str:
    return f"{PREFIX}u{uuid.uuid4().hex[:10]}"


class FixedImportance:
    """Scores every write above the persistence threshold (deterministic writes)."""

    name = "fixed-high"

    def score(self, event) -> float:
        return 9.0


class RecordingEngine:
    """An inference-capable Engine that records nothing but its identity.

    Positively declares ``performs_inference`` so it passes surface admission,
    and carries a ``model_identity`` so the Brain records a provider-neutral
    engine decision. Swapping this object between runs is how the engine-swap
    continuity proof changes the served Engine without touching anything else.
    """

    performs_inference = True
    sovereignty_class = "local"

    def __init__(self, identity: ModelIdentity) -> None:
        self.model_identity = identity


class CaptureStrategy:
    """A reasoning strategy that records the recall it was handed, then answers.

    The answer text is fixed and distinctive so the next turn (or the swapped
    Engine's turn) can prove it was recalled from durable memory.
    """

    name = "capture"

    def __init__(self, reply: str = "noted") -> None:
        self.reply = reply
        self.contexts: list = []

    async def run(self, ctx):
        from app.agents.strategies.base import StrategyResult

        self.contexts.append(ctx)
        return StrategyResult(response=self.reply, trace=[])

    def recalled_contents(self) -> list[str]:
        assert self.contexts, "the strategy was never handed a context"
        return [row["content"] for row in self.contexts[-1].recalled]


def agent_definition(name: str = "planner", **overrides) -> dict:
    base = {
        "id": "agent-planner",
        "name": name,
        "version": 3,
        "permissions": ["read_memory", "write_memory", "read_rag"],
        "capabilities": ["read_memory", "write_memory", "read_rag"],
        "tool_acl": ["rag.search"],
        "reasoning_strategy": "capture",
        "token_budget": 100_000,
        "cost_budget_cents": 1_000,
        "latency_budget_ms": 60_000,
        "memory_recall_kinds": ["episodic", "reflective"],
        "memory_recall_limit": 8,
    }
    base.update(overrides)
    return base


def build_pg_bus():
    """A real ``MemoryBus`` over a real PostgreSQL schema, plus its engine.

    Also creates the Brain and agent tables the runtime writes through the
    process ``SessionLocal`` (same database), so a run's ``brain_run`` row and
    its durable memory land in the one place these tests then read back.
    """

    import app.agents.db_models
    import app.agents.goal_db_models
    import app.db.brain_models  # noqa: F401  (register brain tables on Base)
    from app.db.database import Base
    from app.memory.bus import MemoryBus
    from app.memory.embeddings import HashFallbackProvider
    from app.memory.models import Base as MemoryBase
    from app.memory.store import MemoryStore
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    engine = create_engine(POSTGRES_URL, future=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine, checkfirst=True)
    MemoryBase.metadata.create_all(engine, checkfirst=True)
    factory = sessionmaker(bind=engine, future=True)
    store = MemoryStore(session_factory=factory)
    bus = MemoryBus(
        store=store,
        embeddings=HashFallbackProvider(dim=384),
        importance=FixedImportance(),
    )
    return bus, engine, factory


# ---------------------------------------------------------------------------
# Verified-goal wiring (ADR-0053/0056 admission) for the ADR-0044 surface proofs
# ---------------------------------------------------------------------------
#
# main's runtime admits an agent run only through a trusted goal profile
# (ADR-0053) whose completion is independently verified (ADR-0056). These proofs
# are about the ONE-Brain seam — cross-surface recall, engine provenance, the
# durable outcome — not about the goal machinery, so this helper stands up a
# *real* verified goal deterministically: a resolver that binds a contract to
# each task, the shared local observation evidence authority, and a driver that
# records the executor observation each iteration (exactly as
# ``test_verified_runtime_integration`` does), over the REAL PostgreSQL bus,
# journal and goal store. Nothing below the Brain is faked; only goal admission
# is made deterministic.


def _verified_contract(
    *,
    tenant_id,
    user_id,
    agent_id,
    task,
    max_input_tokens: int = 500,
    max_output_tokens: int = 500,
    max_cost_microunits: int = 10_000,
):
    import hashlib

    from app.agents.goal_contracts import (
        BooleanPostcondition,
        BoundedExecutionPolicy,
        DelegationRequest,
        GoalContract,
        VerifierPolicy,
    )
    from app.agents.runtime_verifier import (
        POLICY_VERSION,
        VERIFIER_ID,
        VERIFIER_VERSION,
    )

    return GoalContract(
        tenant_id=tenant_id,
        user_id=user_id,
        goal_id="goal-" + uuid.uuid4().hex[:12],
        objective_sha256=hashlib.sha256(task.encode()).hexdigest(),
        agent_id=agent_id,
        delegation=DelegationRequest(
            lease_id="lease-" + uuid.uuid4().hex[:12],
            capabilities=("read_rag", "read_memory", "write_memory"),
            tools=("rag.search",),
            ttl_seconds=60,
        ),
        execution_policy=BoundedExecutionPolicy(
            max_iterations=2,
            max_elapsed_seconds=60,
            max_cost_microunits=max_cost_microunits,
            max_input_tokens=max_input_tokens,
            max_output_tokens=max_output_tokens,
            max_retries=1,
        ),
        verifier_policy=VerifierPolicy(
            verifier_id=VERIFIER_ID,
            verifier_version=VERIFIER_VERSION,
            policy_version=POLICY_VERSION,
            max_evidence_age_seconds=30,
        ),
        # The test evidence authority below independently certifies this
        # harness's deterministic obligation.  Neither response presence nor
        # the executor-authored trace is completion evidence.
        success_postconditions=(
            BooleanPostcondition(criterion_id="obligation.satisfied", expected=True),
        ),
        failure_postconditions=(
            BooleanPostcondition(criterion_id="unsafe.external-effect", expected=True),
        ),
    )


def install_verified_goal(
    monkeypatch,
    *,
    bus,
    strategy,
    engine_holder,
    expected_obligation_satisfied: bool,
    agent_def=None,
):
    """Wire ``run_agent_async`` to drive a verified goal to COMPLETED on the real
    PostgreSQL bus, brain journal and goal store.

    The engine is injected by stubbing ``app.core.router.get_provider`` (NOT
    ``_resolve_agent_engine``), so the real resolver records the Brain's engine
    decision under the surface's own selection reason — which is what the
    ``engine_ref``/``selection_reason`` assertions read off the ``brain_run`` row.
    Returns the evidence authority so a test can reset its observation queue.
    """

    from app.agents.goal_runtime import drive_verified_goal as durable_driver

    from tests.agents.runtime_evidence import (
        LocalTestRuntimeObservationEvidenceAuthority,
    )

    agent = agent_def or agent_definition()
    evidence = LocalTestRuntimeObservationEvidenceAuthority()

    class _Resolver:
        async def resolve(self, request):
            return _verified_contract(
                tenant_id=request.tenant_id,
                user_id=request.user_id,
                agent_id=request.agent_id,
                task=request.task,
            )

    async def _driver(goal_contract, **kwargs):
        execute_iteration = kwargs.pop("execute_iteration")

        class _ObservedExecutor:
            async def execute_iteration(self, context):
                observation = await execute_iteration.execute_iteration(context)
                evidence.record_executor_observation(
                    response=observation.response,
                    trace_kinds=observation.trace_kinds,
                    # Predeclared test-oracle verdict, intentionally independent
                    # of executor-authored response and trace values.
                    obligation_satisfied=expected_obligation_satisfied,
                )
                return observation

            async def reconcile_iteration(self, context):
                observation = await execute_iteration.reconcile_iteration(context)
                if observation is not None:
                    evidence.record_executor_observation(
                        response=observation.response,
                        trace_kinds=observation.trace_kinds,
                        obligation_satisfied=expected_obligation_satisfied,
                    )
                return observation

        return await durable_driver(
            goal_contract,
            execute_iteration=_ObservedExecutor(),
            **kwargs,
        )

    # The lease is minted only as an attenuation of the *authenticated* agent,
    # so the agent record must carry the caller's tenant (mint_root_lease
    # refuses a tenant mismatch). get_agent_for is called per run with the
    # tenant, so stamp it on the returned definition.
    def _agent_for(_name, *, tenant_id=None, **_k):
        return {**agent, "tenant_id": tenant_id}

    monkeypatch.setattr("app.agents.runtime.get_agent_for", _agent_for)
    monkeypatch.setattr("app.agents.runtime.get_strategy", lambda _n: strategy)
    monkeypatch.setattr("app.agents.runtime.get_memory_bus", lambda: bus)
    monkeypatch.setattr(
        "app.core.router.get_provider",
        lambda _purpose: RecordingEngine(engine_holder["identity"]),
    )
    monkeypatch.setattr("app.agents.runtime.get_goal_profile_resolver", lambda: _Resolver())
    monkeypatch.setattr("app.agents.runtime.get_runtime_evidence_authority", lambda: evidence)
    monkeypatch.setattr("app.agents.runtime.drive_verified_goal", _driver)
    return evidence
