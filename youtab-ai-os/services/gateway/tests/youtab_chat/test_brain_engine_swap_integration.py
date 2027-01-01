"""An executed Engine swap through the canonical chat route (ADR-0038 §3, §4).

What this is, stated precisely so nobody has to guess: an **in-process
multi-adapter integration test**. Both adapters are deterministic test
executors written for this file. Neither is a real cloud API and neither is a
running local runtime — no network call leaves the process. What is real is
everything between the HTTP request and the adapter: the canonical route, the
Brain, the memory link, the context assembly, the executor contract and the
SSE wire.

That distinction matters because the sibling suite
``tests/brain/test_engine_replacement_invariants.py`` proves *contract*
invariants by constructing two ``ModelIdentity`` values and driving the turn
directly. Useful, but it never executes an engine, so on its own it cannot
show that recalled memory reaches a second adapter's actual inference request.
This file closes that gap: the assertion inspects what the second executor
**received**.

The chain under test::

    POST /v1/youtab_chat/threads/{id}/messages
      → post_chat_message  (opens the cognitive turn)
      → SimorghBrain.prepare  (recall before inference)
      → with_recalled_memory  (recall becomes an engine-visible message)
      → ExecutionRequest      (provider-neutral)
      → executor A or B       (records what it was handed)
      → BrainTurn.complete    (memory written with Brain + Engine provenance)
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import pytest
from app.brain.journal import BrainJournal
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.cognitive.model_router.models import (
    ModelFamily,
    ModelIdentity,
    RoutingDecision,
    SovereigntyClass,
)
from app.db.brain_models import BrainRun, BrainTraceEventRow
from app.youtab_chat.executors.protocol import ExecutionRequest, ExecutionResult, TokenFrame
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ENGINE_A = ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen2.5-coder:14b")
ENGINE_B = ModelIdentity(provider="vllm", family=ModelFamily.LLAMA, variant="llama3_70b")


# ---------------------------------------------------------------------------
# Two deterministic adapters that record what they were handed.
# ---------------------------------------------------------------------------


class RecordingExecutor:
    """A test adapter that answers deterministically and keeps the request.

    Deliberately not a subclass of any production executor: a refactor of the
    real classes must not silently change what this proves. The reply text
    embeds the adapter's name so the SSE body identifies which engine served
    the turn without the test having to trust the routing decision it asserted.
    """

    def __init__(self, name: str, reply: str) -> None:
        self.name = name
        self.reply = reply
        self.received: list[ExecutionRequest] = []

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        self.received.append(request)
        return ExecutionResult(
            content=self.reply,
            model_identity=request.model_identity,
            finish_reason="stop",
        )

    async def stream(self, request: ExecutionRequest) -> AsyncIterator[TokenFrame]:
        self.received.append(request)
        for word in self.reply.split(" "):
            yield TokenFrame(delta=word + " ", done=False)
        yield TokenFrame(delta="", done=True, finish_reason="stop")

    # -- assertions helpers -------------------------------------------------

    def prompt_text(self) -> str:
        """Everything this adapter was actually asked to reason over."""

        assert self.received, f"{self.name} was never invoked"
        return "\n".join(m.content or "" for m in self.received[-1].messages)


# ---------------------------------------------------------------------------
# A memory substrate with continuity between turns.
# ---------------------------------------------------------------------------


@dataclass
class _Kind:
    value: str


@dataclass
class _Hit:
    id: object
    kind: _Kind
    content: str
    score: float
    importance: float


@dataclass
class _Recall:
    hits: list[_Hit]


@dataclass
class ContinuityBus:
    """Returns everything previously written for the same tenant and user.

    Retrieval quality is CP-02/CP-03's subject; what this has to model is the
    one property CP-01 claims — that a memory written while Engine A served a
    turn is retrievable when Engine B serves the next one.
    """

    written: list = field(default_factory=list)
    recall_calls: list = field(default_factory=list)

    async def recall(self, query):
        self.recall_calls.append(query)
        import uuid as _uuid

        hits = [
            _Hit(
                id=_uuid.uuid4(),
                kind=_Kind("episodic"),
                content=event.content,
                score=0.9,
                importance=0.5,
            )
            for event in self.written
            if event.scope.tenant_id == query.scope.tenant_id
            and event.scope.user_id == query.scope.user_id
        ]
        return _Recall(hits=hits[: query.limit])

    async def remember(self, event):
        self.written.append(event)


# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


@pytest.fixture()
def swap_bus() -> ContinuityBus:
    return ContinuityBus()


@pytest.fixture()
def swap_brain(monkeypatch, swap_bus):
    """A Brain with a real journal database and a continuity memory.

    Injected by patching the endpoint's ``get_brain`` rather than the module
    singleton, so the route under test resolves this instance while nothing
    else in the process is affected.
    """

    # StaticPool + check_same_thread=False, for the reason app/db/database.py
    # documents: TestClient dispatches the request to a worker thread, and a
    # plain in-memory SQLite gives each thread its own private database — the
    # tables created here would be invisible to the handler, which surfaces as
    # "no such table: brain_run" from inside the journal.
    engine = create_engine(
        "sqlite://",
        future=True,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    BrainRun.__table__.create(engine)
    BrainTraceEventRow.__table__.create(engine)
    session_factory = sessionmaker(bind=engine, future=True)

    brain = SimorghBrain(
        memory=BrainMemory(bus=swap_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=session_factory),
    )
    monkeypatch.setattr("app.youtab_chat.endpoint.get_brain", lambda: brain)
    brain.session_factory = session_factory  # for row assertions
    return brain


@pytest.fixture()
def engine_a() -> RecordingExecutor:
    return RecordingExecutor("engine_a", "Engine A says the window is Sunday 02:00 UTC")


@pytest.fixture()
def engine_b() -> RecordingExecutor:
    return RecordingExecutor("engine_b", "Engine B confirms the plan")


@pytest.fixture()
def swap_wiring(monkeypatch, engine_a, engine_b, ct_local_runtime_up, ct_test_user_dict):
    """Route the canonical path through whichever adapter the test selects.

    The selector's identity is mutable so one test can serve turn 1 from A and
    turn 2 from B without rebuilding the application.
    """

    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver, get_model_selector

    state = {"identity": ENGINE_A}
    by_provider = {"ollama": engine_a, "vllm": engine_b}

    class _Selector:
        def select(self, ctx):
            identity = state["identity"]
            return RoutingDecision(
                tenant_id=ct_test_user_dict["tenant_id"],
                provider=identity.provider,
                model_identity=identity,
                sovereignty_class=SovereigntyClass.LOCAL,
                decision_reason="engine_swap_integration",
            )

    def _selector_factory():
        return _Selector()

    def _resolver_factory():
        def _resolver(model_identity):
            return by_provider[model_identity.provider]

        return _resolver

    app.dependency_overrides[get_model_selector] = _selector_factory
    app.dependency_overrides[get_executor_resolver] = _resolver_factory
    try:
        yield state
    finally:
        app.dependency_overrides.pop(get_model_selector, None)
        app.dependency_overrides.pop(get_executor_resolver, None)


def _post(client, content: str, thread: str = "swap_thread"):
    return client.post(
        f"/v1/youtab_chat/threads/{thread}/messages",
        json={"schema_version": "1.0", "content": content, "files": []},
    )


def _sse_text(response) -> str:
    out = []
    for line in response.text.splitlines():
        if line.startswith("data: "):
            with contextlib.suppress(json.JSONDecodeError):
                out.append(json.loads(line[6:]).get("delta", ""))
    return "".join(out)


# ---------------------------------------------------------------------------
# The executed swap.
# ---------------------------------------------------------------------------


def test_engine_a_actually_executes_through_the_canonical_route(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    swap_wiring,
    swap_brain,
    engine_a,
):
    response = _post(ct_test_client, "when is the migration window?")

    assert response.status_code == 200
    assert engine_a.received, "engine A must have been invoked through the gateway"
    assert "Engine A says" in _sse_text(response)


def test_a_completed_turn_writes_memory_with_brain_and_engine_provenance(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    swap_wiring,
    swap_brain,
    swap_bus,
):
    _post(ct_test_client, "when is the migration window?")

    assert swap_bus.written, "a completed turn must write memory"
    provenance = swap_bus.written[-1].provenance
    assert provenance["brain"] == "Simorgh"
    assert provenance["engine_ref"] == "ollama:qwen2.5-coder:14b"
    assert provenance["brain_run_id"]


def test_engine_b_receives_the_memory_engine_a_wrote(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    swap_wiring,
    swap_brain,
    engine_a,
    engine_b,
):
    """The claim CP-01 exists to support, asserted on the second adapter's input.

    Checking ``BrainContext`` would only show that Simorgh recalled something.
    This inspects the ``ExecutionRequest`` engine B was handed, which is the
    only place that proves the recalled text survived context assembly, the
    provider-neutral projection and the token budgeter.
    """

    _post(ct_test_client, "when is the migration window?")
    assert engine_a.received, "turn 1 must have been served by engine A"

    swap_wiring["identity"] = ENGINE_B
    _post(ct_test_client, "remind me about the window")

    assert engine_b.received, "turn 2 must have been served by engine B"
    prompt = engine_b.prompt_text()
    assert (
        "Engine A says the window is Sunday 02:00 UTC" in prompt
    ), "what engine A produced must reach engine B's actual inference request"
    assert (
        "when is the migration window?" in prompt
    ), "the user's earlier question must survive the engine swap too"


def test_identity_and_namespace_are_unchanged_across_the_swap(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    swap_wiring,
    swap_brain,
    swap_bus,
):
    _post(ct_test_client, "first turn")
    swap_wiring["identity"] = ENGINE_B
    _post(ct_test_client, "second turn")

    with swap_brain.session_factory() as db:
        runs = db.query(BrainRun).order_by(BrainRun.started_at.asc()).all()

    assert len(runs) == 2
    assert {r.brain_name for r in runs} == {"Simorgh"}
    assert {r.identity_revision for r in runs} == {1}
    # The namespace is the continuity key. It must not move when the engine does.
    assert {(r.tenant_id, r.user_id, r.surface) for r in runs} == {
        (runs[0].tenant_id, runs[0].user_id, "chat")
    }
    # ...while provenance records the change.
    assert runs[0].engine_ref == "ollama:qwen2.5-coder:14b"
    assert runs[1].engine_ref == "vllm:llama3_70b"


def test_recall_scope_is_identical_across_the_swap(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    swap_wiring,
    swap_brain,
    swap_bus,
):
    _post(ct_test_client, "first turn")
    swap_wiring["identity"] = ENGINE_B
    _post(ct_test_client, "second turn")

    scopes = [q.scope for q in swap_bus.recall_calls]
    assert len(scopes) == 2
    assert scopes[0] == scopes[1]
    assert all(s.agent_id is None for s in scopes)


def test_no_provider_shape_crosses_the_brain_boundary(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    swap_wiring,
    swap_brain,
    swap_bus,
):
    """A provider name may appear as provenance, never inside a memory scope.

    An engine identity in the continuity key is the mechanism by which a swap
    would silently partition a conversation, so it is asserted on the written
    events rather than assumed from the design.
    """

    _post(ct_test_client, "first turn")
    swap_wiring["identity"] = ENGINE_B
    _post(ct_test_client, "second turn")

    for event in swap_bus.written:
        scope_text = str(event.scope.model_dump())
        assert "ollama" not in scope_text
        assert "vllm" not in scope_text
        assert "llama3_70b" not in scope_text


def test_both_turns_close_with_a_terminal_outcome(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    swap_wiring,
    swap_brain,
):
    _post(ct_test_client, "first turn")
    swap_wiring["identity"] = ENGINE_B
    _post(ct_test_client, "second turn")

    with swap_brain.session_factory() as db:
        runs = db.query(BrainRun).all()

    assert len(runs) == 2
    for run in runs:
        assert run.outcome == "completed"
        assert run.finished_at is not None


def test_streaming_and_non_streaming_normalize_to_the_same_content(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    swap_wiring,
    swap_brain,
    engine_a,
):
    """Both executor entry points produce the same normalized text.

    The route streams; ``EngineGateway.execute`` does not. If the two
    disagreed, "provider-neutral" would hold only for whichever path a given
    surface happened to use.
    """

    import asyncio

    from app.brain.engine_gateway import EngineGateway

    response = _post(ct_test_client, "first turn")
    streamed = _sse_text(response).strip()

    gateway = EngineGateway(lambda identity: engine_a)
    request = gateway.build_request(
        identity=ENGINE_A,
        messages=engine_a.received[-1].messages,
    )
    executed = asyncio.run(gateway.execute(identity=ENGINE_A, request=request)).strip()

    assert streamed == executed == engine_a.reply
