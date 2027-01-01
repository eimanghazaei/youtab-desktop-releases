"""One reserve, executor call, ledger row, and settlement per governed turn."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.engine_registry.registry import RegistryContractError
from app.usage.contracts import UsageRefused, UsageRefusalCode
from app.youtab_chat import governed_execution as governed
from app.youtab_chat.executors.protocol import ExecutionResult, JsonObjectFormat, TokenFrame
from app.youtab_chat.orm import YoutabChatEngineCall
from app.youtab_chat.repositories.engine_calls import record_engine_call
from app.youtab_chat.schemas import ChatMessageOut
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session


def _identity() -> ModelIdentity:
    return ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen2.5-coder:14b")


def _messages() -> list[ChatMessageOut]:
    return [ChatMessageOut(id="m1", thread_id="thread-1", sequence=0, role="user", content="hi")]


def test_unmapped_engine_is_not_dispatched(monkeypatch):
    monkeypatch.setattr(governed, "profile_id_for_engine", lambda _: None)
    with pytest.raises(UsageRefused) as err:
        governed.GovernedExecution.prepare(
            executor=object(), model_identity=_identity(), messages=_messages(),
            tenant_id="tenant", actor_user_id="user", thread_id=None,
            session_factory=lambda: pytest.fail("unmapped engine reached reservation"),
        )
    assert err.value.code == UsageRefusalCode.GOVERNANCE_UNAVAILABLE


def test_structured_capability_refusal_precedes_quota_reservation(monkeypatch):
    engine = SimpleNamespace(capabilities=SimpleNamespace(structured_output=False))
    monkeypatch.setattr(governed, "get_engine_registry", lambda: SimpleNamespace(engine_for=lambda *a: engine))
    reserved = []
    monkeypatch.setattr(governed, "reserve_turn", lambda *a, **k: reserved.append(k))
    with pytest.raises(ValueError, match="structured output"):
        governed.GovernedExecution.prepare(executor=object(), model_identity=_identity(),
            messages=_messages(), tenant_id="tenant", actor_user_id="user", thread_id=None,
            session_factory=lambda: None, response_format=JsonObjectFormat(type="json_object"))
    assert reserved == []


def _prepare(monkeypatch, executor, events: list[str]):
    monkeypatch.setattr(governed, "engine_id_for_identity", lambda *_: "ollama.engine")
    monkeypatch.setattr(governed, "profile_id_for_engine", lambda *_: "eco.v01")
    monkeypatch.setattr(governed, "active_context_tokens_for", lambda *a, **k: None)
    monkeypatch.setattr(governed, "identity_is_local_runtime", lambda *_: False)
    monkeypatch.setattr(
        governed,
        "reserve_turn",
        lambda *a, **k: (events.append("reserve"), SimpleNamespace(reservation_id="res-1"))[1],
    )
    monkeypatch.setattr(governed, "record_engine_call", lambda *a, **k: events.append("ledger"))
    monkeypatch.setattr(governed, "settle_turn", lambda *a, **k: events.append("settle"))
    monkeypatch.setattr(governed, "record_llm_turn", lambda **k: events.append("metric"))
    return governed.GovernedExecution.prepare(
        executor=executor,
        model_identity=_identity(),
        messages=_messages(),
        tenant_id="tenant-1",
        actor_user_id="user-1",
        thread_id=None,
        session_factory=lambda: None,
    )


@pytest.mark.asyncio
async def test_nonstream_reserve_dispatch_and_finish_once(monkeypatch):
    events: list[str] = []

    class Executor:
        async def execute(self, request):
            events.append("execute")
            request.usage.record_provider_usage(
                {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
            )
            return ExecutionResult(
                content="answer", model_identity=request.model_identity, finish_reason="stop"
            )

    call = _prepare(monkeypatch, Executor(), events)
    assert events == ["reserve"]
    result = await call.execute()
    assert result.content == "answer"
    call.finish(outcome="answered", output_text=result.content, completed=True)
    call.finish(outcome="answered", output_text=result.content, completed=True)
    assert events == ["reserve", "execute", "ledger", "metric", "settle"]
    assert call.usage.reported is True


def test_pre_send_release_never_records_or_settles_model_usage(monkeypatch):
    events: list[str] = []
    call = _prepare(monkeypatch, SimpleNamespace(), events)
    class Db:
        def commit(self):
            events.append("commit")
        def close(self):
            events.append("close")
    call.session_factory = Db
    monkeypatch.setattr(governed, "release_reservation",
                        lambda *a, **k: events.append("release"))
    call.release_before_send(reason="authority_revoked")
    call.finish(outcome="refused", output_text="")
    assert events == ["reserve", "release", "commit", "close"]
    assert call.usage.reported is False
    assert call.usage.estimated is False


def test_refused_model_proposal_retains_reported_spend_without_task_success():
    engine = create_engine("sqlite://")
    YoutabChatEngineCall.__table__.create(engine)
    record_engine_call(
        lambda: Session(engine), tenant_id="tenant-1", thread_id="thread-1",
        actor_user_id="user-1", engine_provider="ollama", engine_model="brain",
        branded_tier=None, outcome="refused", prompt_tokens=1128,
        completion_tokens=48, tokens_reported=True,
        failure_kind="tool_proposal_unverified",
    )
    with Session(engine) as db:
        rows = db.scalars(select(YoutabChatEngineCall)).all()
    assert len(rows) == 1
    assert (rows[0].outcome, rows[0].tokens_reported, rows[0].completion_tokens) == (
        "refused", 1, 48,
    )


@pytest.mark.asyncio
async def test_stream_failure_still_settles_once(monkeypatch):
    events: list[str] = []

    class Executor:
        async def stream(self, request):
            events.append("stream")
            yield TokenFrame(delta="partial")
            raise RuntimeError("provider stopped")

    call = _prepare(monkeypatch, Executor(), events)
    with pytest.raises(RuntimeError):
        async for _ in call.stream():
            pass
    call.finish(outcome="failed", output_text="partial", failure_kind="transport_error")
    call.finish(outcome="failed", output_text="partial", failure_kind="transport_error")
    assert events == ["reserve", "stream", "ledger", "settle"]
    assert call.usage.reported is False
    assert call.usage.estimated is True


def test_unsupported_tool_engine_fails_before_reservation(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(
        governed,
        "get_engine_registry",
        lambda: SimpleNamespace(
            engine_for=lambda *a: SimpleNamespace(
                capabilities=SimpleNamespace(tool_calling=False, semantic_streaming=True)
            )
        ),
    )
    monkeypatch.setattr(governed, "reserve_turn", lambda *a, **k: events.append("reserve"))
    tool = governed.ToolDefinition(function={"name": "lookup", "parameters": {"type": "object"}})
    with pytest.raises(ValueError, match="tool-call proposals"):
        governed.GovernedExecution.prepare(
            executor=SimpleNamespace(),
            model_identity=_identity(),
            messages=_messages(),
            tools=[tool],
            tenant_id="tenant-1",
            actor_user_id="user-1",
            thread_id=None,
            session_factory=lambda: None,
        )
    assert events == []


def test_unsupported_stream_engine_fails_before_reservation(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(
        governed,
        "get_engine_registry",
        lambda: SimpleNamespace(
            engine_for=lambda *a: SimpleNamespace(
                capabilities=SimpleNamespace(tool_calling=True, semantic_streaming=False)
            )
        ),
    )
    monkeypatch.setattr(governed, "reserve_turn", lambda *a, **k: events.append("reserve"))
    with pytest.raises(ValueError, match="cannot stream"):
        governed.GovernedExecution.prepare(
            executor=SimpleNamespace(),
            model_identity=_identity(),
            messages=_messages(),
            require_stream_capability=True,
            tenant_id="tenant-1",
            actor_user_id="user-1",
            thread_id=None,
            session_factory=lambda: None,
        )
    assert events == []


def test_unknown_tool_engine_fails_closed_before_reservation(monkeypatch):
    events: list[str] = []

    def missing(*_):
        raise RegistryContractError("unknown Engine pair")

    monkeypatch.setattr(
        governed,
        "get_engine_registry",
        lambda: SimpleNamespace(engine_for=missing),
    )
    monkeypatch.setattr(governed, "reserve_turn", lambda *a, **k: events.append("reserve"))
    tool = governed.ToolDefinition(function={"name": "lookup", "parameters": {"type": "object"}})
    with pytest.raises(RegistryContractError):
        governed.GovernedExecution.prepare(
            executor=SimpleNamespace(),
            model_identity=_identity(),
            messages=_messages(),
            tools=[tool],
            tenant_id="tenant-1",
            actor_user_id="user-1",
            thread_id=None,
            session_factory=lambda: None,
        )
    assert events == []


def test_invalid_request_releases_reserved_slot(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(governed, "engine_id_for_identity", lambda *_: "ollama.engine")
    monkeypatch.setattr(governed, "profile_id_for_engine", lambda *_: "eco.v01")
    monkeypatch.setattr(governed, "active_context_tokens_for", lambda *a, **k: None)
    monkeypatch.setattr(
        governed,
        "reserve_turn",
        lambda *a, **k: (events.append("reserve"), SimpleNamespace(reservation_id="res-1"))[1],
    )
    monkeypatch.setattr(governed, "release_reservation", lambda *a, **k: events.append("release"))

    class Session:
        def commit(self):
            events.append("commit")

        def rollback(self):
            events.append("rollback")

        def close(self):
            events.append("close")

    with pytest.raises(ValueError):
        governed.GovernedExecution.prepare(
            executor=SimpleNamespace(),
            model_identity=_identity(),
            messages=_messages(),
            max_tokens=0,
            tenant_id="tenant-1",
            actor_user_id="user-1",
            thread_id=None,
            session_factory=Session,
        )
    assert events == ["reserve", "release", "commit", "close"]
