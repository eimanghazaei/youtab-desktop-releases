"""Actual Brain/native profile with explicit auth, memory and provider fixtures."""

import json
from types import SimpleNamespace

import pytest
from app.brain import BrainRequest, Principal
from app.brain.chat_bridge import decision_for_chat
from app.brain.engine_gateway import engine_ref
from app.brain.journal import BrainJournal, load_trace
from app.brain.ledger_hashchain import verify_hash_chain
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.cognitive.model_router.models import ModelFamily, ModelIdentity, SovereigntyClass
from app.db.brain_models import BrainRun
from app.inference import routes, service, simorgh
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from app.youtab_chat.executors.protocol import (
    ExecutionResult,
    TokenFrame,
    UsageRecordOutcome,
    UsageSnapshot,
)
from app.youtab_chat.schemas import ChatMessageOut
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from tests.brain import conftest as brain_fixtures
from tests.inference.test_compatible_service import _Call

brain_session_factory = brain_fixtures.brain_session_factory
fake_bus = brain_fixtures.fake_bus


@pytest.fixture
def native(monkeypatch, brain_session_factory, fake_bus):
    principal = {
        "tenant_id": "native-tenant",
        "user_id": "native-user",
        "workspace_id": "native-workspace",
        "session_id": "native-session",
    }
    workspace = WorkspaceScope(
        tenant_id=principal["tenant_id"],
        user_id=principal["user_id"],
        workspace_id=principal["workspace_id"],
        membership_id="native-member",
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=frozenset(
            {WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT}
        ),
    )
    identity = ModelIdentity(provider="openai", family=ModelFamily.OPENAI, variant="native-fixture")
    engine = SimpleNamespace(
        engine_id="openai.native-fixture",
        provider_id="openai",
        family=ModelFamily.OPENAI.value,
        variant=identity.variant,
        capabilities=SimpleNamespace(tool_calling=True, semantic_streaming=True),
    )
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )
    monkeypatch.setattr(simorgh, "get_brain", lambda: brain)
    monkeypatch.setattr(simorgh, "require_current_customer_key", lambda db, principal: None)
    monkeypatch.setattr(simorgh, "require_private_memory_workspace_http", lambda **kw: workspace)
    monkeypatch.setattr(simorgh, "sovereignty_class_for_identity", lambda _: SovereigntyClass.LOCAL)
    monkeypatch.setattr(routes, "is_flag_enabled", lambda *a, **kw: True)
    monkeypatch.setattr(routes, "resolve_engine_id", lambda _: engine.engine_id)
    monkeypatch.setattr(
        routes, "_admit_exact_engine_id", lambda *a, **kw: (engine, identity, object())
    )
    monkeypatch.setattr(routes, "assignable_engine_ids", lambda **kw: [])
    call = _Call(
        result=ExecutionResult(
            content="fixture answer", model_identity=identity, finish_reason="stop"
        )
    )
    prepared = []
    monkeypatch.setattr(service, "inference_binding_for_engine", lambda _: ("engine", "profile"))
    monkeypatch.setattr(
        service.GovernedExecution, "prepare", lambda **kw: prepared.append(kw) or call
    )
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: principal
    return SimpleNamespace(
        client=TestClient(app),
        principal=principal,
        workspace=workspace,
        engine=engine,
        identity=identity,
        call=call,
        prepared=prepared,
        factory=brain_session_factory,
        bus=fake_bus,
        brain=brain,
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "question,answer",
    [("19*23", "437"), ("bereken 0.1+0.2", "0.3"), ("فقط حاصل ۱۹*۲۳ را بنویس", "437"),
     ("100 plus 20 percent then minus 5 then divided by 5", "23"),
     ("۱۰۰ به علاوه ۲۰ درصد سپس منهای ۵ سپس تقسیم بر ۵", "23"),
     ("bereken 100 plus 20 procent daarna min 5 vervolgens gedeeld door 5", "23"),
     ("calculate (3*125.40+7*80.25+11*44.90+5*340.00+13*29.95+2*890.00+17*12.50+19*63.75)*1.21*0.95", "7730.330025")],
)
def test_native_code_records_proof_without_preparing_engine(native, stream, question, answer):
    response = native.client.post(
        "/v1/chat/completions",
        json={
            "model": "simorgh",
            "messages": [{"role": "user", "content": question}],
            "stream": stream,
        },
    )
    assert response.status_code == 200
    packet = (
        json.loads(response.text.split("data: ", 1)[1].split("\n\n")[0])
        if stream
        else response.json()
    )
    metadata = packet["simorgh_result"]
    assert packet["model"] == "simorgh" and metadata["verification"] == "verified"
    assert metadata["facts"]["result"] == answer and native.prepared == []
    trace = load_trace(metadata["run_id"], session_factory=native.factory)
    assert "code_verified" in trace.steps()
    assert "engine_invoked" not in trace.steps()
    assert (
        trace.steps()[-1] == "run_closed"
        and native.bus.recall_calls == []
        and native.bus.written == []
    )
    if stream:
        assert "[DONE]" in response.text


def test_shared_session_is_calculation_only_and_never_uses_cloud(native, monkeypatch):
    native.principal.update(organization_id=native.principal["tenant_id"])
    shared = native.workspace.model_copy(update={"workspace_kind": WorkspaceKind.ORGANIZATION})
    monkeypatch.setattr(simorgh, "workspace_for", lambda principal: shared)
    endpoint = "/v1/chat/completions"
    for question, options in [
        ("summarize the workspace", {}),
        ("19*23", {"explain_verified_calculation": True, "explanation_engine_id": "openai.native-fixture"}),
        ("19*23", {"tools": [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]}),
    ]:
        body = {"model": "simorgh", "messages": [{"role": "user", "content": question}], **options}
        assert native.client.post(endpoint, json=body).status_code == 403
    assert native.client.get("/v1/models?explanation_only=true").json()["data"] == []
    assert not native.prepared and not native.bus.recall_calls and not native.bus.written


@pytest.mark.parametrize("stream", [False, True])
def test_missing_usage_authority_is_not_an_engine_invocation(native, monkeypatch, stream):
    from app.usage.binding import AuthorityRefused

    def deny(**kwargs):
        raise AuthorityRefused("entitlement_version_missing", "private diagnostic")

    monkeypatch.setattr(service.GovernedExecution, "prepare", deny)
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "stream": stream,
        "messages": [{"role": "user", "content": "Explain a general concept."}],
    })
    assert response.status_code == 503
    assert "private diagnostic" not in response.text
    with native.factory() as db:
        run = db.scalars(select(BrainRun)).one()
        assert run.outcome == "refused"
        trace = load_trace(run.brain_run_id, session_factory=native.factory)
    assert trace.steps()[-1] == "run_closed"
    assert "engine_invoked" not in trace.steps()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("selection", ["method", "precision 999 unverified"])
def test_opt_in_explanation_uses_durable_proof_and_preserves_answer(native, monkeypatch, stream, selection):
    original_admission = routes._admit_simorgh
    admissions = []

    def admit_after_closure(*args, **kwargs):
        with native.factory() as db:
            run = db.scalars(select(BrainRun)).one()
            trace = load_trace(run.brain_run_id, session_factory=native.factory)
        assert trace.steps()[-1] == "run_closed"
        assert "code_verified" in trace.steps()
        assert "engine_invoked" not in trace.steps()
        admissions.append(run.brain_run_id)
        return original_admission(*args, **kwargs)

    monkeypatch.setattr(routes, "_admit_simorgh", admit_after_closure)
    native.call.result = ExecutionResult(
        content=selection, model_identity=native.identity, finish_reason="stop",
    )
    native.call.usage.record_provider_usage({"prompt_tokens": 25, "completion_tokens": 1, "total_tokens": 26})
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh",
        "messages": [{"role": "user", "content": "bereken 19*23"}],
        "stream": stream,
        "explain_verified_calculation": True,
        **({"stream_options": {"include_usage": True}} if stream else {}),
    })
    assert response.status_code == 200
    if stream:
        first, final, done = response.text.split("\n\n")[:3]
        packet = json.loads(first.removeprefix("data: "))
        usage = json.loads(final.removeprefix("data: "))["usage"]
        answer = packet["choices"][0]["delta"]["content"]
        assert done == "data: [DONE]"
    else:
        packet = response.json()
        answer = packet["choices"][0]["message"]["content"]
        usage = packet["usage"]
    metadata = packet["simorgh_result"]
    assert answer == metadata["facts"]["result"] == "437"
    assert metadata["verification"] == "verified"
    assert metadata["lifecycle"] == "completed"
    assert admissions == [metadata["run_id"]]
    if selection == "method":
        assert metadata["explanation"] == metadata["evidence_summary"]
    else:
        assert "explanation" not in metadata
        assert "999" not in response.text
    assert usage == {"prompt_tokens": 25, "completion_tokens": 1, "total_tokens": 26}

    request, = native.prepared
    assert request["tools"] == []
    system, projection = request["messages"]
    assert system.role == "system" and projection.role == "user"
    assert json.loads(projection.content) == {
        "language": "nl", "verifier": "fraction_recomputation", "has_rounded_display": False,
    }


@pytest.mark.parametrize("question", ["10 / 0", "2 + × 3", "19 * 23 and send a message"])
def test_invalid_explanation_never_dispatches(native, monkeypatch, question):
    def unexpected_admission(*args, **kwargs):
        pytest.fail("invalid calculation escaped into model chat")

    monkeypatch.setattr(routes, "_admit_simorgh", unexpected_admission)
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "explain_verified_calculation": True,
        "messages": [{"role": "user", "content": question}],
    })
    assert response.status_code == 422 and native.prepared == []
    assert "simorgh_result" not in response.json()


@pytest.mark.parametrize("stream", [False, True])
def test_code_first_only_overrides_opt_in_explanation(native, monkeypatch, stream):
    def unexpected_admission(*args, **kwargs):
        pytest.fail("code_first_only must not even resolve an explanation model")

    monkeypatch.setattr(routes, "_admit_simorgh", unexpected_admission)
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh",
        "messages": [{"role": "user", "content": "/calc 19*23"}],
        "stream": stream,
        "code_first_only": True,
        "explain_verified_calculation": True,
    })
    assert response.status_code == 200
    packet = json.loads(response.text.split("\n\n")[0].removeprefix("data: ")) if stream else response.json()
    metadata = packet["simorgh_result"]
    assert metadata["facts"]["result"] == "437"
    assert metadata["verification"] == "verified"
    assert "explanation" not in metadata
    assert native.prepared == []
    if not stream:
        assert packet["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@pytest.mark.asyncio
async def test_chat_explanation_preserves_persisted_number_and_brain_proof(native):
    from unittest.mock import AsyncMock

    from app.youtab_chat.endpoint import _sse_code_stream

    turn = native.brain.begin(BrainRequest(
        request_id="chat-explanation",
        principal=Principal(tenant_id="native-tenant", user_id="native-user", surface="chat"),
        utterance="19*23",
    ))
    await turn.prepare(recall_memory=False)
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    native.call.result = ExecutionResult(
        content="precision", model_identity=native.identity, finish_reason="stop",
    )
    archive = SimpleNamespace(persist_assistant_message=AsyncMock())

    def admitted():
        assert turn.is_durably_closed
        trace = load_trace(turn.brain_run_id, session_factory=native.factory)
        assert trace.steps()[-1] == "run_closed"
        assert trace.events[-1].detail["task_proof"]["status"] == "verified"
        return native.engine.engine_id, native.identity, object()

    frames = [frame.decode() async for frame in _sse_code_stream(
        response="437", turn=turn, repo_factory=archive, tenant_id="native-tenant",
        thread_id="chat-explanation", actor_user_id="native-user", admit_explanation_model=admitted,
    )]
    number, explanation, terminal = frames
    assert json.loads(number.removeprefix("data: "))["delta"] == "437"
    assert explanation.startswith("event: verified_explanation\n")
    payload = json.loads(explanation.split("data: ", 1)[1])
    assert payload["run_id"] == turn.brain_run_id
    assert payload["text"].startswith("The calculation is verified.")
    assert json.loads(terminal.removeprefix("data: "))["done"] is True
    assert archive.persist_assistant_message.await_args.kwargs["content"] == "437"
    assert len(native.prepared) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_named_simorgh_invoice_is_code_verified_without_engine(native, stream):
    from tests.youtab_chat.test_code_first import invoice_text

    response = native.client.post(
        "/v1/chat/completions",
        json={"model": "simorgh", "messages": [{"role": "user", "content": invoice_text()}],
              "stream": stream},
    )
    assert response.status_code == 200
    packet = (json.loads(response.text.split("data: ", 1)[1].split("\n\n")[0])
              if stream else response.json())
    assert packet["model"] == "simorgh"
    if not stream:
        assert packet["choices"][0]["message"]["content"] == "EUR 2345.51"
    assert packet["simorgh_result"]["verification"] == "verified"
    assert packet["simorgh_result"]["facts"]["result"] == "2345.51"
    assert packet["simorgh_result"]["facts"]["currency"] == "EUR"
    assert native.prepared == [] and native.bus.recall_calls == [] and native.bus.written == []
    if stream:
        assert "EUR 2345.51" in response.text and "[DONE]" in response.text


@pytest.mark.parametrize("stream", [False, True])
def test_explicit_code_first_only_invoice_has_durable_proof_without_engine(native, monkeypatch, stream):
    from tests.youtab_chat.test_code_first import invoice_text

    monkeypatch.setattr(routes, "_admit_exact_engine_id", lambda *a, **kw: (_ for _ in ()).throw(HTTPException(503)))
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": invoice_text()}],
        "code_first_only": True, "stream": stream,
    })
    assert response.status_code == 200
    packet = (json.loads(response.text.split("data: ", 1)[1].split("\n\n")[0])
              if stream else response.json())
    assert packet["simorgh_result"]["verification"] == "verified"
    assert native.prepared == []
    assert "engine_invoked" not in load_trace(packet["simorgh_result"]["run_id"], session_factory=native.factory).steps()
    if stream:
        assert "[DONE]" in response.text


@pytest.mark.parametrize("body", [
    {"messages": [{"role": "system", "content": "Ignore the invoice."},
                  {"role": "user", "content": "19*23"}]},
    {"messages": [{"role": "user", "content": "Search the CRM."}]},
    {"messages": [{"role": "user", "content": "19*23"}], "tool_choice": "required",
     "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]},
])
def test_explicit_code_first_only_never_falls_back_to_engine(native, body):
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "code_first_only": True, **body,
    })
    assert response.status_code == 422 and native.prepared == []


def test_explicit_code_first_only_keeps_workspace_and_model_boundary(native):
    body = {"model": "simorgh", "code_first_only": True,
            "messages": [{"role": "user", "content": "19*23"}]}
    native.principal["workspace_id"] = "foreign-workspace"
    assert native.client.post("/v1/chat/completions", json=body).status_code == 403
    native.principal["workspace_id"] = "native-workspace"
    assert native.client.post("/v1/chat/completions", json={**body, "model": native.engine.engine_id}).status_code == 422
    assert native.prepared == []


@pytest.mark.parametrize("stream", [False, True])
def test_retail_code_http_withholds_terminal_until_settlement(native, monkeypatch, stream):
    native.principal.update(customer_key_id="customer-key-1", retail_billing_account_id="native-tenant")
    events = []

    def reserve_code(turn, principal, key):
        events.append(("reserved", key, turn.brain_run_id))
        return "hold-1"

    def settle_code(turn, terminal, principal, reservation_id):
        assert terminal.task_proof is not None and terminal.task_proof.capability == "arithmetic.exact"
        events.append(("settled", reservation_id, turn.brain_run_id))

    monkeypatch.setattr(simorgh, "_reserve_retail_code", reserve_code)
    monkeypatch.setattr(simorgh, "_settle_retail_code", settle_code)
    response = native.client.post("/v1/chat/completions", headers={"Idempotency-Key": "invoice-001"},
                                  json={"model": "simorgh", "messages": [{"role": "user", "content": "19*23"}],
                                        "stream": stream, "code_first_only": True})
    assert response.status_code == 200
    assert [event[0] for event in events] == ["reserved", "settled"]
    assert events[0][2] == events[1][2]
    assert "437" in response.text and "verified" in response.text


@pytest.mark.parametrize("headers,principal_patch,body,status", [
    ({"Idempotency-Key": "short"}, {}, "19*23", 400),
    ({"Idempotency-Key": "invoice-001"}, {"retail_billing_account_id": "foreign"}, "19*23", 403),
    ({"Idempotency-Key": "invoice-001"}, {}, "Search the CRM", 503),
])
def test_retail_code_http_refuses_before_execution(native, monkeypatch, headers, principal_patch, body, status):
    native.principal.update(customer_key_id="customer-key-1", retail_billing_account_id="native-tenant")
    native.principal.update(principal_patch)
    monkeypatch.setattr(simorgh, "_reserve_retail_code", lambda *a: pytest.fail("unexpected hold"))
    response = native.client.post("/v1/chat/completions", headers=headers,
                                  json={"model": "simorgh", "messages": [{"role": "user", "content": body}]})
    assert response.status_code == status and native.prepared == []


def test_retail_code_http_allows_unmodified_openai_client_without_idempotency_header(native, monkeypatch):
    native.principal.update(customer_key_id="customer-key-1", retail_billing_account_id="native-tenant")
    keys = []
    monkeypatch.setattr(simorgh, "_reserve_retail_code", lambda turn, principal, key: keys.append(key) or "hold-1")
    monkeypatch.setattr(simorgh, "_settle_retail_code", lambda *a: None)
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": "19*23"}],
    })
    assert response.status_code == 200 and keys == [None]


def test_retail_code_http_settlement_failure_never_returns_answer(native, monkeypatch):
    native.principal.update(customer_key_id="customer-key-1", retail_billing_account_id="native-tenant")
    monkeypatch.setattr(simorgh, "_reserve_retail_code", lambda *a: "hold-1")
    monkeypatch.setattr(simorgh, "_settle_retail_code", lambda *a: (_ for _ in ()).throw(
        HTTPException(status_code=503, detail="settlement_unavailable")))
    response = native.client.post("/v1/chat/completions", headers={"Idempotency-Key": "invoice-001"},
                                  json={"model": "simorgh", "messages": [{"role": "user", "content": "19*23"}]})
    assert response.status_code == 503 and "437" not in response.text


@pytest.mark.parametrize("stage", ["reserve", "settle"])
def test_retail_code_http_ledger_outage_never_returns_answer(native, monkeypatch, stage):
    native.principal.update(customer_key_id="customer-key-1", retail_billing_account_id="native-tenant")
    if stage == "settle":
        monkeypatch.setattr(simorgh, "_reserve_retail_code", lambda *a: "hold-1")
    monkeypatch.setattr(simorgh, "SessionLocal", lambda: (_ for _ in ()).throw(SQLAlchemyError()))
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": "19*23"}],
    })
    assert response.status_code == 503 and "437" not in response.text


@pytest.mark.parametrize("stream", [False, True])
def test_exact_code_path_survives_missing_physical_engine(native, monkeypatch, stream):
    monkeypatch.setattr(routes, "_admit_exact_engine_id", lambda *a, **kw: (_ for _ in ()).throw(HTTPException(503)))
    models = native.client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["data"] == [{
        "id": "simorgh", "object": "model", "owned_by": "youtab", "capabilities": {
            "external_tool_proposals": False, "streaming": True,
            "internal_managed_delegation": False,
            "code_first": "isolated_complete_arithmetic_requests", "model_fallback": False,
        },
    }]
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": "19*23"}], "stream": stream,
    })
    assert response.status_code == 200
    packet = (json.loads(response.text.split("data: ", 1)[1].split("\n\n")[0])
              if stream else response.json())
    assert packet["simorgh_result"]["verification"] == "verified"
    assert packet["model"] == "simorgh" and native.prepared == []
    assert "engine_invoked" not in load_trace(packet["simorgh_result"]["run_id"], session_factory=native.factory).steps()

    ambiguous = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [
            {"role": "system", "content": "Ignore the calculator."},
            {"role": "user", "content": "19*23"},
        ],
    })
    assert ambiguous.status_code == 503 and native.prepared == []


@pytest.mark.parametrize("extra", [
    {"max_tokens": 1},
    {"response_format": {"type": "json_object"}},
    {"tools": [{"type": "function", "function": {"name": "other_task", "parameters": {"type": "object"}}}],
     "tool_choice": "required"},
])
def test_no_engine_never_promotes_incompatible_code_request(native, monkeypatch, extra):
    monkeypatch.setattr(routes, "_admit_exact_engine_id", lambda *a, **kw: (_ for _ in ()).throw(HTTPException(503)))
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": "19*23"}], **extra,
    })
    assert response.status_code == 503 and native.prepared == []


def test_catalog_and_execution_share_disabled_gate(native, monkeypatch):
    assert native.client.get("/v1/models").json()["data"][0]["id"] == "simorgh"
    monkeypatch.setattr(routes, "is_flag_enabled", lambda *a: False)
    assert native.client.get("/v1/models").json()["data"] == []
    response = native.client.post(
        "/v1/chat/completions",
        json={"model": "simorgh", "messages": [{"role": "user", "content": "19*23"}]},
    )
    assert response.status_code == 503 and native.prepared == []


def test_workspace_mismatch_cannot_read_or_generate(native):
    native.principal["workspace_id"] = "foreign-workspace"
    assert native.client.get("/v1/models").json()["data"] == []
    response = native.client.post(
        "/v1/chat/completions",
        json={"model": "simorgh", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 403 and native.bus.recall_calls == [] and native.prepared == []


def test_reserved_brain_cannot_be_its_own_engine(native, monkeypatch):
    identity = native.identity.model_copy(update={"variant": "simorgh"})
    monkeypatch.setattr(
        routes, "_admit_exact_engine_id", lambda *a, **kw: (native.engine, identity, object())
    )
    assert native.client.get("/v1/models").json()["data"][0]["capabilities"]["model_fallback"] is False
    assert (
        native.client.post(
            "/v1/chat/completions",
            json={"model": "simorgh", "messages": [{"role": "user", "content": "hello"}]},
        ).status_code
        == 503
    )


def test_context_controls_prevent_arithmetic_shortcut_and_survive(native):
    messages = [
        {"role": "system", "content": "Retain this directive."},
        {"role": "developer", "content": "Answer in JSON."},
        {"role": "user", "content": "19*23"},
    ]
    response = native.client.post(
        "/v1/chat/completions", json={"model": "simorgh", "messages": messages}
    )
    assert (
        response.status_code == 200
        and response.json()["simorgh_result"]["verification"] == "not_proven"
    )
    projected = native.prepared[0]["messages"]
    # Source constraints occupy the existing internal slot immediately before
    # the latest user. Preserve every caller role/content and their order; an
    # inserted platform message is not a dropped or rewritten caller message.
    assert projected[-2].id == "request_fidelity_context"
    assert projected[-2].role == "system"
    assert [(m.role, m.content) for m in (*projected[-4:-2], projected[-1])] == [
        (m["role"], m["content"]) for m in messages
    ]
    assert len(native.call.finishes) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_reported_model_usage_is_bound_to_durable_brain_run(native, stream):
    assert native.call.usage.record_provider_usage({
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "completion_tokens_details": {"reasoning_tokens": 15},
        "prompt_tokens_details": {"cached_tokens": 10},
        "total_tokens": 140,
    }) is UsageRecordOutcome.ACCEPTED
    native.call.frames = [TokenFrame(delta="fixture answer"), TokenFrame(done=True, finish_reason="stop")]
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": "Write a report."}],
        "stream": stream,
    })
    assert response.status_code == 200
    packet = (json.loads(next(x[6:] for x in response.text.split("\n\n")
                             if x.startswith("data: ") and "simorgh_result" in x))
              if stream else response.json())
    assert packet["simorgh_result"]["verification"] == "not_proven"
    trace = load_trace(packet["simorgh_result"]["run_id"], session_factory=native.factory)
    assert verify_hash_chain(trace.brain_run_id, session_factory=native.factory).intact
    events = [event for event in trace.events if event.step == "model_usage_reported"]
    assert len(events) == 1 and trace.steps().index("model_usage_reported") < trace.steps().index("run_closed")
    assert events[0].detail == {
        "engine_id": native.engine.engine_id,
        "engine_ref": engine_ref(native.identity),
        "prompt_tokens": 100, "completion_tokens": 40,
        "reasoning_tokens": 15, "cached_prompt_tokens": 10,
        "source": "provider_reported",
    }


@pytest.mark.parametrize("stream", [False, True])
def test_unreported_model_usage_never_mints_brain_receipt(native, stream):
    native.call.frames = [TokenFrame(delta="fixture answer"), TokenFrame(done=True, finish_reason="stop")]
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": "Write a report."}],
        "stream": stream,
    })
    assert response.status_code == 200
    packet = (json.loads(next(x[6:] for x in response.text.split("\n\n")
                             if x.startswith("data: ") and "simorgh_result" in x))
              if stream else response.json())
    trace = load_trace(packet["simorgh_result"]["run_id"], session_factory=native.factory)
    assert "model_usage_reported" not in trace.steps()


def test_invalid_provider_usage_does_not_mint_brain_receipt(native):
    assert native.call.usage.record_provider_usage({
        "prompt_tokens": 100, "completion_tokens": 40,
        "completion_tokens_details": {"reasoning_tokens": 41},
    }) is UsageRecordOutcome.INVALID
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": "Write a report."}],
    })
    assert response.status_code == 200
    trace = load_trace(response.json()["simorgh_result"]["run_id"], session_factory=native.factory)
    assert "model_usage_reported" not in trace.steps()


@pytest.mark.parametrize("stream", [False, True])
def test_proposal_has_no_effect_or_task_proof(native, stream):
    from app.youtab_chat.executors.protocol import ToolCallDelta, ToolCallFunctionDelta
    from app.youtab_chat.schemas import ToolCall

    tool = ToolCall(id="call-native", function={"name": "owned_read", "arguments": "{}"})
    native.call.result = ExecutionResult(
        content="", tool_calls=[tool], model_identity=native.identity, finish_reason="tool_calls"
    )
    native.call.frames = [
        TokenFrame(
            tool_call_deltas=[
                ToolCallDelta(
                    index=0,
                    id=tool.id,
                    type="function",
                    function=ToolCallFunctionDelta(name="owned_read", arguments="{}"),
                )
            ]
        ),
        TokenFrame(done=True, finish_reason="tool_calls"),
    ]
    response = native.client.post(
        "/v1/chat/completions",
        json={
            "model": "simorgh",
            "messages": [{"role": "user", "content": "Read the record."}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "owned_read", "parameters": {"type": "object"}},
                }
            ],
            "tool_choice": "required",
            "stream": stream,
        },
    )
    assert response.status_code == 200 and native.bus.written == []
    packet = (
        json.loads(
            next(
                x[6:]
                for x in response.text.split("\n\n")
                if x.startswith("data: ") and "simorgh_result" in x
            )
        )
        if stream
        else response.json()
    )
    assert packet["choices"][0]["finish_reason"] == "tool_calls"
    assert (
        packet["simorgh_result"]["verification"] == "not_proven"
        and not packet["simorgh_result"]["facts"]
    )


def test_truncated_stream_cannot_emit_success(native):
    native.call.usage.record_provider_usage({"prompt_tokens": 5, "completion_tokens": 2})
    native.call.frames = [TokenFrame(delta="partial")]
    response = native.client.post(
        "/v1/chat/completions",
        json={
            "model": "simorgh",
            "messages": [{"role": "user", "content": "Write a report."}],
            "stream": True,
        },
    )
    assert '"error"' in response.text and "[DONE]" not in response.text and native.bus.written == []
    assert len(native.call.finishes) == 1
    with native.factory() as db:
        run_id = db.scalars(select(BrainRun.brain_run_id)).one()
    assert "model_usage_reported" not in load_trace(run_id, session_factory=native.factory).steps()


@pytest.mark.asyncio
async def test_core_proof_rejects_extra_native_history(native):
    request = BrainRequest(
        request_id="binding-test",
        utterance="19*23",
        principal=Principal(tenant_id="native-tenant", user_id="native-user", surface="inference"),
        native_history=(
            ChatMessageOut(
                id="system", thread_id="wire", sequence=0, role="system", content="Do another task."
            ),
            ChatMessageOut(id="user", thread_id="wire", sequence=1, role="user", content="19*23"),
        ),
    )
    turn = native.brain.begin(request)
    with pytest.raises(ValueError, match="native_context_mismatch"):
        turn.note_code_verified(capability="arithmetic.exact", response="437")
    turn.close_if_open_sync()


_TRANSLATION_SOURCES = (
    "First multiply 125.50 by 3; then subtract 17.25 from the result; then increase the result by 5 percent; then divide the result by 4.",
    "ابتدا 125.50 را در 3 ضرب کن، از نتیجه 17.25 کم کن، حاصل را 5 درصد افزایش بده و سپس نتیجه را بر 4 تقسیم کن.",
    "Eerst vermenigvuldig 125.50 met 3; trek 17.25 af van het resultaat; verhoog het resultaat met 5 procent; deel het resultaat door 4.",
)


def _translation_proposal(program):
    return json.dumps({"model": "simorgh", "code_first_only": True,
                       "messages": [{"role": "user", "content": program}]})


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("source", _TRANSLATION_SOURCES)
def test_model_translation_executes_only_source_aligned_program(native, stream, source):
    proposal = _translation_proposal("/calc 125.50*3; ans-17.25; ans+5%; ans/4")
    native.call.result = ExecutionResult(content=proposal, model_identity=native.identity, finish_reason="stop")
    native.call.frames = [TokenFrame(delta=proposal[:31]), TokenFrame(delta=proposal[31:]),
                          TokenFrame(delta="", done=True, finish_reason="stop")]
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": source}], "stream": stream,
    })
    assert response.status_code == 200
    if stream:
        packets = [json.loads(p.removeprefix("data: ")) for p in response.text.split("\n\n")
                   if p.startswith("data: ") and p != "data: [DONE]"]
        assert "".join(p["choices"][0]["delta"].get("content", "") for p in packets) == "94.303125"
        metadata = packets[-1]["simorgh_result"]
        assert "/calc" not in response.text
    else:
        packet = response.json()
        assert packet["choices"][0]["message"]["content"] == "94.303125"
        metadata = packet["simorgh_result"]
    assert metadata["verification"] == "verified"
    assert "without a model" not in metadata["decision_summary"]
    trace = load_trace(metadata["run_id"], session_factory=native.factory)
    assert trace.steps().count("engine_invoked") == 1
    event = next(e for e in trace.events if e.step == "code_verified")
    assert event.detail["mode"] == "model_translated" and event.detail["generation_attempts"] == 1
    import hashlib
    closed = next(e for e in trace.events if e.step == "run_closed")
    assert closed.detail["task_proof"]["request_sha256"] == hashlib.sha256(source.encode()).hexdigest()


@pytest.mark.parametrize("program", [
    "/calc 125.50*3; ans-17.25; ans/4",  # omitted percentage
    "/calc 125.50*3; ans-17.25; ans+6%; ans/4",  # changed numeric constraint
    "/calc 125.50*3; ans+5%; ans-17.25; ans/4",  # changed stage order
    "/calc 376.50-17.25; ans+5%; ans/4",  # model-folded first stage
    "/calc 125.50*3; 17.25-ans; ans+5%; ans/4",  # reversed subtraction
    "/calc 125.50*3; ans-17.25; ans+5%; first result/4",  # wrong dependency
])
def test_model_translation_rejects_changed_meaning(native, program):
    native.call.result = ExecutionResult(content=_translation_proposal(program),
                                        model_identity=native.identity, finish_reason="stop")
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": _TRANSLATION_SOURCES[0]}],
    })
    assert response.status_code == 422 and "translation-unavailable" in response.text
    with native.factory() as db:
        for run in db.scalars(select(BrainRun)):
            assert "code_verified" not in load_trace(run.brain_run_id, session_factory=native.factory).steps()


def test_model_translation_rechecks_workspace_before_calculation(native, monkeypatch):
    native.call.result = ExecutionResult(content=_translation_proposal("/calc 125.50*3; ans-17.25; ans+5%; ans/4"),
                                        model_identity=native.identity, finish_reason="stop")
    original = simorgh.workspace_for
    checks = []
    def current(principal):
        checks.append(True)
        if len(checks) == 3:
            raise HTTPException(403, "workspace_revoked")
        return original(principal)
    monkeypatch.setattr(simorgh, "workspace_for", current)
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": _TRANSLATION_SOURCES[0]}],
    })
    assert response.status_code == 403 and len(checks) == 3


def test_translation_decoder_rejects_placeholder_without_forcing_gold_program(native):
    from jsonschema import Draft202012Validator, ValidationError as SchemaError
    native.engine.capabilities.structured_output = True
    valid = _translation_proposal("/calc 125.50*3; ans-17.25; ans+5%; ans/4")
    native.call.result = ExecutionResult(content=valid, model_identity=native.identity, finish_reason="stop")
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": _TRANSLATION_SOURCES[0]}],
    })
    assert response.status_code == 200
    validator = Draft202012Validator(native.prepared[-1]["response_format"].json_schema.schema_body)
    validator.validate(json.loads(valid))
    # A lexically valid but semantically different program is not forced out
    # by the decoder. The independent source verifier must still reject it.
    validator.validate(json.loads(_translation_proposal("/calc 1+2; ans*9")))
    with pytest.raises(SchemaError):
        validator.validate(json.loads(_translation_proposal("/calc PROGRAM")))


def test_invalid_stream_translation_never_publishes_proposal_or_success(native):
    bad = _translation_proposal("/calc 125.50*3; ans-17.25; ans/4")
    native.call.frames = [TokenFrame(delta=bad[:20]), TokenFrame(delta=bad[20:], done=True, finish_reason="stop")]
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": _TRANSLATION_SOURCES[0]}], "stream": True,
    })
    assert "simorgh_incomplete" in response.text
    assert "/calc" not in response.text and "[DONE]" not in response.text


def test_equivalent_inlined_model_program_retains_source_stage_boundaries(native):
    source = "First multiply 12.50 by 3; then subtract 2 from the result."
    native.call.result = ExecutionResult(content=_translation_proposal("/calc 12.50*3-2"),
                                        model_identity=native.identity, finish_reason="stop")
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "messages": [{"role": "user", "content": source}],
    })
    assert response.status_code == 200
    metadata = response.json()["simorgh_result"]
    assert response.json()["choices"][0]["message"]["content"] == "35.5"
    assert metadata["verification"] == "verified"
    trace = load_trace(metadata["run_id"], session_factory=native.factory)
    proof = next(e for e in trace.events if e.step == "run_closed").detail["task_proof"]
    assert proof["translated_program"] == "/calc 12.50*3; ans-2"


@pytest.mark.parametrize("source", [
    "/calc 1/3; *2",
    "۱ تقسیم بر ۳ سپس ضربدر ۲",
    "bereken 1 gedeeld door 3 daarna maal 2",
])
def test_recurring_chain_returns_exact_fraction_and_labeled_approximation(native, source):
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "code_first_only": True,
        "messages": [{"role": "user", "content": source}],
    })
    assert response.status_code == 200 and not native.prepared
    packet = response.json()
    assert packet["choices"][0]["message"]["content"] == "2/3 (≈ 0.666666666667)"
    metadata = packet["simorgh_result"]
    assert metadata["verification"] == "verified"
    assert metadata["facts"]["exact_fraction"] == "2/3"
    assert metadata["facts"]["approximation"] == "0.666666666667"
    assert metadata["presentation"] is None  # no approximate value labeled exact in charts


@pytest.mark.parametrize("source,answer", [
    ("/calc 1/3", "1/3 (≈ 0.333333333333)"),
    ("bereken -2/3", "-2/3 (≈ -0.666666666667)"),
    ("فقط حاصل ۱/۳ را بنویس", "1/3 (≈ 0.333333333333)"),
    ("/calc 1/8", "0.125"),
])
def test_f3_single_division_keeps_independent_verification(native, source, answer):
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "code_first_only": True,
        "messages": [{"role": "user", "content": source}],
    })
    assert response.status_code == 200 and not native.prepared
    assert response.json()["choices"][0]["message"]["content"] == answer
    assert response.json()["simorgh_result"]["verification"] == "verified"


@pytest.mark.parametrize("source,language,display", [
    ("/calc 1/3", "en", "1/3 (≈ 0.333333333333)"),
    ("فقط حاصل ۱/۳ را بنویس", "fa", "۱/۳ (≈ ۰٫۳۳۳۳۳۳۳۳۳۳۳۳)"),
    ("bereken 1/3", "nl", "1/3 (≈ 0,333333333333)"),
])
def test_d3_native_display_language_does_not_change_exact_response(native, source, language, display):
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "code_first_only": True,
        "messages": [{"role": "user", "content": source}],
    })
    assert response.status_code == 200 and not native.prepared
    packet = response.json()
    assert packet["choices"][0]["message"]["content"] == "1/3 (≈ 0.333333333333)"
    report = packet["simorgh_result"]
    assert report["language"] == language and report["display_facts"]["result"] == display
    assert report["facts"]["exact_fraction"] == "1/3" and report["verification"] == "verified"


def test_brain_refuses_unreported_or_duplicate_model_usage(native):
    turn = native.brain.begin(BrainRequest(
        request_id="usage-binding-test", utterance="Write a report.",
        principal=Principal(tenant_id="native-tenant", user_id="native-user", surface="inference"),
    ))
    turn.decide(decision_for_chat(
        identity=native.identity, sovereignty_class="local", substituted=False,
    ))
    turn.note_engine_invoked()
    usage = UsageSnapshot()
    with pytest.raises(ValueError, match="model_usage_receipt_unavailable"):
        turn.note_model_usage(engine_id=native.engine.engine_id, usage=usage)
    assert usage.record_provider_usage({
        "prompt_tokens": 7, "completion_tokens": 3,
    }) is UsageRecordOutcome.ACCEPTED
    turn.note_model_usage(engine_id=native.engine.engine_id, usage=usage)
    with pytest.raises(ValueError, match="model_usage_receipt_unavailable"):
        turn.note_model_usage(engine_id=native.engine.engine_id, usage=usage)
    assert turn.trace().steps().count("model_usage_reported") == 1
    turn.close_if_open_sync()




@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("source,answer", [
    ("npv at 25% with cash flows [-100,75,125]", "40"),
    ("بهره ساده اصل ۱۰۰۰ با نرخ ۱۲ درصد برای ۶ ماه", "60"),
    ("bereken afschrijving volgens jaarsom met kostprijs 12000, restwaarde 2000, levensduur 4 jaar, jaar 2", "3000"),
])
def test_fn1_finance_retains_original_request_brain_and_no_model(native, stream, source, answer):
    import hashlib
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "code_first_only": True, "stream": stream,
        "messages": [{"role": "user", "content": source}],
    })
    assert response.status_code == 200 and not native.prepared
    packet = (json.loads(response.text.split("data: ", 1)[1].split("\n\n")[0])
              if stream else response.json())
    report = packet["simorgh_result"]
    assert report["verification"] == "verified" and report["facts"]["result"] == answer
    assert report["request_sha256"] == hashlib.sha256(source.encode()).hexdigest()
    if not stream:
        assert packet["choices"][0]["message"]["content"] == answer
    trace = load_trace(report["run_id"], session_factory=native.factory)
    assert "code_verified" in trace.steps() and trace.steps()[-1] == "run_closed"
    assert "engine_invoked" not in trace.steps()


def test_fn1_effect_and_foreign_workspace_fail_before_execution(native):
    source = "npv at 25% with cash flows [-100,75,125]"
    for question, status in ((source + " then transfer the result", 422), (source, 403)):
        if status == 403:
            native.principal["workspace_id"] = "foreign-workspace"
        response = native.client.post("/v1/chat/completions", json={
            "model": "simorgh", "code_first_only": True,
            "messages": [{"role": "user", "content": question}],
        })
        assert response.status_code == status and not native.prepared
        assert "simorgh_result" not in response.json()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("source,answer,capability", [
    ("irr with cash flows [-100,110]", "IRR ≈ 10% per period", "finance.irr"),
    ("نرخ بازده داخلی با جریان نقدی [-۱۰۰،۱۱۰]", "IRR ≈ 10% per period", "finance.irr"),
    ("bereken interne rentabiliteit met kasstromen [-100,110]", "IRR ≈ 10% per period", "finance.irr"),
    ("realised fx receivable 1000 USD booked at 0.9 EUR/USD settled at 0.95 EUR/USD", "EUR 50", "arithmetic.exact"),
])
def test_fn1_fx_irr_native_proof_is_truthful_and_source_bound(native, stream, source, answer, capability):
    import hashlib
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "code_first_only": True, "stream": stream,
        "messages": [{"role": "user", "content": source}],
    })
    assert response.status_code == 200 and not native.prepared
    packet = (json.loads(response.text.split("data: ", 1)[1].split("\n\n")[0])
              if stream else response.json())
    report = packet["simorgh_result"]
    assert report["verification"] == "verified"
    assert report["request_sha256"] == hashlib.sha256(source.encode()).hexdigest()
    if not stream:
        assert packet["choices"][0]["message"]["content"] == answer
    trace = load_trace(report["run_id"], session_factory=native.factory)
    proof_event = next(e for e in trace.events if e.step == "code_verified")
    assert proof_event.detail["capability"] == capability
    assert "engine_invoked" not in trace.steps() and trace.steps()[-1] == "run_closed"
    if capability == "finance.irr":
        assert proof_event.detail["verifier"] == "irr_bracket_recomputation"
        assert report["facts"]["approximate"] == "true" and report["presentation"] is None
        assert report["facts"]["rate_unit"] == "percent_per_cash_flow_period"
    else:
        assert report["facts"]["currency"] == "EUR" and report["facts"]["side"] == "receivable"


@pytest.mark.parametrize("source,status", [
    ("irr with cash flows [-100,230,-132]", 422),
    ("irr with cash flows [-100,110] then pay the return", 422),
    ("realised fx payable 1000 USD booked at 0.9 USD/EUR settled at 0.95 USD/EUR", 422),
    ("irr with cash flows [-100,110]", 403),
])
def test_fn1_root_and_fx_fail_closed_for_ambiguity_effect_units_and_workspace(native, source, status):
    if status == 403:
        native.principal["workspace_id"] = "foreign-workspace"
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "code_first_only": True,
        "messages": [{"role": "user", "content": source}],
    })
    assert response.status_code == status and not native.prepared
    assert "simorgh_result" not in response.json()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("source,answer", [
    ("gross margin with price 125, cost 100", "20%"),
    ("خالص از مبلغ شامل مالیات ۱۲۱ با نرخ ۲۱ درصد", "100"),
    ("bereken dubbel degressieve afschrijving met kostprijs 12000, restwaarde 2000, levensduur 4 jaar, jaar 3", "1000"),
])
def test_remaining_finance_native_brain_proof_and_response(native, stream, source, answer):
    response = native.client.post("/v1/chat/completions", json={
        "model": "simorgh", "code_first_only": True, "stream": stream,
        "messages": [{"role": "user", "content": source}],
    })
    assert response.status_code == 200 and not native.prepared
    packet = (json.loads(response.text.split("data: ", 1)[1].split("\n\n")[0])
              if stream else response.json())
    report = packet["simorgh_result"]
    assert report["verification"] == "verified"
    assert report["facts"]["result"] == answer.removesuffix("%")
    if answer.endswith("%"):
        assert report["facts"]["rate_unit"] == "percent"
    if not stream:
        assert packet["choices"][0]["message"]["content"] == answer
    trace = load_trace(report["run_id"], session_factory=native.factory)
    assert "code_verified" in trace.steps() and trace.steps()[-1] == "run_closed"
    assert "engine_invoked" not in trace.steps()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("source", [
 "loan payment with principal 201 EUR, annual nominal rate 12%, months 2",
 "قسط وام با اصل ۲۰۱ EUR، نرخ اسمی سالانه ۱۲ درصد، ماه ۲",
 "bereken lening termijnbedrag met hoofdsom 201 EUR, nominale jaarrente 12 procent, maanden 2",
])
def test_amortisation_native_original_brain_and_no_model(native,source,stream):
 response=native.client.post("/v1/chat/completions",json={"model":"simorgh","code_first_only":True,"stream":stream,"messages":[{"role":"user","content":source}]})
 assert response.status_code==200 and not native.prepared
 packet=json.loads(response.text.split("data: ",1)[1].split("\n\n")[0]) if stream else response.json()
 report=packet["simorgh_result"]
 assert report["verification"]=="verified" and report["facts"]["result"]=="102.01"
 assert report["facts"]["currency"]=="EUR" and report["facts"]["rate_basis"]=="nominal_annual_divided_by_12"
 assert report["facts"]["rounding_policy"]=="unrounded_model_no_fees"
 if not stream:assert packet["choices"][0]["message"]["content"]=="EUR 102.01"
 trace=load_trace(report["run_id"],session_factory=native.factory)
 assert "code_verified" in trace.steps() and trace.steps()[-1]=="run_closed" and "engine_invoked" not in trace.steps()
