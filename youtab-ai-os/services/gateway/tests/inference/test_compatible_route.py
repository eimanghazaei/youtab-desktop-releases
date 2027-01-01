"""The public Runtime wire route retains exact admission and resource auth."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from app.auth.tokens import create_access_token
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.core.router import CognitivePurpose, ProviderConfigurationError
from app.inference import routes
from app.inference.schemas import ChatCompletionsRequest
from app.youtab_chat.executors.protocol import ExecutionResult, TokenFrame, UsageSnapshot
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

_MODEL = "openai.test_engine"
_BODY = {"model": _MODEL, "messages": [{"role": "user", "content": "hello"}]}


@pytest.mark.parametrize("tail", [
    [],
    [{"role": "user", "content": "interrupt"}],
    [
        {"role": "tool", "tool_call_id": "call-a", "content": "first"},
        {"role": "tool", "tool_call_id": "call-a", "content": "duplicate"},
    ],
])
@pytest.mark.parametrize("stream", [False, True])
def test_invalid_history_returns_422_before_admission_or_inference(monkeypatch, tail, stream):
    app = _app()
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: {
        "tenant_id": "tenant-a", "user_id": "user-a", "workspace_id": "workspace-a",
    }
    admit = Mock(side_effect=AssertionError("malformed history reached admission"))
    execute = AsyncMock(side_effect=AssertionError("malformed history reached inference"))
    start = AsyncMock(side_effect=AssertionError("malformed history reached stream"))
    monkeypatch.setattr(routes, "_admit_exact_engine", admit)
    monkeypatch.setattr(routes, "execute_compatible_inference", execute)
    monkeypatch.setattr(routes, "start_compatible_stream", start)
    proposal = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call-a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
    ]}
    response = TestClient(app).post("/v1/chat/completions", json={
        "model": _MODEL, "messages": [proposal, *tail], "stream": stream,
    })
    assert response.status_code == 422
    admit.assert_not_called()
    execute.assert_not_awaited()
    start.assert_not_awaited()


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(routes.router)
    return app


def _identity() -> ModelIdentity:
    return ModelIdentity(provider="openai", family=ModelFamily.OPENAI, variant="test-engine")


def _admitted_engine(*, tool_calling: bool = True, semantic_streaming: bool = True):
    return SimpleNamespace(
        engine_id=_MODEL,
        provider_id="openai",
        family="openai",
        variant="test-engine",
        capabilities=SimpleNamespace(
            tool_calling=tool_calling, semantic_streaming=semantic_streaming
        ),
    )


def test_legacy_path_and_new_path_share_existing_router() -> None:
    paths = {route.path: route for route in routes.router.routes}
    assert paths["/v1/inference/run"].endpoint is routes.inference_run
    assert paths["/v1/chat/completions"].endpoint is routes.inference_chat_completions
    old_dependencies = {dep.call for dep in paths["/v1/inference/run"].dependant.dependencies}
    new_dependencies = {dep.call for dep in paths["/v1/chat/completions"].dependant.dependencies}
    assert routes.require_api_key in old_dependencies
    assert routes.get_simorgh_principal in new_dependencies
    assert routes.require_api_key not in new_dependencies
    catalog_dependencies = {dep.call for dep in paths["/v1/models"].dependant.dependencies}
    assert routes.get_simorgh_principal in catalog_dependencies
    assert routes.require_api_key not in catalog_dependencies


def test_catalog_uses_same_exact_admission_as_completion(monkeypatch) -> None:
    app = _app()
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "workspace_id": "workspace-a",
    }
    monkeypatch.setattr(routes, "assignable_engine_ids", lambda **_kw: [_MODEL, "inactive.engine"])
    engine = _admitted_engine()

    def admit(engine_id, **_kw):
        if engine_id != _MODEL:
            raise ProviderConfigurationError(
                purpose=CognitivePurpose.INFERENCE, reason="assigned_engine_not_admitted"
            )
        return engine

    monkeypatch.setattr(routes, "resolve_assignable_engine", admit)
    monkeypatch.setattr(
        routes, "lookup", lambda _identity: SimpleNamespace(performs_inference=True)
    )
    response = TestClient(app).get("/v1/models")
    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": [{"id": _MODEL, "object": "model"}]}
    assert (
        routes._admit_exact_engine(ChatCompletionsRequest.model_validate(_BODY))[0] == _identity()
    )
    monkeypatch.setattr(
        routes,
        "execute_compatible_inference",
        AsyncMock(
            return_value=(
                ExecutionResult(content="ok", model_identity=_identity(), finish_reason="stop"),
                UsageSnapshot(),
            )
        ),
    )
    assert TestClient(app).post("/v1/chat/completions", json=_BODY).status_code == 200


def test_catalog_rejects_account_jwt_before_admission(monkeypatch) -> None:
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    monkeypatch.setattr(routes, "assignable_engine_ids", lambda **_kw: pytest.fail("auth bypass"))
    token, _ = create_access_token(
        user_id="user-a", username="alice", role="viewer", tenant_id="tenant-a"
    )
    response = TestClient(_app()).get("/v1/models", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_catalog_omits_messages_only_family(monkeypatch) -> None:
    app = _app()
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "workspace_id": "workspace-a",
    }
    monkeypatch.setattr(routes, "assignable_engine_ids", lambda **_kw: ["anthropic.claude"])
    monkeypatch.setattr(
        routes,
        "_admit_exact_engine_id",
        lambda _id: (SimpleNamespace(family="anthropic"), object(), object()),
    )
    assert TestClient(app).get("/v1/models").json()["data"] == []


def test_new_route_refuses_api_key_and_account_jwt_before_admission(monkeypatch) -> None:
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    monkeypatch.setattr(
        routes, "_admit_exact_engine", lambda _req: pytest.fail("admission preceded auth")
    )
    client = TestClient(_app())
    assert (
        client.post("/v1/chat/completions", json=_BODY, headers={"x-api-key": "legacy"}).status_code
        == 401
    )
    account_token, _ = create_access_token(
        user_id="user-a", username="alice", role="viewer", tenant_id="tenant-a"
    )
    assert (
        client.post(
            "/v1/chat/completions",
            json=_BODY,
            headers={"Authorization": f"Bearer {account_token}"},
        ).status_code
        == 401
    )


def test_missing_principal_binding_fails_closed_before_admission(monkeypatch) -> None:
    app = _app()
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: {
        "tenant_id": None,
        "user_id": "user-a",
    }
    monkeypatch.setattr(
        routes, "_admit_exact_engine", lambda _req: pytest.fail("admission preceded identity")
    )
    response = TestClient(app).post("/v1/chat/completions", json=_BODY)
    assert response.status_code == 401


def test_exact_model_id_uses_existing_registry_and_activation(monkeypatch) -> None:
    resolve = Mock(return_value=_admitted_engine())
    executor = SimpleNamespace(performs_inference=True)
    monkeypatch.setattr(routes, "resolve_assignable_engine", resolve)
    monkeypatch.setattr(routes, "lookup", lambda identity: executor)
    identity, bound = routes._admit_exact_engine(ChatCompletionsRequest.model_validate(_BODY))
    resolve.assert_called_once_with(_MODEL, purpose=CognitivePurpose.INFERENCE)
    assert identity == _identity()
    assert bound is executor


@pytest.mark.parametrize(
    "reason", ["assigned_engine_not_in_registry", "assigned_engine_not_admitted"]
)
def test_unknown_or_inactive_model_fails_closed(monkeypatch, reason: str) -> None:
    def refuse(*_args, **_kwargs):
        raise ProviderConfigurationError(purpose=CognitivePurpose.INFERENCE, reason=reason)

    monkeypatch.setattr(routes, "resolve_assignable_engine", refuse)
    with pytest.raises(HTTPException) as caught:
        routes._admit_exact_engine(ChatCompletionsRequest.model_validate(_BODY))
    assert caught.value.status_code == 404
    assert _MODEL not in str(caught.value.detail)


@pytest.mark.parametrize(
    "body,tool_calling,streaming",
    [
        (
            {
                **_BODY,
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
            },
            False,
            True,
        ),
        ({**_BODY, "stream": True}, True, False),
    ],
)
def test_unsupported_tool_or_stream_capability_fails_before_execution(
    monkeypatch, body, tool_calling, streaming
) -> None:
    monkeypatch.setattr(
        routes,
        "resolve_assignable_engine",
        lambda *_args, **_kwargs: _admitted_engine(
            tool_calling=tool_calling, semantic_streaming=streaming
        ),
    )
    monkeypatch.setattr(
        routes, "lookup", lambda _identity: SimpleNamespace(performs_inference=True)
    )
    with pytest.raises(HTTPException) as caught:
        routes._admit_exact_engine(ChatCompletionsRequest.model_validate(body))
    assert caught.value.status_code == 422


def test_authenticated_nonstream_uses_principal_identity_only(monkeypatch) -> None:
    app = _app()
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: {
        "tenant_id": "tenant-from-token",
        "user_id": "user-from-token",
        "workspace_id": "workspace-from-token",
        "organization_id": None,
        "session_id": "session-a",
    }
    executor = object()
    monkeypatch.setattr(routes, "_admit_exact_engine", lambda _req: (_identity(), executor))
    usage = UsageSnapshot()
    usage.record_provider_usage({"prompt_tokens": 3, "completion_tokens": 2})
    execute = AsyncMock(
        return_value=(
            ExecutionResult(content="answer", model_identity=_identity(), finish_reason="stop"),
            usage,
        )
    )
    monkeypatch.setattr(routes, "execute_compatible_inference", execute)
    response = TestClient(app).post("/v1/chat/completions", json=_BODY)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "answer"
    assert response.json()["usage"]["total_tokens"] == 5
    assert execute.await_args.kwargs == {
        "tenant_id": "tenant-from-token",
        "user_id": "user-from-token",
        "model_identity": _identity(),
        "executor": executor,
    }


@pytest.mark.parametrize("terminal", [True, False])
def test_stream_done_marker_requires_terminal_frame(monkeypatch, terminal: bool) -> None:
    app = _app()
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "workspace_id": "workspace-a",
        "organization_id": None,
        "session_id": "session-a",
    }
    monkeypatch.setattr(routes, "_admit_exact_engine", lambda _req: (_identity(), object()))

    async def frames():
        yield TokenFrame(delta="answer"), UsageSnapshot()
        if terminal:
            yield TokenFrame(done=True, finish_reason="stop"), UsageSnapshot()

    close_stream = AsyncMock()
    monkeypatch.setattr(
        routes,
        "start_compatible_stream",
        AsyncMock(return_value=(frames(), UsageSnapshot(), close_stream)),
    )
    response = TestClient(app).post("/v1/chat/completions", json={**_BODY, "stream": True})
    assert response.status_code == 200
    assert ("data: [DONE]" in response.text) is terminal
    assert close_stream.await_count >= 1


@pytest.mark.parametrize("proposal", [False, True])
def test_empty_terminal_is_not_success_but_tool_proposal_is(monkeypatch, proposal: bool) -> None:
    app = _app()
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "workspace_id": "workspace-a",
        "organization_id": None,
        "session_id": "session-a",
    }
    monkeypatch.setattr(routes, "_admit_exact_engine", lambda _req: (_identity(), object()))

    async def frames():
        if proposal:
            yield (
                TokenFrame(
                    tool_call_deltas=[
                        {
                            "index": 0,
                            "id": "call-a",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ]
                ),
                UsageSnapshot(),
            )
        yield (
            TokenFrame(done=True, finish_reason="tool_calls" if proposal else "stop"),
            UsageSnapshot(),
        )

    close_stream = AsyncMock()
    monkeypatch.setattr(
        routes,
        "start_compatible_stream",
        AsyncMock(return_value=(frames(), UsageSnapshot(), close_stream)),
    )
    response = TestClient(app).post("/v1/chat/completions", json={**_BODY, "stream": True})
    assert response.status_code == 200
    assert ("data: [DONE]" in response.text) is proposal
    assert ("tool_calls" in response.text) is proposal
    assert close_stream.await_count >= 1
