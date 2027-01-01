"""Contract tests — provider-specific payload normalization at the boundary.

Proven live 2026-07-27: Moonshot kimi-k3 rejected a routed request with

    HTTP 400 {"error": {"message": "invalid temperature: only 0.6 is allowed
                         for this model"}}

because the executor forwarded the caller's generic temperature (0.2).
ExecutionRequest is provider-neutral by design, so the constraint belongs at
the executor boundary — not in the public contract, and not in the caller.
"""

from __future__ import annotations

import logging

import httpx
import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat.executors.openai_compat import OpenAICompatExecutor
from app.youtab_chat.executors.protocol import ExecutionRequest, ExecutorRuntimeError
from app.youtab_chat.schemas import ChatMessageOut


def _request(provider: str, variant: str, temperature: float = 0.2) -> ExecutionRequest:
    family = ModelFamily.QWEN if provider == "ollama" else ModelFamily.GLM
    return ExecutionRequest(
        model_identity=ModelIdentity(provider=provider, family=family, variant=variant),
        messages=[ChatMessageOut(id="m", thread_id="t", sequence=1, role="user", content="hi")],
        temperature=temperature,
    )


def _payload(provider: str, variant: str, *, stream: bool, temperature: float = 0.2) -> dict:
    ex = OpenAICompatExecutor(base_url="http://test")
    return ex._build_payload(_request(provider, variant, temperature), stream=stream)


@pytest.mark.parametrize("stream", [False, True])
def test_ct_k3_always_sends_temperature_0_6(stream):
    """Requirement 1 + 4: identical normalization on both payload paths."""
    assert _payload("moonshot", "kimi-k3", stream=stream)["temperature"] == 0.6


@pytest.mark.parametrize("requested", [0.0, 0.2, 0.7, 1.0, 2.0])
def test_ct_caller_temperature_never_reaches_k3(requested):
    """Requirement 2: whatever the caller asks for, K3 receives 0.6."""
    sent = _payload("moonshot", "kimi-k3", stream=False, temperature=requested)["temperature"]
    assert sent == 0.6
    if requested != 0.6:
        assert sent != requested


@pytest.mark.parametrize(
    "provider,variant",
    [
        ("openai", "gpt-4o"),
        ("deepseek", "deepseek-v4-flash"),
        ("ollama", "qwen3.5:9b"),
        # Sibling Moonshot model: the constraint is per-MODEL, not per-provider.
        ("moonshot", "kimi-k2.7-code"),
        ("moonshot", "kimi-k2.7-code-highspeed"),
    ],
)
def test_ct_other_engines_retain_the_requested_temperature(provider, variant):
    """Requirement 3: no collateral change to any other engine or sibling model."""
    assert _payload(provider, variant, stream=False, temperature=0.2)["temperature"] == 0.2


def test_ct_normalization_is_logged_not_silent(caplog):
    """Requirement 5: an override is announced, never applied invisibly."""
    with caplog.at_level(logging.WARNING):
        _payload("moonshot", "kimi-k3", stream=False, temperature=0.2)
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "payload_normalized" in blob
    assert "field=temperature" in blob
    assert "requested=0.2" in blob and "sent=0.6" in blob


def test_ct_no_log_when_the_value_already_matches(caplog):
    """Noise discipline: only a real change is worth a warning."""
    with caplog.at_level(logging.WARNING):
        _payload("moonshot", "kimi-k3", stream=False, temperature=0.6)
    assert "payload_normalized" not in "\n".join(r.getMessage() for r in caplog.records)


def test_ct_public_request_shape_stays_provider_neutral():
    """The caller's ExecutionRequest is untouched — normalization is boundary-only."""
    req = _request("moonshot", "kimi-k3", temperature=0.2)
    OpenAICompatExecutor(base_url="http://test")._build_payload(req, stream=False)
    assert req.temperature == 0.2, "the request object must not be mutated"


# ---------------------------------------------------------------------------
# Sanitized provider-error logging
# ---------------------------------------------------------------------------


def _run_execute(status: int, body: dict):
    import asyncio

    transport = httpx.MockTransport(lambda r: httpx.Response(status, json=body))
    ex = OpenAICompatExecutor(base_url="http://test", transport=transport)
    return asyncio.run(ex.execute(_request("moonshot", "kimi-k3")))


def test_ct_provider_error_type_and_message_are_logged(caplog):
    """The 400 reason must reach the log — its absence cost a debugging round."""
    body = {
        "error": {
            "type": "invalid_request_error",
            "message": "invalid temperature: only 0.6 is allowed for this model",
        }
    }
    with caplog.at_level(logging.WARNING), pytest.raises(ExecutorRuntimeError):
        _run_execute(400, body)
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "provider_error" in blob
    assert "status=400" in blob
    assert "invalid_request_error" in blob
    assert "only 0.6 is allowed" in blob


def test_ct_provider_error_log_carries_no_credential(caplog):
    """A09: the log must never contain a token, header or prompt."""
    body = {"error": {"type": "auth", "message": "bad key"}}
    with caplog.at_level(logging.WARNING), pytest.raises(ExecutorRuntimeError):
        _run_execute(401, body)
    blob = "\n".join(r.getMessage() for r in caplog.records).lower()
    for forbidden in ("authorization", "bearer", "api_key", "sk-"):
        assert forbidden not in blob


def test_ct_malformed_error_body_does_not_mask_the_failure(caplog):
    """A non-JSON body must still raise, and still log the status."""
    import asyncio

    transport = httpx.MockTransport(lambda r: httpx.Response(400, content=b"<html>nope"))
    ex = OpenAICompatExecutor(base_url="http://test", transport=transport)
    with caplog.at_level(logging.WARNING), pytest.raises(ExecutorRuntimeError):
        asyncio.run(ex.execute(_request("moonshot", "kimi-k3")))
    assert "status=400" in "\n".join(r.getMessage() for r in caplog.records)


def test_ct_error_reaching_the_user_still_carries_no_provider_detail():
    """The body is logged, never attached to the error the user surface sees."""
    body = {"error": {"type": "invalid_request_error", "message": "only 0.6 is allowed"}}
    with pytest.raises(ExecutorRuntimeError) as err:
        _run_execute(400, body)
    assert "0.6" not in str(err.value)
    assert err.value.kind == "http_error"
    assert err.value.http_status == 400
