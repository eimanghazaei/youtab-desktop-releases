"""Independent format/schema checks use existing executor, never an LLM judge."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError
from app.inference.schemas import ChatCompletionsRequest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat.executors import openai_compat as compat
from app.youtab_chat.executors.protocol import ExecutionRequest, ExecutorRuntimeError
from app.youtab_chat.schemas import ChatMessageOut
from app.youtab_chat.schemas import ToolCall

SCHEMA = {"type": "json_schema", "json_schema": {
    "name": "invoice", "strict": True, "schema": {
        "type": "object", "properties": {"amount": {"$ref": "#/$defs/amount"}},
        "required": ["amount"], "additionalProperties": False,
        "$defs": {"amount": {"type": "integer", "minimum": 0}},
    },
}}


def request(fmt):
    return ExecutionRequest(model_identity=ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen_coder_7b"),
        messages=[ChatMessageOut(id="u", thread_id="t", sequence=0, role="user", content="Return JSON")],
        response_format=fmt)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fmt,text,valid", [
    ({"type": "text"}, "ordinary answer", True),
    ({"type": "json_object"}, '{"ok":true}', True),
    ({"type": "json_object"}, '[1,2]', False),
    ({"type": "json_object"}, '{"x":1,"x":2}', False),
    ({"type": "json_object"}, '{"x":NaN}', False),
    ({"type": "json_object"}, 'not JSON', False),
    (SCHEMA, '{"amount":4}', True),
    (SCHEMA, '{"amount":"4"}', False),
    (SCHEMA, '{"amount":-1}', False),
    (SCHEMA, '{"amount":4,"extra":1}', False),
])
def test_actual_executor_checks_format_before_success(monkeypatch, stream, fmt, text, valid):
    engine = SimpleNamespace(capabilities=SimpleNamespace(structured_output=True))
    monkeypatch.setattr(compat, "get_engine_registry", lambda: SimpleNamespace(engine_for=lambda *a: engine))
    monkeypatch.setenv("SIMORGH_LOCAL_MODEL_ORIGINS", "http://127.0.0.1:11434")
    sent, frames = [], []
    def transport(req):
        sent.append(json.loads(req.content))
        if stream:
            chunks = [{"choices": [{"delta": {"content": text}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]}]
            return httpx.Response(200, text=''.join('data: '+json.dumps(c)+'\n\n' for c in chunks), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
    async def run():
        executor = compat.OpenAICompatExecutor(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(transport))
        if stream:
            async for frame in executor.stream(request(fmt)):
                frames.append(frame)
        else:
            return await executor.execute(request(fmt))
    if valid:
        result = asyncio.run(run())
        assert (frames[-1].done if stream else result.content == text)
    else:
        with pytest.raises(ExecutorRuntimeError, match="structured_output_invalid"):
            asyncio.run(run())
        assert not any(f.done for f in frames)
    assert sent[0]["response_format"] == fmt


@pytest.mark.parametrize("schema", [
    {"$ref": "http://127.0.0.1/private"}, {"$ref": "file:///secret"},
    {"$dynamicRef": "https://untrusted/schema"}, {"type": "invalid"},
])
def test_unsafe_or_invalid_schema_refused_before_inference(schema):
    with pytest.raises(ValidationError):
        ChatCompletionsRequest.model_validate({"model": "test", "messages": [{"role": "user", "content": "JSON"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "test", "schema": schema}}})


def test_unsupported_engine_does_not_dispatch_structured_request(monkeypatch):
    engine = SimpleNamespace(capabilities=SimpleNamespace(structured_output=False))
    monkeypatch.setattr(compat, "get_engine_registry", lambda: SimpleNamespace(engine_for=lambda *a: engine))
    sent = []
    executor = compat.OpenAICompatExecutor(base_url="http://fixture", transport=httpx.MockTransport(lambda req: sent.append(req)))
    with pytest.raises(ExecutorRuntimeError, match="structured_output_unsupported"):
        asyncio.run(executor.execute(request({"type": "json_object"})))
    assert sent == []


def test_ref_looking_example_data_is_not_treated_as_external_schema():
    value = ChatCompletionsRequest.model_validate({"model": "test", "messages": [{"role": "user", "content": "JSON"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "test", "schema": {
            "type": "object", "examples": [{"$ref": "https://example.invalid"}],
        }}}})
    assert value.response_format.json_schema.schema_body["examples"]


def test_tool_only_proposal_is_not_mistaken_for_missing_structured_answer():
    call = ToolCall(id="c", function={"name": "lookup", "arguments": "{}"})
    compat.OpenAICompatExecutor._validate_response_content(request({"type": "json_object"}), "", [call])
