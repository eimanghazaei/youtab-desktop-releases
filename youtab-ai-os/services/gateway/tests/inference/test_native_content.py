"""Native text/image shapes stay ordered; unsafe/unsupported media fail closed."""
from types import SimpleNamespace
import pytest
from pydantic import ValidationError
from app.inference.schemas import ChatCompletionsRequest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat.executors import openai_compat as compat
from app.youtab_chat.executors.protocol import ExecutionRequest, ExecutorRuntimeError
from app.youtab_chat import governed_execution as governed

PNG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aT2kAAAAASUVORK5CYII='
PARTS = [{"type": "text", "text": "Before"}, {"type": "image_url", "image_url": {"url": PNG, "detail": "high"}}, {"type": "text", "text": "After"}]
IDENTITY = ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen_coder_7b")


def wire(parts=PARTS):
    return ChatCompletionsRequest.model_validate({"model": "test", "messages": [{"role": "user", "content": parts}]})


@pytest.mark.parametrize("stream", [False, True])
def test_image_and_text_order_and_details_reach_exact_payload(monkeypatch, stream):
    engine = SimpleNamespace(capabilities=SimpleNamespace(modalities=("text", "image")))
    monkeypatch.setattr(compat, "get_engine_registry", lambda: SimpleNamespace(engine_for=lambda *a: engine))
    messages = wire().to_chat_messages()
    req = ExecutionRequest(model_identity=IDENTITY, messages=messages)
    payload = compat.OpenAICompatExecutor(base_url="http://fixture")._build_payload(req, stream=stream)
    assert payload["messages"][0] == {"role": "user", "content": PARTS}
    assert messages[0].content == "BeforeAfter"
    assert "content_parts" not in messages[0].model_dump()


@pytest.mark.parametrize("bad", [
    [{"type": "image_url", "image_url": {"url": "https://untrusted/image.png"}}],
    [{"type": "image_url", "image_url": {"url": "file:///private"}}],
    [{"type": "image_url", "image_url": {"url": "data:image/svg+xml;base64,AA=="}}],
    [{"type": "image_url", "image_url": {"url": "data:image/png;base64,!!"}}],
    [{"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}],
    [],
    [PARTS[1]] * 9,
])
def test_unsupported_or_unsafe_content_is_not_silently_flattened(bad):
    with pytest.raises(ValidationError):
        wire(bad)


def test_text_only_parts_preserve_original_boundaries():
    value = wire([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}])
    req = ExecutionRequest(model_identity=IDENTITY, messages=value.to_chat_messages())
    result = compat.OpenAICompatExecutor._build_openai_messages(req)
    assert result[0]["content"] == [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]


def test_image_modality_refusal_precedes_quota_and_provider(monkeypatch):
    engine = SimpleNamespace(capabilities=SimpleNamespace(modalities=("text",)))
    registry = lambda: SimpleNamespace(engine_for=lambda *a: engine)
    monkeypatch.setattr(governed, "get_engine_registry", registry)
    monkeypatch.setattr(compat, "get_engine_registry", registry)
    reserves = []
    monkeypatch.setattr(governed, "reserve_turn", lambda *a, **k: reserves.append(k))
    messages = wire().to_chat_messages()
    with pytest.raises(ValueError, match="preserve images"):
        governed.GovernedExecution.prepare(executor=object(), model_identity=IDENTITY,
            messages=messages, tenant_id="t", actor_user_id="u", thread_id=None, session_factory=lambda: None)
    assert reserves == []
    with pytest.raises(ExecutorRuntimeError, match="image_modality_unsupported"):
        compat.OpenAICompatExecutor(base_url="http://fixture")._build_payload(
            ExecutionRequest(model_identity=IDENTITY, messages=messages), stream=False)
