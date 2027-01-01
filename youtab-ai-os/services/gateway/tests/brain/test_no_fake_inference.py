"""No production path may fabricate inference (ADR-0038 §6).

Before this change ``get_provider()`` returned, by default, for every caller
including the agent reasoning strategies::

    {"provider": "youtab", "message": f"Youtab Core processed: {message}"}

A string formatter wearing a provider's shape. A ReAct loop driven by it can
never emit a parseable ``Action:`` and exhausts its turns against its own echo,
and an operator whose real engine was misconfigured would see confident
answers rather than an alarm.

The rule these tests pin: a provider that cannot execute is an error, in
production and everywhere else. #378 kept a development stub fallback; #355
(ADR-0048) removed it — ``get_provider`` never returns a stub in any
environment, because a stub returned "only in development" is one misread
``APP_ENV`` from production. A stub still exists as a labelled, unselectable
subject, and it must be identifiable as one — through its ``performs_inference``
marker — without string-matching its output.
"""

from __future__ import annotations

import pytest
from app.brain.errors import EngineNotExecutable
from app.core import router as router_module
from app.core.settings import reset_settings


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch):
    """Settings are cached process-wide; each case needs its own environment."""

    monkeypatch.delenv("AI_PROVIDER", raising=False)
    reset_settings()
    yield
    reset_settings()


def test_echo_provider_declares_that_it_is_not_a_model():
    """The flag that makes a stub detectable without inspecting its text."""

    assert router_module.EchoProvider.is_real_inference is False
    assert router_module.OllamaProvider.is_real_inference is True


async def test_echo_output_is_labelled_rather_than_disguised():
    result = await router_module.EchoProvider().chat("hello")
    assert result["is_real_inference"] is False
    assert "no model executed" in result["message"]
    assert (
        "Youtab Core processed" not in result["message"]
    ), "the old phrasing read like a real product response"


def test_production_refuses_a_provider_that_cannot_execute(monkeypatch):
    """The alarm an operator gets instead of a confident fabricated answer."""

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AI_PROVIDER", "youtab")
    # A production Settings object refuses to materialise with placeholder
    # secrets (ADR-0003 / OWASP A05), so the environment has to be otherwise
    # valid for this test to reach the provider check it is actually about.
    monkeypatch.setenv("JWT_SECRET", "test-only-not-a-placeholder-value")
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://youtab:test-only-password@postgres:5432/youtab_ai"
    )
    reset_settings()

    with pytest.raises(EngineNotExecutable):
        router_module.get_provider()


def test_even_development_never_hands_out_a_stub(monkeypatch):
    """#355 removes the development stub fallback #378 kept.

    A stub returned "only in development" is one misread ``APP_ENV`` from
    production. With nothing assigned in the Owner policy and ``AI_PROVIDER``
    naming a provider with no admitted, executor-bound Engine, resolution refuses
    in local exactly as it would in production. The refusal is a
    :class:`ProviderConfigurationError`, which is an ``EngineNotExecutable``. The
    Echo stand-in remains available to construct explicitly, but
    ``get_provider`` never returns it.
    """

    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("AI_PROVIDER", "youtab")
    reset_settings()

    with pytest.raises(EngineNotExecutable):
        router_module.get_provider()
    with pytest.raises(router_module.ProviderConfigurationError):
        router_module.get_provider()

    # The labelled stand-in is still there for explicit local use, still marked.
    assert router_module.EchoProvider().is_real_inference is False


def test_ollama_endpoint_and_model_come_from_the_environment(monkeypatch):
    """No canonical path carries a host or a model name as a literal."""

    monkeypatch.setenv("OLLAMA_URL", "http://192.0.2.10:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "some-other-model")

    provider = router_module._ollama_provider()

    assert provider._base_url == "http://192.0.2.10:11434"
    assert provider._model == "some-other-model"


def test_the_fabricating_providers_are_marked_and_unselectable():
    """#378 deleted these classes; #355 keeps them as marked, unselectable subjects.

    Either mechanism forbids a fabricating provider from serving inference. #355
    removes them from the resolution path (nothing in ``get_provider`` returns
    them) and keeps them present so its dispatch guard has a real stub to refuse.
    Here they are present but declare ``performs_inference = False`` and are
    refused by :func:`require_inference_capable`, so a reinstated fallback that
    handed one out could still never call it.
    """

    for stub_cls in (router_module.YoutabProvider, router_module.OpenAIProvider):
        stub = stub_cls()
        assert router_module.adapter_performs_inference(stub) is False
        with pytest.raises(router_module.NonInferenceAdapterRefused):
            router_module.require_inference_capable(stub, purpose="inference")


def test_fabricated_text_lives_only_in_marked_non_inference_adapters():
    """Belt and braces on the *code*: the canned literals may exist (#355 keeps
    the stub subjects), but only inside a class that declares
    ``performs_inference = False``, and never in a module-level resolution or
    dispatch function. A copy-paste revival on the selection path, or a
    fabricating adapter that forgot the marker, fails here — a check a plain
    substring scan of the module (whose docstring quotes the history on purpose)
    could not make.
    """

    import ast
    import inspect

    literals = (
        "Youtab Core processed",
        "external execution is disabled in this runtime",
    )
    tree = ast.parse(inspect.getsource(router_module))

    def carries_literal(node: ast.AST) -> bool:
        return any(
            isinstance(sub, ast.Constant)
            and isinstance(sub.value, str)
            and any(literal in sub.value for literal in literals)
            for sub in ast.walk(node)
        )

    def declares_non_inference(cls: ast.ClassDef) -> bool:
        for statement in cls.body:
            targets = statement.targets if isinstance(statement, ast.Assign) else []
            for target in targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "performs_inference"
                    and isinstance(statement.value, ast.Constant)
                    and statement.value.value is False
                ):
                    return True
        return False

    # No module-level function (the resolution and dispatch path) may carry it.
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            assert not carries_literal(
                node
            ), f"{node.name} carries fabricated text on the resolution path"

    # Every class that carries it must declare it does not perform inference.
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and carries_literal(node):
            assert declares_non_inference(
                node
            ), f"{node.name} carries fabricated text without performs_inference = False"
