"""The Brain↔Engine seam translates, and never leaks (ADR-0038 §3).

Two properties. First, every executor failure becomes a *classified* Brain
failure — an unclassified exception is how a broken turn reaches an outer
``except Exception`` and comes back as a plausible answer. Second, nothing a
provider says about itself escapes into the Brain's vocabulary or its logs.
"""

from __future__ import annotations

import pytest
from app.brain.contracts import FailureKind
from app.brain.engine_gateway import (
    EngineGateway,
    engine_ref,
    translate_executor_error,
)
from app.brain.errors import (
    BrainError,
    EngineEmptyResponse,
    EngineRejected,
    EngineUnreachable,
)
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat.executors.protocol import ExecutorRuntimeError

IDENTITY = ModelIdentity(provider="ollama", family=ModelFamily.QWEN_CODER, variant="qwen_coder_7b")


def _executor_error(kind: str, status: int | None = None) -> ExecutorRuntimeError:
    return ExecutorRuntimeError(
        provider="ollama", variant="qwen_coder_7b", kind=kind, http_status=status
    )


def test_engine_ref_is_stable_and_opaque():
    assert engine_ref(IDENTITY) == "ollama:qwen_coder_7b"


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("transport_error", EngineUnreachable),
        ("http_error", EngineRejected),
        ("empty_choices", EngineEmptyResponse),
        ("reasoning_without_answer", EngineEmptyResponse),
    ],
)
def test_known_executor_failures_map_to_named_brain_failures(kind, expected):
    translated = translate_executor_error(_executor_error(kind), "ollama:x")
    assert isinstance(translated, expected)


def test_an_unknown_executor_kind_is_still_classified():
    """A new upstream kind must surface as a failure, not slip through.

    Defaulting to ``EngineRejected`` is deliberate: an unrecognised failure is
    still a failure, and the alternative — letting it escape unmapped — is how
    a future executor change would silently become a successful-looking turn.
    """

    translated = translate_executor_error(_executor_error("some_future_kind"), "ollama:x")
    assert isinstance(translated, BrainError)
    assert translated.failure_kind is FailureKind.ENGINE_REJECTED


def test_translation_carries_the_status_but_not_the_body():
    """OWASP A09: taxonomy and status only.

    ``ExecutorRuntimeError`` already refuses to carry a body or a URL; this
    asserts the Brain layer does not add one back on the way through.
    """

    translated = translate_executor_error(_executor_error("http_error", 503), "ollama:x")
    assert translated.detail == "http_error:503"
    assert translated.engine_ref == "ollama:x"


async def test_execute_translates_a_streaming_provider_failure():
    class FailingExecutor:
        async def execute(self, request):
            raise _executor_error("transport_error")

        def stream(self, request):  # pragma: no cover - not used here
            raise NotImplementedError

    gateway = EngineGateway(lambda identity: FailingExecutor())

    with pytest.raises(EngineUnreachable):
        await gateway.execute(identity=IDENTITY, request=object())


async def test_a_blank_completion_is_a_failure_not_a_short_answer():
    """The distinction that keeps "the engine said nothing" visible."""

    class BlankExecutor:
        async def execute(self, request):
            class _R:
                content = "   "

            return _R()

        def stream(self, request):  # pragma: no cover
            raise NotImplementedError

    gateway = EngineGateway(lambda identity: BlankExecutor())

    with pytest.raises(EngineEmptyResponse):
        await gateway.execute(identity=IDENTITY, request=object())


def test_decision_records_substitution_explicitly():
    gateway = EngineGateway(lambda identity: None)
    decision = gateway.decision_for(
        identity=IDENTITY,
        sovereignty_class="local",
        selection_reason="governed_admission",
        substituted=True,
    )
    assert decision.engine_ref == "ollama:qwen_coder_7b"
    assert decision.substituted is True
