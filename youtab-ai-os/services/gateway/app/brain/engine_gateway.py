"""The only seam between Simorgh and a replaceable Engine (ADR-0038 §3).

Everything an Engine can do to the Brain passes through here, and it arrives
in the Brain's vocabulary rather than the provider's. That is the mechanism
behind the invariant: a provider's wire format, prompt convention or error
string cannot become the system's behaviour, because it is translated at a
single typed boundary before the Brain ever sees it.

This gateway deliberately reuses the existing provider-neutral executor
registry (``app.youtab_chat.executors``) instead of adding a third execution
stack. Admitting a new Engine stays a registry entry.

What the gateway must never do:

* hard-code a provider, model, host or port — those come from the resolved
  ``ModelIdentity`` and from settings;
* let an executor exception escape unclassified — an unclassified failure is
  how a broken turn becomes a plausible-looking answer;
* log a prompt, a response body, an endpoint or a credential (OWASP A09).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence
from typing import Protocol

from app.brain.contracts import BrainContext, BrainDecision
from app.brain.errors import (
    EngineEmptyResponse,
    EngineRejected,
    EngineUnreachable,
)
from app.cognitive.model_router.models import ModelIdentity
from app.youtab_chat.executors.protocol import (
    ExecutionRequest,
    ExecutorProtocol,
    ExecutorRuntimeError,
    TokenFrame,
)
from app.youtab_chat.schemas import ChatMessageOut, ReasoningEffort

log = logging.getLogger(__name__)


#: Executor failure taxonomy → Brain failure taxonomy.
#:
#: An unmapped kind becomes ``EngineRejected`` rather than being swallowed:
#: a new executor kind added upstream must surface as a classified Brain
#: failure, never as a silent success.
_KIND_TO_BRAIN_ERROR: dict[str, type[Exception]] = {
    "transport_error": EngineUnreachable,
    "http_error": EngineRejected,
    "empty_choices": EngineEmptyResponse,
    "reasoning_without_answer": EngineEmptyResponse,
}


def engine_ref(identity: ModelIdentity) -> str:
    """A stable provenance string for an Engine.

    Opaque to the Brain: recorded for trace and provenance, never parsed to
    derive behaviour. Parsing it would reintroduce the provider coupling this
    gateway exists to remove.
    """

    return f"{identity.provider}:{identity.variant}"


class EngineResolver(Protocol):
    """Resolves a ``ModelIdentity`` to something that can execute it."""

    def __call__(self, identity: ModelIdentity) -> ExecutorProtocol: ...


class EngineGateway:
    """Typed Brain→Engine boundary.

    Construction takes a resolver rather than reaching for a module-level
    registry, so a test can substitute an Engine without monkey-patching
    global state — the same seam the engine-replacement tests use to prove
    identity and memory continuity across two different Engines.
    """

    def __init__(self, resolver: EngineResolver) -> None:
        self._resolver = resolver

    # -- request normalisation ---------------------------------------------

    def build_request(
        self,
        *,
        identity: ModelIdentity,
        messages: Sequence[ChatMessageOut],
        reasoning_effort: ReasoningEffort = "none",
    ) -> ExecutionRequest:
        """Normalise a Brain-assembled turn into the provider-neutral shape.

        Token budgeting already lives inside ``ExecutionRequest``'s validator,
        so it applies to every Engine identically rather than per adapter.
        """

        return ExecutionRequest(
            model_identity=identity,
            messages=list(messages),
            reasoning_effort=reasoning_effort,
        )

    def decision_for(
        self,
        *,
        identity: ModelIdentity,
        sovereignty_class: str,
        selection_reason: str,
        substituted: bool = False,
    ) -> BrainDecision:
        """Record which Engine is serving the turn, and why."""

        return BrainDecision(
            engine_ref=engine_ref(identity),
            sovereignty_class=sovereignty_class,
            selection_reason=selection_reason,
            substituted=substituted,
        )

    # -- invocation --------------------------------------------------------

    async def stream(
        self,
        *,
        identity: ModelIdentity,
        request: ExecutionRequest,
    ) -> AsyncIterator[TokenFrame]:
        """Stream an Engine's frames, translating failure on the way out.

        The translation happens around the whole iteration, not only around
        the first frame: a provider that dies at token 400 must still produce
        a classified Brain failure rather than a truncated "successful" turn.
        """

        executor = self._resolver(identity)
        ref = engine_ref(identity)
        try:
            async for frame in executor.stream(request):
                yield frame
        except ExecutorRuntimeError as exc:
            raise self._translate(exc, ref) from exc

    async def execute(
        self,
        *,
        identity: ModelIdentity,
        request: ExecutionRequest,
    ) -> str:
        """Run an Engine to completion and return normalised content."""

        executor = self._resolver(identity)
        ref = engine_ref(identity)
        try:
            result = await executor.execute(request)
        except ExecutorRuntimeError as exc:
            raise self._translate(exc, ref) from exc

        content = (result.content or "").strip()
        if not content:
            # A blank completion is a failure with a name, not a short answer.
            raise EngineEmptyResponse("engine returned no content", engine_ref=ref)
        return content

    # -- failure translation -----------------------------------------------

    @staticmethod
    def _translate(exc: ExecutorRuntimeError, ref: str) -> Exception:
        return translate_executor_error(exc, ref)


def translate_executor_error(exc: ExecutorRuntimeError, ref: str) -> Exception:
    """Executor failure → classified Brain failure.

    Module-level because the chat surface streams frames itself and therefore
    catches ``ExecutorRuntimeError`` in its own generator; it needs the same
    translation the gateway applies, and two translation tables would be one
    too many.
    """

    error_cls = _KIND_TO_BRAIN_ERROR.get(exc.kind, EngineRejected)
    # Status code only. Never the body, never the URL (OWASP A09).
    detail = exc.kind
    if exc.http_status is not None:
        detail = f"{exc.kind}:{exc.http_status}"
    log.warning("brain engine failure engine=%s kind=%s", ref, exc.kind)
    return error_cls(detail, engine_ref=ref)


def context_is_engine_agnostic(context: BrainContext) -> bool:
    """True when a context carries no Engine binding.

    Used by the contract tests as an executable statement of the ADR-0038 §4
    invariant: the same assembled context must be servable by any Engine, so
    it must not contain one.
    """

    return "engine" not in context.model_dump(mode="json")


__all__ = [
    "EngineGateway",
    "EngineResolver",
    "context_is_engine_agnostic",
    "engine_ref",
    "translate_executor_error",
]
