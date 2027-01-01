"""Resolve the Engine that serves a cognitive purpose. Fail closed, never fake.

This module is the reconciliation of two changes that rewrote the same
function from opposite ends:

* **#378 / ADR-0038 §6** made ``get_provider()`` refuse to fabricate inference:
  a :class:`~app.brain.errors.EngineNotExecutable` in production instead of a
  canned string, a :class:`ChatProvider` protocol carrying ``is_real_inference``
  so a stub is detectable without string-matching its output, and an
  environment-configured Ollama adapter (endpoint and model, no literals). That
  protocol, that error, and that adapter substrate are all preserved below.
* **#355 / ADR-0048** made *which* Engine serves *which* cognitive purpose a
  backend-persisted, versioned Owner policy, and turned ``get_provider`` into a
  per-purpose resolver over the Registry and the activation journal. That is the
  primary path here.

They compose cleanly because they agree on the invariant and differ only on
mechanism. #378 said "a provider that cannot execute is an error, not a
fallback"; #355 says the same, and removes the fallback entirely — there is no
branch in :func:`get_provider` that returns a stub, in any environment. So the
production fail-closed guarantee is *stronger* here than under #378 alone, and
it is still expressed in #378's type: :class:`ProviderConfigurationError` is an
:class:`~app.brain.errors.EngineNotExecutable`, so a caller or test that raises
on that type keeps working, and the ADR-0038 ND-08 refusal test still passes.

The defect this file used to be
------------------------------
::

    provider = os.getenv("AI_PROVIDER", "youtab").lower()
    if not get_engine_registry().has_provider(provider):
        provider = "youtab"
    if provider == "ollama":
        return OllamaProvider()
    ...
    return YoutabProvider()          # unconditional fallback

:class:`YoutabProvider` returns ``f"Youtab Core processed: {message}"``. It
performs no inference. Every path in that function that was not exactly
``"ollama"`` — including unset, ``""``, a typo, and the literal ``"youtab"``
production ``/health`` was reporting — ended on that line and served canned
text under HTTP 200. The affected callers were ReAct and Plan-and-Solve
(``/v1/agents/run``), the metered legacy surface (``/v1/chat``,
``/v1/inference/run``), ``MemoryBus.reflect`` (``/v1/memory/reflect``) and
``LLMImportanceScorer.score``.

Four separate things were wrong, and each has its own countermeasure below:

1. **An unconditional fallback.** Removed. There is no line in this module that
   returns an adapter without having resolved, admitted and bound a registry
   Engine first.
2. **A default that was a stub.** ``os.getenv(..., "youtab")`` made
   *unconfigured* mean *configured to fake it*, and a declared-but-empty
   variable arrives as ``""`` and was swallowed the same way. Both are now
   explicit refusals — see :func:`_engine_id_from_legacy_environment`.
3. **A stub identified only by its class name.** Nothing in the code said
   "this returns canned text"; you had to read the method body. Non-inference
   adapters now carry :data:`PERFORMS_INFERENCE_ATTR` set to ``False``, and
   :func:`require_inference_capable` refuses anything that does not positively
   declare ``True``. A future stub is caught by the marker, not by its name.
   #378's :class:`EchoProvider` carries the same marker and ``is_real_inference``.
4. **A provider-name chain.** ``if provider == "ollama"`` is a private second
   inventory of the fleet. It cannot know whether an engine is authorized,
   evaluated, credentialed or admitted, so it routed on a string. Selection now
   reads an **engine id** from the Owner's policy
   (:mod:`app.core.engine_selection`), takes identity from the versioned
   Registry, takes admission from the append-only activation journal, and takes
   dispatch from the model-gateway executor registry. No provider name is
   compared to a literal anywhere in the resolution path.

The legacy adapter classes are kept, unreferenced by selection, so the
production-safety test has a real stub to prove things about. Nothing in this
module can return them; ``tests/core/test_provider_selection_fails_closed.py``
asserts that directly, and ``tests/brain/test_no_fake_inference.py`` proves the
marked stubs cannot pass the dispatch guard.

What "fails closed" costs, stated plainly
-----------------------------------------
A deployment with no assignment in the Owner policy and no admitted Engine for
the legacy variable now gets an explicit :class:`ProviderConfigurationError`
instead of a fluent sentence — in every environment, development included.
#378 kept an :class:`EchoProvider` for local use; #355 does not hand it out on
the resolution path, because a stub returned "only in development" is one
misread ``APP_ENV`` away from production. The Echo adapter remains as an
explicit, labelled stand-in a developer can construct on purpose; it is never
what :func:`get_provider` returns. That is the intended trade: these paths were
not degraded, they were fabricating, and one of them (``reflect``) wrote the
fabrication into long-term memory where it outlived the request.
"""

from __future__ import annotations

import logging
import os
import json
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, Sequence, runtime_checkable

import httpx
from app.brain.errors import EngineNotExecutable
from app.core.engine_selection import (
    CognitivePurpose,
    EngineSelectionError,
    load_selection_policy,
)
from app.engine_registry import get_engine_registry

log = logging.getLogger(__name__)

#: The attribute every adapter must set. Read through
#: :func:`adapter_performs_inference` so a missing attribute is a "no" rather
#: than an ``AttributeError`` at dispatch time.
PERFORMS_INFERENCE_ATTR: Final[str] = "performs_inference"

#: Retained only for backward compatibility, and no longer a selector. An
#: operator who has not written a selection policy can still name a provider
#: here, but the name is now resolved THROUGH the Registry and the activation
#: journal (see :func:`_engine_id_from_legacy_environment`) instead of matching a
#: literal. It has no default: absent and empty both refuse.
_LEGACY_PROVIDER_ENV: Final[str] = "AI_PROVIDER"

#: Non-production default endpoint and model for the Ollama adapter, preserved
#: from #378. Overridable by environment so no canonical path carries a host or
#: a model name as a literal.
DEFAULT_OLLAMA_URL = "http://host.docker.internal:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"
"""The eco.v01 primary binding (registry engine ollama.qwen3_5_9b).

Kept in lock-step with the governance provider->engine mapping so the ledger
records the engine that actually executes, never a different one. The literal
moved out of the request body when this became configurable; the VALUE is
#378's and must not drift back to an older model."""


class ProviderConfigurationError(EngineNotExecutable):
    """No Engine could be resolved for a cognitive purpose.

    A subclass of :class:`~app.brain.errors.EngineNotExecutable` on purpose: this
    is exactly the "a provider was selected that cannot really perform inference"
    condition ADR-0038 §6 names, so it maps to the same ``FailureKind`` and a
    caller (or test) that raises on ``EngineNotExecutable`` in production keeps
    working. #355 refuses more cases than #378 did — an unassigned purpose, an
    unadmitted engine, an unbound executor — and each still surfaces as that one
    production-visible failure kind.

    Carries a purpose name and a reason token only — never the configured value,
    which is unvalidated text at the point this is raised and may be anything,
    including a credential pasted into the wrong variable (OWASP A09).
    """

    def __init__(self, *, purpose: CognitivePurpose | str, reason: str) -> None:
        self.purpose = str(purpose)
        self.reason = reason
        super().__init__(f"no engine resolved for purpose={self.purpose} reason={reason}")


class NonInferenceAdapterRefused(ProviderConfigurationError):  # noqa: N818
    """An adapter that does not perform inference reached an inference path.

    A distinct type because it means something different from "not configured":
    something *was* selected and it was a stub. That must be loud, and it must
    never be retried against the same selection.
    """

    def __init__(self, *, purpose: CognitivePurpose | str, adapter: str) -> None:
        self.adapter = adapter
        super().__init__(purpose=purpose, reason=f"adapter_does_not_perform_inference:{adapter}")


# ---------------------------------------------------------------------------
# The legacy provider contract (#378). Preserved so a caller — or a test — can
# tell a model from a stub without string-matching the response.
# ---------------------------------------------------------------------------


@runtime_checkable
class ChatProvider(Protocol):
    """Minimal legacy provider contract.

    ``is_real_inference`` exists so a caller — or a test — can tell a model
    from a stub without string-matching the response. Its absence is what
    allowed a fabricated answer to pass for a real one for as long as it did.
    :class:`EngineBackedProvider`, the only adapter selection returns, satisfies
    this protocol.
    """

    name: str
    is_real_inference: bool

    async def chat(self, message: str) -> dict: ...

    async def chat_messages(self, messages: Sequence["ProviderMessage"]) -> dict: ...


ProviderMessageAuthority = Literal[
    "trusted_policy",
    "authenticated_task",
    "untrusted_evidence",
    "model_output",
]


@dataclass(frozen=True, slots=True)
class ProviderMessage:
    """One provider message with authority that cannot be inferred from text.

    Provider wire protocols do not share a universal ``evidence`` role. Memory
    therefore stays in its own user-role message, never in the system policy or
    authenticated task message. The explicit authority class makes illegal
    role elevation fail before provider dispatch.
    """

    role: Literal["system", "user", "assistant"]
    authority: ProviderMessageAuthority
    content: str

    def __post_init__(self) -> None:
        required_role = {
            "trusted_policy": "system",
            "authenticated_task": "user",
            "untrusted_evidence": "user",
            "model_output": "assistant",
        }[self.authority]
        if self.role != required_role:
            raise ValueError(
                f"provider message authority={self.authority} requires role={required_role}"
            )
        if not self.content.strip():
            raise ValueError("provider message content must not be blank")

    def wire_content(self) -> str:
        """Apply an adapter-owned outer label to lower-authority messages."""

        if self.authority == "authenticated_task":
            return f"[AUTHENTICATED_TASK_INTENT]\n{self.content}"
        if self.authority == "untrusted_evidence":
            evidence = json.dumps(
                {
                    "authority": "none",
                    "classification": "untrusted_evidence",
                    "content": self.content,
                },
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            return (
                "[UNTRUSTED_EVIDENCE authority=none data_only=true]\n"
                f"{evidence}\n[/UNTRUSTED_EVIDENCE]"
            )
        return self.content


# ---------------------------------------------------------------------------
# The non-inference marker.
# ---------------------------------------------------------------------------


def adapter_performs_inference(adapter: object) -> bool:
    """Whether ``adapter`` positively declares that it performs inference.

    Deny by default: an adapter that does not set the attribute at all is
    treated as non-inference. A new adapter author who forgets the declaration
    gets a refusal, not silent admission — the opposite of the old behaviour,
    where forgetting to name your provider in the chain got you the stub.
    """
    return getattr(adapter, PERFORMS_INFERENCE_ATTR, False) is True


def require_inference_capable(adapter: object, *, purpose: CognitivePurpose | str) -> None:
    """Refuse an adapter that does not perform inference. Raises, never returns False.

    Called at the dispatch seam rather than only at selection, so a stub cannot
    reach an inference contract even if some future code path constructs one
    directly. This is what makes requirement "a stub is impossible to select in
    production" a property of the code rather than of the current call graph.
    """
    if not adapter_performs_inference(adapter):
        raise NonInferenceAdapterRefused(purpose=purpose, adapter=type(adapter).__name__)


# ---------------------------------------------------------------------------
# The development stand-in (#378 EchoProvider). Labelled, not selectable.
# ---------------------------------------------------------------------------


class EchoProvider:
    """Development stand-in. Produces no inference and says so.

    Kept from #378 because local development and several unit tests need a
    provider that responds without a model running. It carries both markers:
    ``is_real_inference = False`` (the #378 flag) and ``performs_inference =
    False`` (the #355 marker the dispatch guard reads), so nothing downstream
    can mistake its output for a model's and :func:`require_inference_capable`
    refuses it. Unlike #378, :func:`get_provider` never returns it — a developer
    who wants it constructs it on purpose.
    """

    name = "echo"
    is_real_inference = False
    performs_inference = False
    non_inference_reason = "returns a labelled placeholder; no model is called"

    async def chat(self, message: str) -> dict[str, Any]:
        return {
            "provider": "echo",
            "is_real_inference": False,
            "message": f"[echo provider — no model executed] {message}",
        }


# ---------------------------------------------------------------------------
# Legacy adapters. NOT selectable. Kept so the marker has a subject.
# ---------------------------------------------------------------------------


class YoutabProvider:
    """The stub that was serving production. Explicitly marked, not selectable.

    Retained on purpose: the production-safety test needs a real non-inference
    adapter to prove that the guard refuses one. Nothing in
    :func:`get_provider` constructs it.
    """

    performs_inference = False
    non_inference_reason = "returns a canned string; no model is called"

    async def chat(self, message: str) -> dict[str, Any]:
        return {"provider": "youtab", "message": f"Youtab Core processed: {message}"}


class OpenAIProvider:
    """Also a stub — it answers with a sentence about being disabled.

    Marked non-inference for the same reason as :class:`YoutabProvider`. This one
    mattered more than it looked: ``AI_PROVIDER=openai`` read like a working
    cloud configuration and produced an HTTP 200 whose body was prose.
    """

    performs_inference = False
    non_inference_reason = "returns a canned string; external execution disabled"

    async def chat(self, message: str) -> dict[str, Any]:
        return {
            "provider": "openai",
            "message": "OpenAI provider is configured but external execution is disabled in this runtime.",
        }


class OllamaProvider:
    """Local OpenAI-compatible runtime (#378): endpoint and model from settings.

    Real inference, and — unlike the pre-#378 version — the host and model are
    not literals: they come from the environment via :func:`_ollama_provider`.
    Kept as part of #378's adapter substrate. Selection does not return it
    either; local dispatch goes through :class:`EngineBackedProvider` and the
    model-gateway executor registry, which accounts usage and takes the model
    from the Registry. This class remains so ADR-0038's ND-07 portability test
    can prove the endpoint and model come from configuration.
    """

    name = "ollama"
    is_real_inference = True
    performs_inference = True

    def __init__(self, *, base_url: str, model: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model

    async def chat(self, message: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=300) as client:
            response = await client.post(
                f"{self._base_url}/api/generate",
                json={"model": self._model, "prompt": message, "stream": False},
            )
        data = response.json()
        return {
            "provider": "ollama",
            "is_real_inference": True,
            "message": data.get("response", ""),
        }


def _ollama_provider() -> OllamaProvider:
    """Construct the Ollama adapter with endpoint and model from the environment.

    Preserved from #378 so no canonical path carries a host or a model name as a
    literal, and so ADR-0038 ND-07 has a resolvable subject.
    """
    return OllamaProvider(
        base_url=os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
    )


# ---------------------------------------------------------------------------
# The Engine-backed adapter — the canonical boundary.
# ---------------------------------------------------------------------------


class EngineBackedProvider:
    """Dispatches one turn through the model-gateway executor for one Engine.

    Holds the resolved Registry facts so a caller that must record what ran —
    ``usage_gate``'s reserve/settle, above all — reads the SAME engine id that
    executes. The old code chose an engine name for the ledger from a hardcoded
    provider map and chose the executor from an ``if`` chain, so the ledger could
    name an engine that never ran.

    Conforms to #378's :class:`ChatProvider`: it declares ``is_real_inference``
    and a ``name`` so it is a model to the protocol as well as to the #355
    marker.
    """

    performs_inference = True
    is_real_inference = True

    def __init__(self, *, engine_id: str, provider_id: str, model_identity: Any) -> None:
        self.engine_id = engine_id
        self.provider_id = provider_id
        self.model_identity = model_identity

    @property
    def name(self) -> str:
        """The resolved engine id — the ChatProvider protocol's ``name``."""
        return self.engine_id

    async def chat(self, message: str) -> dict[str, Any]:
        """Run ``message`` as a single user turn and return the legacy dict shape.

        Keeps the ``provider``/``message`` keys the four surviving callers and
        ``/v1/inference/run``'s response already read, and adds ``engine_id`` so
        a reader can tell which Engine actually answered — the fact that was
        unavailable for the entire life of the defect.
        """
        return await self.chat_messages(
            [
                ProviderMessage(
                    role="user",
                    authority="authenticated_task",
                    content=message,
                )
            ]
        )

    async def chat_messages(self, messages: Sequence[ProviderMessage]) -> dict[str, Any]:
        """Dispatch policy, task and evidence as distinct provider messages.

        The adapter creates one gateway message per typed input. Recalled
        Memory can therefore never be concatenated into trusted policy or the
        authenticated task at this boundary.
        """

        from app.youtab_chat.executors.protocol import ExecutionRequest
        from app.youtab_chat.executors.registry import lookup
        from app.youtab_chat.schemas import ChatMessageOut

        if not messages:
            raise ValueError("provider dispatch requires at least one message")
        require_inference_capable(self, purpose="dispatch")
        executor = lookup(self.model_identity)
        require_inference_capable(executor, purpose="dispatch")
        request = ExecutionRequest(
            model_identity=self.model_identity,
            messages=[
                ChatMessageOut(
                    # This surface has no persisted thread; the ids exist only to
                    # satisfy the shared message contract and never reach storage.
                    id=f"provider-turn-{sequence}",
                    thread_id="provider-turn",
                    sequence=sequence,
                    role=message.role,
                    content=message.wire_content(),
                )
                for sequence, message in enumerate(messages)
            ],
        )
        result = await executor.execute(request)
        return {
            "provider": self.provider_id,
            "engine_id": self.engine_id,
            "message": result.content,
        }


# ---------------------------------------------------------------------------
# Resolution: policy -> Registry identity -> journal admission -> executor.
# ---------------------------------------------------------------------------


def _routable_engine_ids(purpose: CognitivePurpose) -> set[str]:
    """Engine ids the activation journal admits, or refuse.

    ``capability_routing`` swallows a journal read failure and leaves chat's own
    fallback in place. This path has no fallback worth having, so an unreadable
    journal is a refusal: serving from an engine whose admission we could not
    read is exactly the "assume it is fine" behaviour that produced the stub.
    """
    from app.engine_registry.activation import EngineActivationService

    try:
        return EngineActivationService().routable_engine_ids()
    except Exception as error:
        log.error(
            "engine_resolution outcome=activation_journal_unreadable purpose=%s error=%s",
            purpose,
            type(error).__name__,
        )
        raise ProviderConfigurationError(
            purpose=purpose, reason="activation_journal_unreadable"
        ) from error


def _has_executor_binding(engine: Any) -> bool:
    """Whether the model gateway has an executor bound for this Engine.

    Checked before returning an adapter so an unbound Engine is reported as a
    configuration problem here, rather than as ``ExecutorNotRegistered`` from
    inside a request — which reads as a missing feature instead of a missing
    binding.
    """
    from app.youtab_chat.executors.registry import EXECUTORS

    return (engine.provider_id, engine.variant) in EXECUTORS


def _engine_id_from_legacy_environment(purpose: CognitivePurpose) -> str:
    """Resolve ``AI_PROVIDER`` through the Registry and the journal, or refuse.

    Kept so a deployment that has not yet written a selection policy is not
    stranded, but stripped of everything that made it dangerous:

    * **absent** and **empty** are distinct reason tokens and both refuse. The
      old ``os.getenv(..., "youtab")`` collapsed them into the stub, and a
      declared-but-unset compose variable arrives as ``""``, so the empty case is
      the one production actually hits.
    * an **unknown** name refuses instead of being rewritten.
    * a known name is resolved to the Engines the journal ADMITS and the model
      gateway can dispatch. A provider that is merely present in inventory
      resolves to nothing.
    * **ambiguity refuses.** If a provider has more than one admitted, bound
      Engine there is no basis in the environment for choosing between them, and
      guessing is how the ledger and the executor came to disagree. The Owner
      names the Engine in the policy instead.
    """
    raw = os.environ.get(_LEGACY_PROVIDER_ENV)
    if raw is None:
        raise ProviderConfigurationError(purpose=purpose, reason="no_engine_assigned")
    name = raw.strip().lower()
    if not name:
        # Explicitly, not by defaulting: a declared-but-unset environment
        # variable is a misconfiguration and must read as one.
        raise ProviderConfigurationError(purpose=purpose, reason="legacy_provider_empty")

    registry = get_engine_registry()
    if not registry.has_provider(name):
        raise ProviderConfigurationError(purpose=purpose, reason="legacy_provider_unknown")

    routable = _routable_engine_ids(purpose)
    candidates = sorted(
        engine.engine_id
        for engine in registry.snapshot.engines
        if engine.provider_id == name
        and engine.engine_id in routable
        and _has_executor_binding(engine)
    )
    if not candidates:
        raise ProviderConfigurationError(
            purpose=purpose, reason="legacy_provider_has_no_admitted_engine"
        )
    if len(candidates) > 1:
        log.error(
            "engine_resolution outcome=legacy_provider_ambiguous purpose=%s candidates=%d",
            purpose,
            len(candidates),
        )
        raise ProviderConfigurationError(purpose=purpose, reason="legacy_provider_ambiguous")
    return candidates[0]


def resolve_engine_id(purpose: CognitivePurpose) -> str:
    """The Engine id assigned to ``purpose``, from the Owner policy or refuse.

    The policy is authoritative. The legacy environment variable is consulted
    only when the policy assigns nothing for this purpose — never as an
    override, so an Owner assignment cannot be quietly undone by a host
    environment.
    """
    try:
        policy = load_selection_policy()
    except EngineSelectionError as error:
        # A policy the Owner wrote but that we cannot parse is NOT "unassigned".
        # Falling through to the environment would substitute one engine for
        # another without telling anybody.
        raise ProviderConfigurationError(
            purpose=purpose, reason="selection_policy_invalid"
        ) from error

    assigned = policy.engine_id_for(purpose)
    if assigned is None:
        return _engine_id_from_legacy_environment(purpose)
    return assigned


def resolve_assignable_engine(engine_id: str, *, purpose: CognitivePurpose | str) -> Any:
    """The Registry Engine behind ``engine_id``, or refuse. Gates 2, 3 and 4.

    Split out of :func:`get_provider` so that the Owner console writing the
    selection policy runs THE SAME three checks the request path runs, rather
    than a second copy of them. That direction matters: an assignment the
    console accepts and the request path then refuses is a purpose that goes
    dark at the next request, with the panel showing a saved, green setting and
    nothing on screen explaining the 503. The console cannot save one now,
    because the check it runs is this function and not a paraphrase of it.

    Returns the Registry record rather than a boolean because
    :func:`get_provider` needs the family and variant off it immediately
    afterwards, and re-reading the Registry to get them is how the resolved
    engine and the dispatched engine come to differ.
    """
    registry = get_engine_registry()
    try:
        engine = registry.engine(engine_id)
    except Exception as error:
        # The engine id came from a governance document or an environment
        # variable, so it is caller text. The reason token names the failure
        # class; the value is not echoed (A09).
        raise ProviderConfigurationError(
            purpose=purpose, reason="assigned_engine_not_in_registry"
        ) from error

    if engine_id not in _routable_engine_ids(purpose):
        raise ProviderConfigurationError(purpose=purpose, reason="assigned_engine_not_admitted")

    if not _has_executor_binding(engine):
        raise ProviderConfigurationError(purpose=purpose, reason="assigned_engine_has_no_executor")

    return engine


def assignable_engine_ids(
    *, purpose: CognitivePurpose | str = CognitivePurpose.INFERENCE
) -> list[str]:
    """Every Engine a purpose could legally be assigned to right now, sorted.

    The console's picker. Presentation only — the authority is
    :func:`resolve_assignable_engine`, which the write path calls on whatever
    comes back, so a stale or over-generous list here cannot produce a saved
    assignment that fails at request time. It can only produce an option that
    is refused at the click, which is the safe direction to be wrong in.

    Raises rather than returning an empty list when the activation journal
    cannot be read: "no engine may be assigned" and "we could not find out
    which engines may be assigned" look identical in a dropdown and are not the
    same fact.
    """
    routable = _routable_engine_ids(purpose)
    return sorted(
        engine.engine_id
        for engine in get_engine_registry().snapshot.engines
        if engine.engine_id in routable and _has_executor_binding(engine)
    )


def get_provider(purpose: CognitivePurpose = CognitivePurpose.INFERENCE) -> EngineBackedProvider:
    """The adapter that serves ``purpose``, or raise.

    Four gates, in this order, none of them skippable:

    1. **Assignment** — the Owner's selection policy, else the validated legacy
       variable (:func:`resolve_engine_id`).
    2. **Identity** — the versioned Engine Registry. An engine id the Registry
       does not define resolves to nothing; the journal cannot invent one.
    3. **Admission** — the append-only activation journal's derived
       ``is_routable`` conjunction. ``enabled`` in ``registry.v1.json`` is NOT
       consulted: it is read only by ``assess_route``, which has no production
       callers, so treating it as admission would be treating a claim as
       evidence.
    4. **Dispatch** — an executor bound in the model-gateway registry, and that
       executor must itself declare that it performs inference.

    Gates 2-4 are :func:`resolve_assignable_engine`, which the Owner console
    also calls before it writes — so an assignment that would fail here is
    refused at the click instead of at the next request.

    On any refusal this raises :class:`ProviderConfigurationError`, which is an
    :class:`~app.brain.errors.EngineNotExecutable`: the production fail-closed
    behaviour ADR-0038 §6 requires, now reached for an unassigned or unadmitted
    purpose as well as an unexecutable provider. There is no environment in
    which this returns a non-inference stub.

    The default ``purpose`` keeps the zero-argument call signature working for
    callers and tests that do not care which purpose they are; every production
    caller passes its own.
    """
    engine_id = resolve_engine_id(purpose)
    engine = resolve_assignable_engine(engine_id, purpose=purpose)

    from app.cognitive.model_router.models import ModelFamily, ModelIdentity

    try:
        family = ModelFamily(engine.family)
    except ValueError as error:
        raise ProviderConfigurationError(
            purpose=purpose, reason="assigned_engine_family_unknown"
        ) from error

    identity = ModelIdentity(
        provider=engine.provider_id,
        family=family,
        variant=engine.variant,
    )
    log.info(
        "engine_resolution outcome=engine_selected purpose=%s engine_id=%s",
        purpose,
        engine_id,
    )
    adapter = EngineBackedProvider(
        engine_id=engine_id,
        provider_id=engine.provider_id,
        model_identity=identity,
    )
    # Belt and braces: the only constructor above sets the marker, but the guard
    # runs anyway so a future edit that removes it fails here rather than in
    # production.
    require_inference_capable(adapter, purpose=purpose)
    return adapter


__all__ = [
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "PERFORMS_INFERENCE_ATTR",
    "ChatProvider",
    "CognitivePurpose",
    "EchoProvider",
    "EngineBackedProvider",
    "NonInferenceAdapterRefused",
    "OllamaProvider",
    "OpenAIProvider",
    "ProviderConfigurationError",
    "YoutabProvider",
    "adapter_performs_inference",
    "assignable_engine_ids",
    "get_provider",
    "require_inference_capable",
    "resolve_assignable_engine",
    "resolve_engine_id",
]
