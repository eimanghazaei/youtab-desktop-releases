"""Resolve a cognitive purpose to an admitted, capable Engine — provider-neutral.

ADR-0048 requires that selection resolve a purpose to an admitted Engine "through
a typed capability lookup that honors the ADR-0038 gateway and the ADR-0037 fleet
admission", with NO provider-name branch in business logic, and that "a purpose
with no admitted Engine is a visible refusal, and a configured fallback is applied
only when it too is admitted".

Why this lives beside the policy and not in ``app.core.router``
--------------------------------------------------------------
``router.resolve_assignable_engine`` already does the provider-neutral part of
the request path — Registry identity, activation-journal admission, executor
binding — and this module REUSES those exact primitives rather than copying them.
What it adds is the one thing that path does not do: a per-purpose CAPABILITY
gate, so an embedding purpose cannot be served by a text-only Engine that is
otherwise perfectly admitted. ``router`` is owned by another change set; this
resolver is the in-scope home for the capability layer ADR-0048 introduces.

The capability requirement is data, not a branch
------------------------------------------------
:data:`PURPOSE_CAPABILITY` maps each purpose to a predicate over the Engine's
:class:`~app.engine_registry.contracts.CapabilityManifest`. Provider identity
never appears here or anywhere in resolution — it is read off the admitted Engine
and returned as a property, exactly as ADR-0048 demands. This is what a mutation
test asserts: renaming a provider changes nothing, because nothing tests for one.

Fail visible, never a stub
--------------------------
Every refusal raises :class:`SelectionResolutionError` with a stable reason token
and the ordered list of candidates that were tried and why each was rejected.
Nothing here substitutes a stub or fabricates an answer; an unresolved purpose is
a refusal a caller can see, which is the whole point of the decision ADR-0048
records.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from app.core.engine_selection import (
    CognitivePurpose,
    EngineSelectionError,
    EngineSelectionPolicy,
    load_selection_policy,
)
from pydantic import BaseModel, ConfigDict

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The typed capability requirement per purpose. No provider name appears here.
# ---------------------------------------------------------------------------


def _has_modality(*wanted: str) -> Callable[[Any], bool]:
    def check(manifest: Any) -> bool:
        modalities = {str(m) for m in getattr(manifest, "modalities", ())}
        return any(w in modalities for w in wanted)

    return check


def _has_extension(*wanted: str) -> Callable[[Any], bool]:
    def check(manifest: Any) -> bool:
        ids = {str(getattr(e, "extension_id", "")) for e in getattr(manifest, "extensions", ())}
        return any(w in ids for w in wanted)

    return check


#: purpose -> predicate over the Engine's capability manifest. A purpose is
#: eligible for an Engine only when its predicate holds. Text-shaped cognitive
#: work needs the ``text`` modality; embedding/voice/multimodal need their own
#: modality; reranking needs a declared native extension.
PURPOSE_CAPABILITY: dict[CognitivePurpose, Callable[[Any], bool]] = {
    CognitivePurpose.INFERENCE: _has_modality("text"),
    CognitivePurpose.AGENT_REASONING: _has_modality("text"),
    CognitivePurpose.REASONING: _has_modality("text"),
    CognitivePurpose.MEMORY_REFLECTION: _has_modality("text"),
    CognitivePurpose.MEMORY_IMPORTANCE: _has_modality("text"),
    CognitivePurpose.EMBEDDING: _has_modality("embedding"),
    CognitivePurpose.MULTIMODAL: _has_modality("image", "audio", "video"),
    CognitivePurpose.VOICE: _has_modality("audio"),
    CognitivePurpose.RERANKER: _has_extension("reranker", "rerank"),
    CognitivePurpose.VERIFICATION: _has_modality("text"),
    CognitivePurpose.MEMORY_CLAIM_EXTRACTION: _has_modality("text"),
}

#: The human sentence naming what a purpose needs — for a refusal a person reads.
CAPABILITY_LABEL: dict[CognitivePurpose, str] = {
    CognitivePurpose.INFERENCE: "the text modality",
    CognitivePurpose.AGENT_REASONING: "the text modality",
    CognitivePurpose.REASONING: "the text modality",
    CognitivePurpose.MEMORY_REFLECTION: "the text modality",
    CognitivePurpose.MEMORY_IMPORTANCE: "the text modality",
    CognitivePurpose.EMBEDDING: "the embedding modality",
    CognitivePurpose.MULTIMODAL: "an image, audio or video modality",
    CognitivePurpose.VOICE: "the audio modality",
    CognitivePurpose.RERANKER: "a reranker native extension",
    CognitivePurpose.VERIFICATION: "the text modality",
    CognitivePurpose.MEMORY_CLAIM_EXTRACTION: "the text modality",
}


def engine_satisfies(purpose: CognitivePurpose, manifest: Any) -> bool:
    """Whether an Engine's capability manifest can serve ``purpose``.

    The typed capability lookup ADR-0048 requires. Reads modalities and native
    extensions only; it never consults the provider id, so a provider rename
    cannot change the answer.
    """
    predicate = PURPOSE_CAPABILITY.get(purpose)
    if predicate is None:  # pragma: no cover - every purpose is mapped above
        return False
    return bool(predicate(manifest))


def capability_label(purpose: CognitivePurpose) -> str:
    """The capability ``purpose`` requires, phrased for a refusal message."""
    return CAPABILITY_LABEL.get(purpose, "the required capability")


#: What each resolution refusal token means to an operator. Held here so the
#: readback and any front end say the same sentence for the same fact.
RESOLUTION_DETAIL: dict[str, str] = {
    "no_engine_assigned": (
        "no engine is assigned to this purpose and it has no admitted fallback, "
        "so it is refused at every request rather than served by a stub."
    ),
    "no_admitted_capable_engine": (
        "neither the assigned engine nor any fallback is currently admitted, "
        "bound and capable of this purpose, so it is a visible refusal."
    ),
    "not_in_registry": "the Engine Registry does not define that engine id.",
    "not_admitted": (
        "that engine is defined but not admitted by the activation journal, so a "
        "fallback is not applied to it and it cannot serve the purpose."
    ),
    "no_executor": (
        "that engine is admitted but the model gateway has no executor bound for "
        "it, so a request would fail at dispatch."
    ),
    "capability_mismatch": ("that engine does not declare the capability this purpose requires."),
    "selection_policy_invalid": (
        "the selection policy file exists but violates its contract; resolution "
        "fails closed rather than guessing what was meant."
    ),
    "activation_journal_unreadable": (
        "the activation journal could not be read, so admission cannot be checked "
        "and resolution refuses rather than assuming an engine is admitted."
    ),
}


def resolution_detail(reason: str) -> str:
    """The operator-facing sentence for a reason token, or the token itself."""
    return RESOLUTION_DETAIL.get(reason, reason)


class SelectionResolutionError(RuntimeError):
    """A purpose could not be resolved to an admitted, capable Engine.

    Carries a stable reason token and the ordered candidates that were tried,
    never a fabricated fallback. The value that failed is a fleet identity by the
    time it reaches here (it came from the policy and the Registry), so unlike the
    write path this may name it.
    """

    def __init__(
        self,
        *,
        purpose: CognitivePurpose | str,
        reason: str,
        tried: tuple[dict[str, Any], ...] = (),
    ) -> None:
        self.purpose = purpose.value if isinstance(purpose, CognitivePurpose) else str(purpose)
        self.reason = reason
        self.tried = tried
        super().__init__(f"{self.purpose} unresolved: {reason}")


class EffectiveSelection(BaseModel):
    """What the runtime would actually resolve for a purpose right now."""

    model_config = ConfigDict(frozen=True)

    purpose: str
    engine_id: str
    provider_id: str
    model_id: str
    family: str
    #: "primary" when the assigned engine served; "fallback" when an ordered
    #: fallback was applied because the primary could not.
    source: str
    reasoning_effort: str | None = None
    embedding_space_id: str | None = None


def _routable_ids(purpose: CognitivePurpose) -> set[str]:
    """Engine ids the activation journal admits, or refuse.

    An unreadable journal is a refusal, not an empty set: "no engine is admitted"
    and "we could not read what is admitted" are different facts, and serving on
    the second is the "assume it is fine" behaviour ADR-0048 removes.
    """
    from app.engine_registry.activation import EngineActivationService

    try:
        return EngineActivationService().routable_engine_ids()
    except Exception as error:
        log.error(
            "engine_selection_resolve outcome=activation_journal_unreadable purpose=%s error=%s",
            purpose,
            type(error).__name__,
        )
        raise SelectionResolutionError(
            purpose=purpose, reason="activation_journal_unreadable"
        ) from error


def _candidate_outcome(
    engine_id: str, purpose: CognitivePurpose, routable: set[str], registry: Any
) -> tuple[Any | None, str | None]:
    """Resolve one candidate: identity, admission, executor, capability.

    Returns ``(engine, None)`` when it can serve the purpose, or ``(None, reason)``
    naming the first gate it failed. No provider-name branch: the capability gate
    reads the manifest, and provider identity is only read off a passing Engine.
    """
    try:
        engine = registry.engine(engine_id)
    except Exception:
        return None, "not_in_registry"
    if engine_id not in routable:
        return None, "not_admitted"

    from app.youtab_chat.executors.registry import EXECUTORS

    if (engine.provider_id, engine.variant) not in EXECUTORS:
        return None, "no_executor"
    if not engine_satisfies(purpose, engine.capabilities):
        return None, "capability_mismatch"
    return engine, None


def resolve_effective(
    purpose: CognitivePurpose, *, policy: EngineSelectionPolicy | None = None
) -> EffectiveSelection:
    """The Engine that would serve ``purpose`` right now, or a visible refusal.

    Tries the assigned primary first, then each ordered fallback in turn; a
    fallback is applied only when it is itself admitted, bound and capable. An
    empty binding, or a binding whose engines are none of those, is a
    :class:`SelectionResolutionError` — never a stub.

    Unlike ``router.resolve_engine_id`` this does NOT consult the legacy
    ``AI_PROVIDER`` variable: the policy is authoritative here, which is the state
    ADR-0048 moves the system to.
    """
    if policy is None:
        try:
            policy = load_selection_policy()
        except EngineSelectionError as error:
            raise SelectionResolutionError(
                purpose=purpose, reason="selection_policy_invalid"
            ) from error

    primary = policy.engine_id_for(purpose)
    candidates: list[tuple[str, str]] = []
    if primary is not None:
        candidates.append((primary, "primary"))
    candidates.extend((engine_id, "fallback") for engine_id in policy.fallbacks_for(purpose))

    if not candidates:
        raise SelectionResolutionError(purpose=purpose, reason="no_engine_assigned")

    routable = _routable_ids(purpose)

    from app.engine_registry import get_engine_registry

    registry = get_engine_registry()

    tried: list[dict[str, Any]] = []
    for engine_id, source in candidates:
        engine, reason = _candidate_outcome(engine_id, purpose, routable, registry)
        if engine is not None:
            log.info(
                "engine_selection_resolve outcome=resolved purpose=%s engine_id=%s source=%s",
                purpose,
                engine_id,
                source,
            )
            return EffectiveSelection(
                purpose=purpose.value,
                engine_id=engine_id,
                provider_id=engine.provider_id,
                model_id=engine.model_id,
                family=str(engine.family),
                source=source,
                reasoning_effort=(
                    policy.reasoning_effort.value if policy.reasoning_effort else None
                ),
                embedding_space_id=policy.embedding_space_id,
            )
        tried.append({"engine_id": engine_id, "source": source, "reason": reason})

    raise SelectionResolutionError(
        purpose=purpose, reason="no_admitted_capable_engine", tried=tuple(tried)
    )


def effective_configuration() -> dict[str, Any]:
    """What the runtime resolves for EVERY purpose right now — the readback.

    For each purpose, either the resolved Engine (primary or the fallback that was
    applied) or a typed, visible refusal. This is the authoritative "effective
    configuration" ADR-0048 asks the console to show, and it agrees with
    :func:`resolve_effective` by construction because it calls it.
    """
    try:
        policy: EngineSelectionPolicy | None = load_selection_policy()
        readable = True
    except EngineSelectionError:
        policy = None
        readable = False

    purposes: list[dict[str, Any]] = []
    for purpose in CognitivePurpose:
        if not readable:
            purposes.append(
                {
                    "purpose": purpose.value,
                    "engine_id": None,
                    "provider_id": None,
                    "model_id": None,
                    "family": None,
                    "source": None,
                    "servable": False,
                    "refusal": "selection_policy_invalid",
                    "detail": resolution_detail("selection_policy_invalid"),
                    "tried": [],
                }
            )
            continue
        try:
            selection = resolve_effective(purpose, policy=policy)
            entry = selection.model_dump()
            entry.update({"servable": True, "refusal": None, "detail": None, "tried": []})
        except SelectionResolutionError as error:
            entry = {
                "purpose": purpose.value,
                "engine_id": None,
                "provider_id": None,
                "model_id": None,
                "family": None,
                "source": None,
                "servable": False,
                "refusal": error.reason,
                "detail": resolution_detail(error.reason),
                "tried": list(error.tried),
            }
        purposes.append(entry)

    return {
        "policy_readable": readable,
        "active_version_id": policy.active_version_id if policy else None,
        "policy_version": policy.policy_version if policy else None,
        "revision": policy.revision if policy else None,
        "reasoning_effort": (
            policy.reasoning_effort.value if (policy and policy.reasoning_effort) else None
        ),
        "embedding_space_id": policy.embedding_space_id if policy else None,
        "purposes": purposes,
    }


def engine_availability() -> dict[str, Any]:
    """Per-engine health/availability, tied to what selection can resolve.

    For every Registry Engine: whether it is admitted by the journal, whether the
    model gateway has an executor bound for it, whether it is therefore available
    to serve a request now, and which cognitive purposes its capabilities make it
    eligible for. A pure readback — it writes nothing.
    """
    from app.engine_registry import get_engine_registry
    from app.youtab_chat.executors.registry import EXECUTORS

    registry = get_engine_registry()

    routable: set[str] = set()
    journal_unreadable = False
    try:
        from app.engine_registry.activation import EngineActivationService

        routable = EngineActivationService().routable_engine_ids()
    except Exception:
        journal_unreadable = True

    engines: list[dict[str, Any]] = []
    for engine in registry.snapshot.engines:
        admitted = (not journal_unreadable) and engine.engine_id in routable
        executor_bound = (engine.provider_id, engine.variant) in EXECUTORS
        eligible = [
            purpose.value
            for purpose in CognitivePurpose
            if engine_satisfies(purpose, engine.capabilities)
        ]
        engines.append(
            {
                "engine_id": engine.engine_id,
                "provider_id": engine.provider_id,
                "model_id": engine.model_id,
                "modalities": [str(m) for m in engine.capabilities.modalities],
                "admitted": admitted,
                "executor_bound": executor_bound,
                # "available" means a request routed here would resolve at the
                # gateway right now: admitted AND an executor is bound.
                "available": admitted and executor_bound,
                "eligible_purposes": eligible,
            }
        )

    return {
        "journal_unreadable": journal_unreadable,
        "engines": engines,
    }


__all__ = [
    "CAPABILITY_LABEL",
    "PURPOSE_CAPABILITY",
    "RESOLUTION_DETAIL",
    "EffectiveSelection",
    "SelectionResolutionError",
    "capability_label",
    "effective_configuration",
    "engine_availability",
    "engine_satisfies",
    "resolution_detail",
    "resolve_effective",
]
