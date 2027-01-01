"""Run one voice turn as a cognitive turn on the one Simorgh Brain (ADR-0044).

This is the Voice analogue of the owner-scoped Brain entry that
:func:`app.agents.runtime.run_agent_async` is for Agents and the chat handler is
for Chat. It is the seam the realtime conversation engine
(:mod:`app.voice.streaming.engine`) calls instead of writing call segments to its
own memory path: a voice turn now

1. opens a Brain turn on the **voice** surface (:func:`voice_brain`), so the call
   uses the Brain's runtime, identity, journal and engine gateway — not a
   parallel stack;
2. **recalls owner-scoped memory before the reply is reasoned**, cross-surface
   and bounded for the realtime leg (:data:`VOICE_REALTIME_RECALL_LIMIT`), so the
   caller's Chat/Agent memory is in front of the call, and hands it to the
   reasoner as *untrusted* reference (sanitised, ``trusted=False``);
3. routes the engine decision through the Brain (governed selection, recorded as
   the Brain's :class:`BrainDecision`);
4. runs the call's **task execution separately** — the reasoner callback, which
   in production is the phone-call agent with its budget kill-switch;
5. closes the Brain turn with a truthful Memory disposition. Voice resolves an
   independent, revocable server-owned long-term-Memory grant immediately
   before each write; recording permission is never promoted into that grant.

Latency is a first-class constraint here in a way it is not for Chat or a
background Agent: recall sits inside the caller's turn. So recall is bounded (not dropped) and the
added Brain overhead is measured and returned on
:attr:`VoiceBrainTurnResult.brain_overhead_ms`, separate from the reasoning time,
so a test can assert it stays within a stated realtime budget.

Task execution stays separate but shares Brain state: the reasoner is run as its
own concern (its own autonomy and budget), and its *own* memory write is
suppressed by the caller (``persist_memory=False`` on the agent run). This
avoids a parallel writer while the Voice boundary reports the exact current
durable-write authority outcome.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.brain.contracts import BrainResult
from app.brain.runtime import BrainTurn
from app.brain.surfaces.contracts import SurfaceScope
from app.brain.surfaces.voice_bridge import (
    VOICE_REALTIME_RECALL_LIMIT,
    brain_request_for_voice,
    decision_for_voice,
    untrusted_recall_reference,
    voice_brain,
)
from app.memory.bus import MemoryBus
from app.memory.types import EventSource
from app.voice.memory_boundary import (
    ResolvedVoiceMemoryBoundary,
    VoiceMemoryBoundary,
    VoiceMemoryReport,
    current_voice_memory_boundary,
)

log = logging.getLogger(__name__)

#: A reasoner produces the spoken reply for a voice turn. It is handed the Brain's
#: untrusted recalled reference (each row sanitised and ``trusted=False``) and
#: returns ``(response_text, recalled_ids)``. In production this is the phone-call
#: agent run; a test can pass a deterministic stub. It runs as *task execution*,
#: outside the measured Brain overhead, and it keeps its own autonomy — the voice
#: turn does not decide its steps or tools.
VoiceReasoner = Callable[[list[dict[str, Any]]], Awaitable[tuple[str, list[str]]]]


@dataclass(slots=True)
class VoiceBrainTurnResult:
    """The observable facts about one voice turn on the Brain."""

    response: str
    recalled_ids: list[str]
    recalled_reference: list[dict[str, Any]]
    brain: dict[str, Any]
    #: Wall-clock the recall leg cost (inside the caller's turn, before the reply).
    recall_ms: float
    #: Wall-clock the Brain added on the voice path — begin + recall + engine
    #: decision + durable close — **excluding** the reasoner (task execution).
    #: This is the number the latency proof bounds.
    brain_overhead_ms: float
    outcome: str
    durable_memory: VoiceMemoryReport
    degradations: list[str] = field(default_factory=list)


def _resolve_voice_engine(turn: BrainTurn) -> Any:
    """Select the engine for a voice turn and record it as the Brain's decision.

    Mirrors :func:`app.agents.runtime._resolve_agent_engine`: the choice goes
    through the governed selection (:func:`app.core.router.get_provider` — Owner
    policy, registry, activation journal, executor binding, no provider-name
    branch) and the Brain records the resulting identity via
    :meth:`BrainTurn.decide`, so ``engine_ref`` lands in provenance and a swap is
    observable while identity and scope stay fixed (ADR-0044 ND-03).

    Tolerant by design. The realtime reply is produced by the task-execution
    reasoner, which resolves its own engine; a voice call must not fail to answer
    just because no ``AGENT_REASONING`` engine is separately assigned, so a
    configuration refusal returns ``None`` and records no decision.
    """

    from app.core.engine_selection import CognitivePurpose
    from app.core.router import ProviderConfigurationError, get_provider

    try:
        provider = get_provider(CognitivePurpose.AGENT_REASONING)
    except ProviderConfigurationError:
        return None
    except Exception:
        log.warning("voice engine selection unavailable; turn proceeds without a decision")
        return None

    identity = getattr(provider, "model_identity", None)
    if identity is None:
        return provider

    from app.youtab_chat.capability_routing import sovereignty_class_for_identity

    sovereignty = sovereignty_class_for_identity(identity)
    turn.decide(
        decision_for_voice(
            identity=identity,
            sovereignty_class=(sovereignty.value if sovereignty is not None else "unspecified"),
        )
    )
    return provider


def _brain_summary(result: BrainResult) -> dict[str, Any]:
    """The observable facts about the Brain turn this voice turn entered."""

    return {
        "brain_run_id": result.brain_run_id,
        "outcome": result.outcome.value,
        "engine_ref": result.decision.engine_ref if result.decision else None,
        "memory_disposition": result.memory_disposition.value,
        "memory_written": result.memory_written,
        "recall_count": result.recall_count,
        "brain_name": result.identity.brain_name,
        "identity_revision": result.identity.identity_revision,
    }


async def _fail_turn(
    turn: BrainTurn,
    error: BaseException,
    *,
    boundary: VoiceMemoryBoundary,
    persist_memory: bool,
) -> None:
    """Close the voice Brain turn as FAILED. Never raises, never masks ``error``.

    The user's utterance is still written by :meth:`BrainTurn.fail`, so a call
    whose reasoning failed still preserves what the caller said — the same reason
    the agent runtime and the chat handler write the utterance on a failed turn.
    """

    if turn.is_closed:
        return
    try:
        resolved = boundary.resolve_current() if persist_memory else ResolvedVoiceMemoryBoundary()
        await turn.fail(
            error if isinstance(error, Exception) else RuntimeError(repr(error)),
            persist_memory=persist_memory and resolved.durable_write_authorized,
            memory_authority=resolved.authority,
            memory_source=EventSource.CALL_SEGMENT,
        )
    except Exception:  # never displace the caller's real error
        log.exception("voice brain turn %s could not record its failure", turn.brain_run_id)


async def run_voice_brain_turn(
    *,
    bus: MemoryBus,
    scope: SurfaceScope,
    call_id: str,
    turn_index: int,
    utterance: str,
    reason: VoiceReasoner,
    language: str | None = None,
    recall_limit: int = VOICE_REALTIME_RECALL_LIMIT,
    persist_memory: bool = False,
    memory_boundary: VoiceMemoryBoundary | None = None,
    engine_resolver: Callable[[BrainTurn], Any] = _resolve_voice_engine,
) -> VoiceBrainTurnResult:
    """Run one voice turn as a cognitive turn on the one Brain.

    ``scope`` is the trusted ``(tenant_id, user_id)`` the call authenticated
    under; the memory namespace is derived from it alone, so the transcript
    cannot widen it (ND-09). ``reason`` is the task-execution reasoner (see
    :data:`VoiceReasoner`); it is handed the untrusted recalled reference and runs
    outside the measured Brain overhead.

    ``persist_memory`` is attenuated by ``memory_boundary``; setting it true
    cannot manufacture authority. Raises whatever ``reason`` raises — a budget kill-switch, a transient engine
    fault — after closing the turn as FAILED, so the engine's existing realtime
    handling (speak a graceful line, wind down the call) is unchanged. The turn
    is always closed: durably on the normal path, and by the sync backstop
    otherwise.
    """

    boundary = memory_boundary or current_voice_memory_boundary()

    brain_started = time.perf_counter()
    turn = voice_brain(bus).begin(
        brain_request_for_voice(
            request_id=f"voice-{uuid.uuid4().hex[:16]}",
            scope=scope,
            call_id=call_id,
            utterance=utterance,
            turn_index=turn_index,
            language=language,
        )
    )

    try:
        # ---- 1. Recall BEFORE the reply is reasoned — cross-surface, bounded --
        # `prepare` degrades with a named reason rather than raising, so a memory
        # outage never loses the call; the bound keeps recall within the realtime
        # leg without dropping it.
        recall_started = time.perf_counter()
        await turn.prepare(recall_limit=recall_limit)
        recall_ms = (time.perf_counter() - recall_started) * 1000.0
        recalled_reference = untrusted_recall_reference(turn.context.recalled)

        # ---- 2. Route the engine selection through the Brain (tolerant) -------
        engine_resolver(turn)

        # The Brain's own overhead so far — everything up to handing off to the
        # reasoner. The reasoner's time is task execution, not Brain overhead.
        overhead_before_reason = (time.perf_counter() - brain_started) * 1000.0

        # ---- 3. Task execution: reason the reply (separate, its own autonomy) -
        response, recalled_ids = await reason(recalled_reference)

        # ---- 4. Durable write disposition + terminal outcome, through the Brain
        close_started = time.perf_counter()
        # Resolve immediately before the effect, not when the stream opens. A
        # grant revoked while a long call remains active therefore denies the
        # next write without reducing recall, reasoning, or the call itself.
        resolved = boundary.resolve_current() if persist_memory else ResolvedVoiceMemoryBoundary()
        result = await turn.complete(
            response,
            persist_memory=persist_memory and resolved.durable_write_authorized,
            memory_authority=resolved.authority,
            memory_source=EventSource.CALL_SEGMENT,
        )
        # A successful reply is not evidence of a durable write.  Validate the
        # immutable Brain outcome against the server-owned Voice boundary before
        # returning it to the engine/reporting path.
        durable_memory = resolved.report_brain_outcome(_brain_summary(result))
        close_ms = (time.perf_counter() - close_started) * 1000.0
    except BaseException as exc:
        await _fail_turn(turn, exc, boundary=boundary, persist_memory=persist_memory)
        raise
    finally:
        # Backstop for a torn-down worker; idempotent, never claims COMPLETED.
        turn.close_if_open_sync()

    return VoiceBrainTurnResult(
        response=response,
        recalled_ids=recalled_ids,
        recalled_reference=recalled_reference,
        brain=_brain_summary(result),
        recall_ms=recall_ms,
        brain_overhead_ms=overhead_before_reason + close_ms,
        outcome=result.outcome.value,
        durable_memory=durable_memory,
        degradations=[d.value for d in result.degradations],
    )


__all__ = [
    "VoiceBrainTurnResult",
    "VoiceReasoner",
    "run_voice_brain_turn",
]
