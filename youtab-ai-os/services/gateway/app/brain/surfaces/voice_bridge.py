"""Glue between the Voice surface and Simorgh (ADR-0044; mirrors agent_bridge).

Chat (:mod:`app.brain.chat_bridge`) and Agents
(:mod:`app.brain.surfaces.agent_bridge`) already reach reasoning only through the
Simorgh Brain: they open a cognitive turn, recall the owner-scoped memory
*before* inference, render that memory as untrusted engine-visible reference,
route the engine decision through the Brain, and write a durable outcome after.
This module is the *same* shape for a Voice interaction, so Voice, Chat and
Agents share the **one** Brain — the same runtime (:mod:`app.brain.runtime`),
identity (:mod:`app.brain.identity`), memory link (:mod:`app.brain.memory_link`),
journal and engine gateway. Voice is the final surface; it invents nothing new.

Three properties this bridge must get right, each the Voice analogue of the Chat
and Agent rule:

* **Recall is cross-surface and owner-scoped.** The turn's namespace is derived
  from the trusted :class:`~app.brain.surfaces.contracts.SurfaceScope`, and the
  Brain recalls under ``(tenant_id, user_id)`` with **no** surface filter
  (:func:`app.brain.memory_link.recall_scope`). A fact the user established in
  Chat — or through an Agent — is therefore in front of the caller before the
  reply is reasoned, and a fact a call establishes is in front of Chat next
  turn. One memory, not a per-call silo. The surface is provenance only; it does
  not narrow retrieval (ADR-0044 ND-05, and the same non-siloing the agent
  bridge documents).

* **Recalled and transcribed text are untrusted.** What comes back from recall
  is user-authored text out of a database, and the transcript is words a caller
  (or a machine on the line) spoke. Both are reference/utterance data, never
  instruction. :func:`untrusted_recall_reference` (shared with the agent
  surface) passes each recalled row through the memory link's sanitiser and tags
  it ``trusted=False``; the transcript enters as the request ``utterance``, never
  as a directive. Composed with the Tool Executor's injection boundary and ACL,
  a directive inside recalled or transcribed text cannot widen tool authority
  (ADR-0044 ND-04; ADR-0047).

* **Identity and namespace are engine-independent.** The Brain identity is
  Simorgh and the namespace is a function of the principal, never of the engine —
  so swapping the admitted engine mid-call changes only provenance, never who is
  reasoning or what is retrievable (ADR-0044 ND-03).

The call keeps its autonomy and its realtime behaviour: it still runs its own
task execution (the phone-call agent, its budget kill-switch, its STT/TTS legs).
This bridge changes only *where* memory, engine selection and identity come from
— the Brain — not *what* a call may do.
"""

from __future__ import annotations

from app.brain.contracts import BrainDecision, BrainRequest
from app.brain.engine_gateway import engine_ref
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain

# The untrusted-recall renderer is surface-agnostic: it sanitises a recalled row
# and marks it ``trusted=False`` for any strategy to read as reference. Agents
# landed it first (ADR-0044), so the Voice surface *reuses* it rather than
# forking a parallel renderer that could drift out of lockstep with the
# sanitiser — the same "extend the contract, don't reinvent it" the surface
# contracts module states (ND-05, ND-10).
from app.brain.surfaces.agent_bridge import untrusted_recall_reference
from app.brain.surfaces.contracts import SurfaceKind, SurfaceScope
from app.cognitive.model_router.models import ModelIdentity
from app.memory.bus import MemoryBus

#: The voice surface's name in the memory namespace and in provenance.
VOICE_SURFACE = SurfaceKind.VOICE.value

#: Why the Brain selected this engine for a voice turn. Mirrors
#: ``chat_capability_routing`` / ``agent_reasoning_routing`` — a stable,
#: provider-neutral reason string the journal records, never parsed to derive
#: behaviour. "realtime" names the constraint that distinguishes this surface:
#: the reply is spoken as it is produced, so the leg is latency-bounded.
VOICE_SELECTION_REASON = "voice_realtime_routing"

#: What the Brain recalls on the realtime voice leg, by default.
#:
#: Deliberately *below* Chat's and the agent's default of 8. Recall runs inside
#: the caller's turn, before the reply can be spoken, so every recalled row is
#: latency the caller hears as silence. Voice is the one surface where the recall
#: budget is a realtime constraint, not only a context-window one, so the bound
#: is smaller here and stated rather than inherited. It stays a *bound*, not a
#: drop: recall still happens, still cross-surface, still owner-scoped — the
#: caller who explained something in Chat does not have to explain it again on
#: the phone (ADR-0044). A deployment that wants more can raise it per call.
VOICE_REALTIME_RECALL_LIMIT = 5


def voice_brain(bus: MemoryBus | None = None) -> SimorghBrain:
    """A Simorgh Brain whose memory link is the *same* store Chat and Agents use.

    Constructed over the injected memory bus so a voice turn reads and writes the
    one owner-scoped memory namespace Chat and Agents read and write — not a
    second store. In production ``bus`` is the process-wide memory bus, i.e.
    Chat's bus, so the three surfaces are provably the same brain. Passing the
    bus in (rather than letting the Brain resolve its own) is also what lets a
    test drive the real memory link without the Brain quietly opening a second
    substrate behind the test's back — exactly as :func:`agent_brain` does.
    """

    return SimorghBrain(memory=BrainMemory(bus=bus))


def brain_request_for_voice(
    *,
    request_id: str,
    scope: SurfaceScope,
    call_id: str,
    utterance: str,
    turn_index: int | None = None,
    language: str | None = None,
    requested_tier: str | None = None,
) -> BrainRequest:
    """Build the Brain's view of one voice turn.

    The principal — and therefore the memory namespace — is derived from the
    trusted ``scope`` alone, with ``surface="voice"``. The transcript
    (``utterance``) never contributes to the namespace, so a caller cannot name
    whose memory the turn reads by speaking it (ADR-0044 ND-09) — the voice
    analogue of the agent bridge's "the task text cannot move the scope".

    ``call_id`` is the standing thread the call's turns share (``thread_id`` and
    ``session_id``), so every turn of one call correlates on the Brain journal
    the way a chat thread's turns do. ``turn_index`` is provenance for the
    objective, not part of the namespace.
    """

    return BrainRequest(
        request_id=request_id,
        principal=scope.principal(surface=SurfaceKind.VOICE, session_id=call_id),
        utterance=utterance,
        thread_id=call_id,
        objective_id=call_id,
        language=language,
        requested_tier=requested_tier,
    )


def decision_for_voice(
    *,
    identity: ModelIdentity,
    sovereignty_class: str,
    substituted: bool = False,
) -> BrainDecision:
    """Record the voice surface's engine selection in the Brain's vocabulary.

    Mirrors :func:`app.brain.chat_bridge.decision_for_chat` and
    :func:`app.brain.surfaces.agent_bridge.decision_for_agent`. ``engine_ref`` is
    opaque provenance built from the resolved identity; no provider name is
    branched on here or anywhere the Brain reads it, so a swap changes only
    provenance (ADR-0044 ND-03, ND-07).
    """

    return BrainDecision(
        engine_ref=engine_ref(identity),
        sovereignty_class=sovereignty_class,
        selection_reason=VOICE_SELECTION_REASON,
        substituted=substituted,
    )


__all__ = [
    "VOICE_REALTIME_RECALL_LIMIT",
    "VOICE_SELECTION_REASON",
    "VOICE_SURFACE",
    "brain_request_for_voice",
    "decision_for_voice",
    "untrusted_recall_reference",
    "voice_brain",
]
