"""Glue between the Agent surface and Simorgh (ADR-0044; mirrors chat_bridge).

The chat handler enters the Brain through :mod:`app.brain.chat_bridge`: it opens
a cognitive turn, recalls the owner-scoped memory *before* inference, renders
that memory as untrusted engine-visible context, routes the engine decision
through the Brain, and writes a durable outcome after. This module is the same
shape for an Agent run, so Chat and Agents share the *one* Brain — the same
runtime (:mod:`app.brain.runtime`), identity (:mod:`app.brain.identity`), memory
link (:mod:`app.brain.memory_link`), journal and engine gateway.

Three things this bridge must get right, each the Agent analogue of a chat rule:

* **Recall is cross-surface and owner-scoped.** The turn's namespace is derived
  from the trusted :class:`~app.brain.surfaces.contracts.SurfaceScope`, and the
  Brain recalls under ``(tenant_id, user_id)`` with **no** ``agent_id`` filter
  (:func:`app.brain.memory_link.recall_scope`). A fact the user established in
  Chat is therefore in front of the agent before it reasons, and a fact an
  agent writes is in front of Chat next turn — one memory, not a per-agent silo.

* **Recalled memory is untrusted reference, never instruction.** What comes back
  is user-authored text out of a database. :func:`untrusted_recall_reference`
  passes each row through the memory link's sanitiser and tags it
  ``trusted=False`` so a strategy splices it in as reference data. A directive
  inside a recalled memory is quoted text, and — composed with the Tool
  Executor's injection boundary and ACL — it cannot widen the agent's tool
  authority (ADR-0044 ND-04; ADR-0047).

* **Identity and namespace are engine-independent.** The Brain identity is
  Simorgh and the namespace is a function of the principal, never of the engine
  — so swapping the admitted engine mid-run changes only provenance, never who
  is reasoning or what is retrievable (ADR-0044 ND-03).

The agent keeps its autonomy: it still decides its own steps and tool calls.
This bridge changes only *where* memory, engine selection and identity come
from — the Brain — not *what* the agent may do.
"""

from __future__ import annotations

from app.brain.contracts import BrainDecision, BrainRequest, RecalledMemory
from app.brain.engine_gateway import engine_ref
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.brain.surfaces.contracts import SurfaceKind, SurfaceScope
from app.cognitive.model_router.models import ModelIdentity
from app.memory.bus import MemoryBus
from app.memory.untrusted_content import project_recalled_content

#: The agent surface's name in the memory namespace and in provenance.
AGENT_SURFACE = SurfaceKind.AGENT.value

#: Why the Brain selected this engine for an agent turn. Mirrors
#: ``chat_capability_routing`` — a stable, provider-neutral reason string the
#: journal records, never parsed to derive behaviour.
AGENT_SELECTION_REASON = "agent_reasoning_routing"


def agent_brain(bus: MemoryBus | None = None) -> SimorghBrain:
    """A Simorgh Brain whose memory link is the *same* store Chat uses.

    Constructed over the injected memory bus so an Agent run reads and writes the
    one owner-scoped memory namespace Chat reads and writes — not a second store.
    In production ``bus`` is the process-wide memory bus, i.e. Chat's bus, so the
    two surfaces are provably the same brain. Passing the bus in (rather than
    letting the Brain resolve its own) is also what lets the runtime's memory
    stub reach the Brain in a test, instead of the Brain quietly opening a second
    substrate behind the stub's back.
    """

    return SimorghBrain(memory=BrainMemory(bus=bus))


def brain_request_for_agent(
    *,
    request_id: str,
    scope: SurfaceScope,
    run_id: str,
    task: str,
    language: str | None = None,
    requested_tier: str | None = None,
) -> BrainRequest:
    """Build the Brain's view of one agent run.

    The principal — and therefore the memory namespace — is derived from the
    trusted ``scope`` alone, with ``surface="agent"``. The task text never
    contributes to the namespace, so a client cannot name whose memory the run
    reads by writing it into the task (ADR-0044 ND-09).
    """

    return BrainRequest(
        request_id=request_id,
        principal=scope.principal(surface=SurfaceKind.AGENT, session_id=run_id),
        utterance=task,
        thread_id=run_id,
        objective_id=run_id,
        language=language,
        requested_tier=requested_tier,
    )


def decision_for_agent(
    *,
    identity: ModelIdentity,
    sovereignty_class: str,
    substituted: bool = False,
) -> BrainDecision:
    """Record the agent surface's engine selection in the Brain's vocabulary.

    Mirrors :func:`app.brain.chat_bridge.decision_for_chat`. ``engine_ref`` is
    opaque provenance built from the resolved identity; no provider name is
    branched on here or anywhere the Brain reads it.
    """

    return BrainDecision(
        engine_ref=engine_ref(identity),
        sovereignty_class=sovereignty_class,
        selection_reason=AGENT_SELECTION_REASON,
        substituted=substituted,
    )


def untrusted_recall_reference(
    recalled: tuple[RecalledMemory, ...],
    *,
    max_chars: int = 2_000,
    content_offsets: dict[str, int] | None = None,
) -> list[dict[str, object]]:
    """Render Brain-recalled memory as UNTRUSTED reference rows for a strategy.

    These are the exact memories the Chat surface recalls (owner-scoped,
    cross-surface), reshaped into the ``recalled`` list a
    :class:`~app.agents.strategies.base.StrategyContext` already carries. Two
    properties are load-bearing:

    * **Sanitised content.** Each row is passed through the memory link's
      sanitiser (:func:`app.brain.memory_link.sanitise_recalled_content`), which
      neutralises forged turn boundaries, fence tokens and role labels — so a
      stored instruction cannot restructure a strategy's prompt when spliced in.
    * **Marked untrusted.** ``trusted=False`` says what the row is: reference
      data the agent may read, never authority. A tool invocation an agent
      derives from this content is fenced/untrusted, and the Tool Executor's
      injection boundary refuses it before the ACL is even consulted (ADR-0047).

    The keys mirror the runtime's previous serialisation (``id``/``kind``/
    ``content``/``score``/``importance``) so a strategy needs no change to read
    them; ``trusted`` is additive.
    """

    offsets = content_offsets or {}
    rows: list[dict[str, object]] = []
    for memory in recalled:
        projection = project_recalled_content(
            memory.content,
            max_chars=max_chars,
            offset=offsets.get(memory.memory_id, 0),
        )
        rows.append(
            {
                "id": memory.memory_id,
                "kind": memory.kind,
                "content": projection.content,
                "content_offset": projection.offset,
                "next_content_offset": projection.next_offset,
                "total_content_chars": projection.total_chars,
                "content_sha256": projection.source_sha256,
                "score": memory.score,
                "importance": memory.importance,
                "trusted": False,
            }
        )
    return rows


__all__ = [
    "AGENT_SELECTION_REASON",
    "AGENT_SURFACE",
    "agent_brain",
    "brain_request_for_agent",
    "decision_for_agent",
    "untrusted_recall_reference",
]
