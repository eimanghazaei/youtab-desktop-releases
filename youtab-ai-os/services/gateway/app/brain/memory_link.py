"""Simorgh's link to durable memory (ADR-0038 §5).

Two responsibilities, both owned by the Brain rather than by the caller:
recall *before* inference, and persistence *after* it.

Two design points worth stating, because both are easy to get silently wrong:

**Recall is cross-surface, working context is not.** ``MemoryNamespace``
carries the surface so every memory records where it came from and so a future
policy can scope by it. Retrieval is scoped to ``(tenant_id, user_id)`` and
that scope is enforced in SQL by
:func:`app.memory.store.user_scope_predicate`, not merely asserted here: one
brain means a user who explained something in a phone call does not have to
explain it again in chat, and it must never mean one user inheriting another
user's memories. Public signups share the ``_public`` tenant, so a
tenant-only predicate would have been a platform-wide one. Per-surface
separation lives in the thread history projection, which is per-thread by
construction — not in durable memory, where it would fragment the very
continuity the Brain exists to provide.

**Recalled memory is data, never instruction.** What comes back is
user-authored text that has been sitting in a database. It is rendered for the
Engine as attributed, delimited, untrusted context — never as part of
Simorgh's own directives. See :mod:`app.brain.chat_bridge`.

**Failure is named, never silent, and success is not assumed.** A recall that
cannot run and a write that cannot commit each return a ``DegradationReason``.
A write that selective-memory policy *declined* is reported as exactly that —
a decision, not an outage — through :class:`MemoryWriteDisposition`, because
reporting a policy skip as a storage failure sends an operator to a healthy
subsystem, and reporting it as success writes a permanent lie into an
immutable row. The turn continues either way; losing the answer because a
memory write failed would be worse than answering with less context. The one
outcome forbidden is a turn that quietly lost its memory and reported
``COMPLETED``.
"""

# Unicode separators and lookalikes below are intentional sanitisation targets
# and replacements: they prevent recalled text from forging prompt boundaries.
# ruff: noqa: RUF001

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.brain.contracts import (
    DegradationReason,
    MemoryNamespace,
    MemoryWriteDisposition,
    RecalledMemory,
)
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    MemoryWriteAuthority,
    personal_write_authority,
)
from app.memory.bus import MemoryBus, get_memory_bus
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryScope,
    RecallContinuation,
    RecallQuery,
)
from app.memory.untrusted_content import (
    RECALL_BLOCK_BEGIN,
    RECALL_BLOCK_END,
    RECALL_BLOCK_HEADER,
    project_recalled_content,
    sanitise_recalled_content,
)

log = logging.getLogger(__name__)

#: What the Brain pulls for an ordinary turn. Kinds the chat surface can act
#: on; procedural and semantic join in CP-03 when their write paths exist.
DEFAULT_RECALL_KINDS: tuple[MemoryKind, ...] = (
    MemoryKind.EPISODIC,
    MemoryKind.REFLECTIVE,
)

DEFAULT_RECALL_LIMIT = 8


@dataclass(frozen=True, slots=True)
class BrainRecallPage:
    """One bounded Brain recall operation plus its safe continuation."""

    memories: tuple[RecalledMemory, ...]
    continuation: RecallContinuation | None
    degradation: DegradationReason | None


def _was_dropped(receipt: object) -> bool:
    """Did the store decline to persist this write?

    Fails closed. ``RememberResult.dropped`` always exists on a real receipt
    (it defaults to ``False``), so the only way to reach the ``True`` branch
    below is a caller that returned no receipt at all — and an absent receipt
    is not evidence of persistence. Claiming success from a missing receipt is
    precisely the inference this whole change exists to remove, and it also
    stops a test double from proving durability it never provided.
    """

    dropped = getattr(receipt, "dropped", None)
    if dropped is None:
        return True
    return bool(dropped)


def recall_scope(namespace: MemoryNamespace) -> MemoryScope:
    """The scope Simorgh recalls under.

    ``agent_id`` is deliberately left unset. Setting it would filter retrieval
    down to memories written by one actor, which would mean an answer given in
    chat could not see what the same user established through an agent — the
    opposite of one brain.
    """

    return MemoryScope(
        tenant_id=namespace.tenant_id,
        user_id=namespace.user_id,
        workspace=namespace.workspace,
    )


def write_scope(namespace: MemoryNamespace, *, brain_run_id: str) -> MemoryScope:
    """The scope Simorgh writes under. ``run_id`` correlates the turn."""

    return MemoryScope(
        tenant_id=namespace.tenant_id,
        user_id=namespace.user_id,
        run_id=brain_run_id,
        workspace=namespace.workspace,
    )


class BrainMemory:
    """Failure-tolerant, degradation-honest adapter over :class:`MemoryBus`."""

    def __init__(self, bus: MemoryBus | None = None) -> None:
        self._bus = bus

    @property
    def bus(self) -> MemoryBus:
        # Resolved lazily so importing the Brain does not construct an
        # embedding provider at module-import time.
        if self._bus is None:
            self._bus = get_memory_bus()
        return self._bus

    async def recall(
        self,
        *,
        namespace: MemoryNamespace,
        query_text: str,
        limit: int = DEFAULT_RECALL_LIMIT,
    ) -> tuple[tuple[RecalledMemory, ...], DegradationReason | None]:
        """Retrieve what Simorgh should have in front of it for this turn.

        Returns the memories and, when retrieval could not run, the named
        reason. An empty result with no reason means "nothing relevant is
        stored yet" — a materially different fact from "recall is broken", and
        the caller must be able to tell them apart.
        """

        page = await self.recall_page(
            namespace=namespace,
            query_text=query_text,
            limit=limit,
        )
        return page.memories, page.degradation

    async def recall_page(
        self,
        *,
        namespace: MemoryNamespace,
        query_text: str,
        limit: int = DEFAULT_RECALL_LIMIT,
        continuation: RecallContinuation | None = None,
    ) -> BrainRecallPage:
        """Retrieve one bounded page without making it the recall horizon.

        The opaque Bus continuation remains bound to the original trusted
        principal and query fingerprint.  Callers can therefore stage complex
        cognition across pages without increasing one DB/provider operation or
        losing access to Memory that did not fit the first context window.
        """

        if not query_text.strip():
            return BrainRecallPage((), None, None)

        if namespace.workspace_required and namespace.workspace is None:
            log.warning("brain memory recall refused without workspace namespace=%s", namespace.key)
            return BrainRecallPage((), continuation, DegradationReason.MEMORY_RECALL_UNAVAILABLE)

        try:
            result = await self.bus.recall(
                RecallQuery(
                    scope=recall_scope(namespace),
                    query_text=query_text,
                    kinds=list(DEFAULT_RECALL_KINDS),
                    limit=limit,
                    continuation=continuation,
                )
            )
        except Exception:  # degrade with a name, never silently
            log.exception("brain memory recall failed namespace=%s", namespace.key)
            return BrainRecallPage((), continuation, DegradationReason.MEMORY_RECALL_UNAVAILABLE)

        # Building the contract objects is inside the guarded region, and each
        # row is admitted independently.
        #
        # Each row is admitted independently. The Brain contract intentionally
        # keeps the complete source text; prompt-window bounds are applied only
        # by the projection functions, where offsets keep the remainder
        # reachable. A malformed row is quarantined without discarding good
        # memories from the same page.
        recalled: list[RecalledMemory] = []
        rejected = 0
        for hit in result.hits:
            try:
                recalled.append(
                    RecalledMemory(
                        memory_id=str(hit.id),
                        kind=hit.kind.value,
                        content=hit.content,
                        score=hit.score,
                        importance=hit.importance,
                    )
                )
            except Exception:
                # Identify the row, never reproduce it. The content is the
                # user's and may be exactly the malformed thing under
                # investigation; an operator needs the id and the reason, and
                # the id is enough to inspect it deliberately.
                rejected += 1
                log.warning(
                    "brain memory recall rejected an unrepresentable row "
                    "namespace=%s memory_id=%s kind=%s content_length=%d",
                    namespace.key,
                    getattr(hit, "id", "<unknown>"),
                    getattr(getattr(hit, "kind", None), "value", "<unknown>"),
                    len(hit.content or "") if hasattr(hit, "content") else -1,
                )

        if rejected:
            # Truthful either way: some memories reached the Engine and some
            # did not. Naming it PARTIAL rather than UNAVAILABLE keeps an
            # operator from chasing a store outage that did not happen.
            return BrainRecallPage(
                tuple(recalled),
                getattr(result, "continuation", None),
                DegradationReason.MEMORY_RECALL_PARTIAL,
            )

        return BrainRecallPage(
            tuple(recalled),
            getattr(result, "continuation", None),
            None,
        )

    async def remember_turn(
        self,
        *,
        namespace: MemoryNamespace,
        brain_run_id: str,
        utterance: str,
        response: str,
        engine_ref: str | None,
        outcome: str,
        recalled_ids: tuple[str, ...] = (),
        authority: MemoryWriteAuthority | None = None,
        source: EventSource = EventSource.CHAT_TURN,
    ) -> tuple[MemoryWriteDisposition, DegradationReason | None]:
        """Persist the turn and report what the store actually did.

        Both sides of the exchange are written, because a durable record of
        the question without the answer cannot support continuity, and the
        reverse cannot support provenance.

        The return value is the store's receipt, not this function's control
        flow. ``MemoryBus.remember`` can complete normally and still have
        stored nothing: selective-memory policy drops low-importance writes at
        the importance gate and returns a ``RememberResult`` with
        ``dropped=True``. Reading only "did an exception escape" is what let
        ``memory_written=true`` be committed to an immutable row for a turn
        that was never stored.

        Selective memory is preserved rather than defeated. Nothing here
        force-persists a trivial turn to make a flag look better — Simorgh is
        supposed to forget small talk, and the correct response to a policy
        drop is to report it accurately.

        ``engine_ref`` is provenance only. It is stored on the memory so an
        audit can say which Engine produced a claim, and it never enters the
        scope, so which Engine answered cannot affect what is retrievable
        later (ADR-0038 §4).
        """

        if namespace.workspace_required and namespace.workspace is None:
            log.warning("brain memory write refused without workspace namespace=%s", namespace.key)
            return (
                MemoryWriteDisposition.UNAVAILABLE,
                DegradationReason.MEMORY_WRITE_UNAVAILABLE,
            )

        scope = write_scope(namespace, brain_run_id=brain_run_id)
        authority = authority or personal_write_authority(
            tenant_id=namespace.tenant_id,
            user_id=namespace.user_id,
            agent_id=None,
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.CONVERSATION_CONTINUITY,
            consent_basis=MemoryConsentBasis.AUTHENTICATED_INTERACTION,
            retention_class=MemoryRetentionClass.STANDARD,
            source_surface=f"brain:{namespace.surface}",
            correlation_id=brain_run_id,
            workspace=namespace.workspace,
        )
        provenance = {
            "brain": "Simorgh",
            "brain_run_id": brain_run_id,
            "surface": namespace.surface,
            "engine_ref": engine_ref,
            "outcome": outcome,
        }

        intended = 0
        persisted = 0

        try:
            if utterance.strip():
                intended += 1
                receipt = await self.bus.remember(
                    MemoryEvent(
                        scope=scope,
                        authority=authority,
                        kind=MemoryKind.EPISODIC,
                        source=source,
                        content=utterance,
                        tags=["turn", "user", namespace.surface],
                        provenance=provenance,
                    )
                )
                persisted += 0 if _was_dropped(receipt) else 1

            if response.strip():
                intended += 1
                receipt = await self.bus.remember(
                    MemoryEvent(
                        scope=scope,
                        authority=authority,
                        kind=MemoryKind.EPISODIC,
                        source=source,
                        content=response,
                        tags=["turn", "assistant", namespace.surface],
                        provenance={
                            **provenance,
                            "recalled_ids": list(recalled_ids),
                        },
                    )
                )
                persisted += 0 if _was_dropped(receipt) else 1
        except Exception:
            log.exception("brain memory write failed namespace=%s", namespace.key)
            if persisted:
                # Each MemoryBus write commits independently. If the first
                # side committed before the second failed, durable reality is
                # partial rather than unavailable; reporting a total outage
                # would hide the surviving half of the exchange.
                return (
                    MemoryWriteDisposition.PARTIAL,
                    DegradationReason.MEMORY_WRITE_PARTIAL,
                )
            return (
                MemoryWriteDisposition.UNAVAILABLE,
                DegradationReason.MEMORY_WRITE_UNAVAILABLE,
            )

        if intended == 0:
            return MemoryWriteDisposition.NOT_ATTEMPTED, None
        if persisted == intended:
            return MemoryWriteDisposition.PERSISTED, None
        if persisted == 0:
            # Policy declined every intended write. Nothing failed, so this is
            # not a degradation — but memory_written is false and the journal
            # says why.
            log.info(
                "brain memory write skipped by policy namespace=%s intended=%d",
                namespace.key,
                intended,
            )
            return MemoryWriteDisposition.SKIPPED_BY_POLICY, None

        log.info(
            "brain memory write partially persisted namespace=%s persisted=%d intended=%d",
            namespace.key,
            persisted,
            intended,
        )
        return (
            MemoryWriteDisposition.PARTIAL,
            DegradationReason.MEMORY_WRITE_PARTIAL,
        )


def format_recalled_block(
    recalled: tuple[RecalledMemory, ...],
    *,
    max_items: int = 8,
    max_chars_per_item: int = 2_000,
    content_offsets: dict[str, int] | None = None,
) -> str:
    """Render recalled memory as fenced, attributed, untrusted context.

    Plain, labelled lines rather than a provider-specific structure: the same
    block has to be legible to any Engine, so it cannot assume one provider's
    formatting conventions. The fence and the header travel with the content
    so the trust classification does not depend on which Engine reads it.
    """

    if not recalled:
        return ""
    offsets = content_offsets or {}
    lines = [RECALL_BLOCK_BEGIN, RECALL_BLOCK_HEADER]
    for item in recalled[:max_items]:
        projection = project_recalled_content(
            item.content,
            max_chars=max_chars_per_item,
            offset=offsets.get(item.memory_id, 0),
        )
        continuation = (
            f" next_offset={projection.next_offset}" if projection.next_offset is not None else ""
        )
        lines.append(
            f"- source_id={item.memory_id} kind={item.kind} "
            f"chars={projection.offset}:{projection.offset + len(projection.content)}"
            f"/{projection.total_chars} sha256={projection.source_sha256}{continuation} "
            f"data={projection.content}"
        )
    lines.append(RECALL_BLOCK_END)
    return "\n".join(lines)


__all__ = [
    "DEFAULT_RECALL_KINDS",
    "DEFAULT_RECALL_LIMIT",
    "RECALL_BLOCK_BEGIN",
    "RECALL_BLOCK_END",
    "RECALL_BLOCK_HEADER",
    "BrainMemory",
    "BrainRecallPage",
    "format_recalled_block",
    "recall_scope",
    "sanitise_recalled_content",
    "write_scope",
]
