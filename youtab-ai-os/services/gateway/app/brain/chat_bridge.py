"""Glue between the canonical chat surface and Simorgh (ADR-0038 §1, §5).

The chat handler is a deliberately linear pipeline so its OWASP audit can be
read straight down the source. Putting the Brain's shapes together inline
would have doubled its length, so the construction lives here and the handler
gains a handful of calls.

The one thing this module must get right is that recalled memory becomes a
*message the Engine sees*. Returning it beside the response — which is what
the legacy ``/v1/chat`` handler did with its ``semantic_context`` field, where
the value was assigned, never passed to the model, and echoed back in the JSON
body — is not integration. The recall message is inserted after the directives
and before the conversation, so it reads as established context rather than as
part of the user's latest turn.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from app.brain.contracts import BrainDecision, BrainRequest, Principal
from app.brain.engine_gateway import engine_ref
from app.cognitive.model_router.models import ModelIdentity
from app.office.scope import WorkspaceScope
from app.youtab_chat.schemas import RECALL_MESSAGE_ID, ChatMessageOut

#: The chat surface's name in the memory namespace and in provenance.
CHAT_SURFACE = "chat"

#: Synthetic ids for the recall message. Mirrors the directive injector's
#: convention so the two synthesised system messages look alike in a trace and
#: neither can be mistaken for a persisted row.
#: Stable id of the recall message. Public because the context budgeter must
#: protect it from eviction: when the block carried the system role it was
#: mandatory *by role*, and moving it to a user role for trust reasons silently
#: made it droppable under budget pressure. Trust and retention are different
#: properties and are now decided separately — the role says "do not obey
#: this", the id says "do not discard this".
_RECALL_MESSAGE_ID = RECALL_MESSAGE_ID
_RECALL_THREAD_ID = "system"


def brain_request_for(
    *,
    request_id: str,
    user: dict,
    thread_id: str,
    utterance: str,
    language: str | None,
    requested_tier: str | None,
    has_attachments: bool,
    memory_workspace: WorkspaceScope | None,
    memory_workspace_required: bool,
) -> BrainRequest:
    """Build the Brain's view of one chat turn.

    ``user`` is the authenticated dict the chat handler already carries; the
    two ids are read from it rather than re-derived, so the Brain's tenancy
    can never disagree with the handler's.
    """

    return BrainRequest(
        request_id=request_id,
        principal=Principal(
            tenant_id=user["tenant_id"],
            user_id=user["user_id"],
            surface=CHAT_SURFACE,
            session_id=thread_id,
        ),
        utterance=utterance,
        thread_id=thread_id,
        language=language,
        requested_tier=requested_tier,
        has_attachments=has_attachments,
        memory_workspace=memory_workspace,
        memory_workspace_required=memory_workspace_required,
    )


#: Recalled memory travels as prior assistant-visible evidence, never as an
#: authenticated user turn or a system directive.
#:
#: The system role is Simorgh's own voice — behavioural policy, identity, the
#: directives the platform stands behind. Recalled memory is user-authored
#: text read back out of a database, and placing it there granted stored text
#: the authority of a platform instruction: anything a user had once said
#: could be replayed to the Engine as though Simorgh were commanding it.
#:
#: The user role is also authority: it represents the authenticated current
#: task intent. Replaying stored text in that role lets recalled instructions
#: masquerade as a fresh request. ``assistant`` is the portable non-authority
#: role supported by every Engine adapter. A machine-readable evidence envelope
#: below makes that classification explicit without modifying, truncating, or
#: discarding the recalled block and its provenance.
RECALL_MESSAGE_ROLE = "assistant"

_RECALL_EVIDENCE_TYPE = "memory_evidence"
_RECALL_EVIDENCE_AUTHORITY = "untrusted_evidence"


def build_recall_message(recalled_block: str) -> ChatMessageOut | None:
    """Render recalled memory as structurally untrusted evidence, or ``None``.

    Returning ``None`` rather than an empty message matters: an empty turn
    spends context budget telling every Engine that Simorgh remembered
    nothing, and on a small local model that is a measurable share of the
    window. The complete fenced block is retained as a JSON string value so
    provenance and useful content survive byte-for-byte while its authority is
    separate from both authenticated user intent and system policy.
    """

    if not recalled_block.strip():
        return None
    return ChatMessageOut(
        id=_RECALL_MESSAGE_ID,
        thread_id=_RECALL_THREAD_ID,
        sequence=0,
        role=RECALL_MESSAGE_ROLE,
        content=json.dumps(
            {
                "type": _RECALL_EVIDENCE_TYPE,
                "authority": _RECALL_EVIDENCE_AUTHORITY,
                "instruction_authority": False,
                "content": recalled_block,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    )


def with_recalled_memory(
    messages: Sequence[ChatMessageOut],
    recalled_block: str,
) -> list[ChatMessageOut]:
    """Insert the recall message after the directives, before the conversation.

    Position is load-bearing, and it is the *second* control, not the first.
    Trust is structural: the block has the assistant role and an explicit
    untrusted-evidence envelope, so it is neither Simorgh's directive nor the
    authenticated user's current task intent. Position then decides legibility
    — ahead of the directives it would displace behavioural policy from the
    front of the window; deeper inside the conversation it would read as the
    thing the user just asked. Between the two, it reads as what it is: prior
    context, recalled rather than spoken this turn.

    Every leading system/developer directive keeps its original position and
    role. Recall cannot split that prefix or reorder later conversation turns.
    """

    recall_message = build_recall_message(recalled_block)
    if recall_message is None:
        return list(messages)

    ordered = list(messages)
    insert_at = next(
        (i for i, message in enumerate(ordered) if message.role not in {"system", "developer"}),
        len(ordered),
    )
    ordered.insert(insert_at, recall_message)
    return ordered


def decision_for_chat(
    *,
    identity: ModelIdentity,
    sovereignty_class: str,
    substituted: bool,
) -> BrainDecision:
    """Record the chat surface's engine selection in the Brain's vocabulary.

    ``substituted`` is passed through rather than inferred: the handler is the
    only place that knows whether the governed-admission gate replaced the
    selector's first choice, and a substitution the user is not told about is
    a silent one.
    """

    return BrainDecision(
        engine_ref=engine_ref(identity),
        sovereignty_class=sovereignty_class,
        selection_reason="chat_capability_routing",
        substituted=substituted,
    )


__all__ = [
    "CHAT_SURFACE",
    "RECALL_MESSAGE_ID",
    "RECALL_MESSAGE_ROLE",
    "brain_request_for",
    "build_recall_message",
    "decision_for_chat",
    "with_recalled_memory",
]
