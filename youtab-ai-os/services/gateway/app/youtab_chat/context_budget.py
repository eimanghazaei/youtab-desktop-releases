"""Token-aware active-context assembly for Youtab Chat.

The persisted conversation may be arbitrarily long. This module decides what
one model request receives. It never edits or deletes persisted history.

The estimator is deliberately conservative and provider-neutral. Exact provider
tokenizers may replace it behind this seam later; until then, under-estimating
is more dangerous than over-estimating because it can trigger provider context
overflow after user data has already been persisted.

Prompt-cache policy is also expressed here as request-shape discipline:
stable system directives stay first, selected history keeps canonical order,
and volatile user content stays last. DeepSeek's provider-managed cache needs
no extra wire field; deterministic prefixes are what make its automatic cache
useful.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from app.core.limits_policy import resolve_int
from app.engine_registry import get_engine_registry

from .schemas import RECALL_MESSAGE_ID, ChatMessageOut

log = logging.getLogger(__name__)

# Real technical constants, not commercial plan limits. Each is a fact about the
# provider or about the estimator, and none of them is a product opinion:
#
# * _DEFAULT_ENGINE_CONTEXT — used ONLY when the engine registry cannot answer.
#   Fail-closed: the alternative is sending an unbounded prompt to a model whose
#   capacity we do not know.
# * _PROVIDER_SAFETY_MARGIN — headroom against disagreement between our
#   estimator and the provider's real tokenizer.
# * the two overhead terms — estimator arithmetic, not ceilings.
_DEFAULT_ENGINE_CONTEXT = 8_192
_PROVIDER_SAFETY_MARGIN = 512
_MESSAGE_OVERHEAD_TOKENS = 8
_FILE_REF_OVERHEAD_TOKENS = 32
_TOOL_CALL_OVERHEAD_TOKENS = 32
_TOOL_DEFINITION_OVERHEAD_TOKENS = 16

#: Optional operator ceiling on the NUMBER of messages one request may carry.
#:
#: This was a compiled 200 calling itself an emergency safeguard, and it was the
#: last compiled ceiling on the live chat path after the reasoning pins and the
#: context ladder came out. Nothing technical sits at 200: the token budget below
#: is the physical bound, and the rows are already all in memory by the time this
#: runs — ``load_thread_history`` does a single unlimited
#: ``SELECT ... ORDER BY sequence`` — so declining to SELECT a message the budget
#: could afford saves nothing and loses history.
#:
#: It also did not bind at Free's 32,768 tokens (~208 estimated tokens per
#: message exhausts the budget near 157 messages), which is exactly why it was
#: dangerous: raise the entitlement and this silently becomes the operative
#: ceiling, dropping the oldest turns while token room remains.
#:
#: ``None`` — the default — means the token budget is the only bound.
MAX_ACTIVE_CONTEXT_MESSAGES: int | None = resolve_int(
    "CHAT_MAX_ACTIVE_CONTEXT_MESSAGES",
    default=None,
    constant="MAX_ACTIVE_CONTEXT_MESSAGES",
    module="app.youtab_chat.context_budget",
    allow_unbounded=True,
)

#: Optional operator override for the default output budget. When set it
#: replaces :func:`recommended_output_tokens`' heuristic entirely.
MAX_OUTPUT_TOKENS: int | None = resolve_int(
    "CHAT_MAX_OUTPUT_TOKENS",
    default=None,
    constant="MAX_OUTPUT_TOKENS",
    module="app.youtab_chat.context_budget",
    allow_unbounded=True,
)

_REASONING_RESERVE: dict[str, int] = {
    "none": 0,
    "low": 512,
    "medium": 2_048,
    "high": 4_096,
}


@dataclass(frozen=True)
class ContextBudgetReport:
    """Privacy-safe accounting for one assembled request."""

    engine_context_limit: int
    #: Renamed from ``adaptive_context_limit``. There is nothing adaptive left:
    #: the number is the tenant's entitlement intersected with the engine's real
    #: capacity, not a guess derived from how long the newest message was.
    effective_context_limit: int
    #: The entitlement that produced it, or ``None`` when governance could not
    #: answer and the engine's capacity was the only bound. Carried so a log line
    #: can distinguish "entitled to this much" from "we could not find out".
    entitled_context_tokens: int | None
    reserved_output_tokens: int
    reserved_reasoning_tokens: int
    tool_definition_tokens: int
    estimated_before_tokens: int
    estimated_after_tokens: int
    dropped_messages: int
    stable_prefix_tokens: int
    prompt_cache_capable: bool
    prompt_cache_eligible: bool


@dataclass(frozen=True)
class BudgetedContext:
    messages: tuple[ChatMessageOut, ...]
    report: ContextBudgetReport


def estimate_text_tokens(text: str | None) -> int:
    """Conservative mixed-language estimate.

    Two Unicode code points per token is intentionally stricter than common
    English-only four-character heuristics and is safer for Persian, code,
    punctuation-heavy JSON, and mixed-language content.
    """

    if not text:
        return 0
    return max(1, math.ceil(len(text) / 2))


def estimate_message_tokens(message: ChatMessageOut) -> int:
    files = getattr(message, "files", None) or []
    tool_calls = getattr(message, "tool_calls", None) or []
    return (
        _MESSAGE_OVERHEAD_TOKENS
        + estimate_text_tokens(getattr(message, "content", None))
        + len(files) * _FILE_REF_OVERHEAD_TOKENS
        + estimate_text_tokens(getattr(message, "tool_call_id", None))
        + sum(
            _TOOL_CALL_OVERHEAD_TOKENS
            + estimate_text_tokens(call.id)
            + estimate_text_tokens(call.function.name)
            + estimate_text_tokens(call.function.arguments)
            for call in tool_calls
        )
    )


def estimate_messages_tokens(messages: Iterable[ChatMessageOut]) -> int:
    return sum(estimate_message_tokens(message) for message in messages)


def estimate_tool_definition_tokens(tools: Sequence[Mapping[str, object]]) -> int:
    """Conservative cost of tool schemas sent alongside model messages."""
    total = 0
    for tool in tools:
        try:
            serialized = json.dumps(
                tool, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError) as error:
            raise ValueError("tool definition is not JSON serializable") from error
        total += _TOOL_DEFINITION_OVERHEAD_TOKENS + estimate_text_tokens(serialized)
    return total


def group_tool_history(messages: Sequence[ChatMessageOut]) -> tuple[tuple[int, ...], ...]:
    """Keep a model tool proposal and all its results as one context unit.

    A partial exchange is invalid model history. In particular, a budget must
    never retain a tool result after dropping the assistant call that named it.
    """
    groups: list[tuple[int, ...]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.role == "tool":
            raise ValueError("tool result has no preceding assistant tool call")
        calls = message.tool_calls if message.role == "assistant" else []
        if not calls:
            groups.append((index,))
            index += 1
            continue

        expected = {call.id for call in calls}
        seen: set[str] = set()
        group = [index]
        index += 1
        while index < len(messages) and messages[index].role == "tool":
            result_id = messages[index].tool_call_id
            if result_id not in expected or result_id in seen:
                raise ValueError("tool result does not match one pending tool call")
            assert result_id is not None  # ChatMessageOut validates this shape.
            seen.add(result_id)
            group.append(index)
            index += 1
        if seen != expected:
            raise ValueError("assistant tool call is missing a matching result")
        groups.append(tuple(group))
    return tuple(groups)


def _engine_descriptor(model_identity):
    try:
        return get_engine_registry().engine_for(
            model_identity.provider,
            model_identity.variant,
        )
    except Exception:  # fail closed to a conservative technical budget
        return None


def _engine_context_limit(model_identity) -> int:
    descriptor = _engine_descriptor(model_identity)
    if descriptor is None:
        return _DEFAULT_ENGINE_CONTEXT
    value = int(getattr(descriptor.capabilities, "context_window", 0) or 0)
    return value if value > 0 else _DEFAULT_ENGINE_CONTEXT


def _prompt_cache_capable(model_identity) -> bool:
    descriptor = _engine_descriptor(model_identity)
    return bool(descriptor is not None and getattr(descriptor.capabilities, "prompt_cache", False))


def _latest_user_message(messages: Sequence[ChatMessageOut]) -> ChatMessageOut | None:
    for message in reversed(messages):
        if getattr(message, "role", None) == "user":
            return message
    return None


def _effective_context_limit(
    *,
    engine_limit: int,
    active_context_tokens: int | None,
) -> int:
    """The largest context this turn may occupy: entitlement ∩ engine capacity.

    Owner mandate §7 replaced what used to be here — a compiled ladder keyed on
    how long the newest message was::

        if not has_files and latest_tokens <= 64:    return min(engine_limit, 4_096)
        if not has_files and latest_tokens <= 512:   return min(engine_limit, 16_384)
        if not has_files and latest_tokens <= 4_096: return min(engine_limit, 65_536)

    Its stated purpose was to stop a greeting dragging a long thread into the
    request. Its actual effect was that a short message in a long conversation
    lost that conversation: a four-word follow-up collapsed the model's view to
    4,096 tokens no matter how much the tenant was entitled to, so the platform
    forgot what it was talking about precisely when a user typed "and then?".
    Turn length is evidence about the newest message; it is not evidence about
    how much context answering it needs.

    The authority is now the tenant's ``active_context_tokens`` entitlement — a
    field the contract has always declared for exactly this purpose and which no
    runtime path read. ``None`` means the entitlement could not be resolved, and
    is NOT a compiled fallback: the turn is then bound by the engine's own
    ``context_window``, which is a physical property of the provider rather than
    an opinion held by this module.

    This does not pad. :func:`budget_messages` selects messages that EXIST and
    fit, so a short thread sends exactly what it sent before; the ladder was
    discarding history that existed, and that was the defect.
    """

    if active_context_tokens is not None and active_context_tokens > 0:
        return min(engine_limit, active_context_tokens)
    return engine_limit


def recommended_output_tokens(messages: Sequence[ChatMessageOut]) -> int:
    """Dynamic default output budget when the caller did not choose one.

    The 512 / 2,048 / 8,192 / 4,096 ladder below is the same defective inference
    the input-context ladder made — it guesses how long an ANSWER should be from
    how long the QUESTION was. It is kept as a heuristic default rather than
    deleted outright because something has to be sent when the caller names no
    number, and it is now overridable in one place: set CHAT_MAX_OUTPUT_TOKENS
    and the guess is not consulted at all.
    """

    if MAX_OUTPUT_TOKENS is not None:
        return MAX_OUTPUT_TOKENS

    latest = _latest_user_message(messages)
    latest_tokens = estimate_message_tokens(latest) if latest else 0
    has_files = bool(latest and (getattr(latest, "files", None) or []))

    if not has_files and latest_tokens <= 64:
        return 512
    if not has_files and latest_tokens <= 512:
        return 2_048
    if has_files or latest_tokens > 4_096:
        return 8_192
    return 4_096


def budget_messages(
    *,
    model_identity,
    messages: Sequence[ChatMessageOut],
    reserved_output_tokens: int,
    reasoning_effort: str,
    active_context_tokens: int | None = None,
    tools: Sequence[Mapping[str, object]] = (),
) -> BudgetedContext:
    """Return a token-bounded model-visible projection of persisted history.

    System directives and the latest user message are mandatory. Remaining
    messages are selected newest-first, then restored to canonical order.
    Persisted history is never mutated.

    ``active_context_tokens`` is the tenant's entitled per-request context,
    resolved by the caller because only the caller has a tenant. ``None`` means
    it could not be resolved and the engine's own capacity is the only bound —
    see :func:`_effective_context_limit`.
    """

    original = tuple(messages)
    groups = group_tool_history(original)
    engine_limit = _engine_context_limit(model_identity)
    effective_limit = _effective_context_limit(
        engine_limit=engine_limit,
        active_context_tokens=active_context_tokens,
    )
    reasoning_reserve = _REASONING_RESERVE.get(reasoning_effort, 0)
    tool_definition_tokens = estimate_tool_definition_tokens(tools)
    available_input = (
        effective_limit
        - max(1, reserved_output_tokens)
        - reasoning_reserve
        - _PROVIDER_SAFETY_MARGIN
        - tool_definition_tokens
    )
    if tools and available_input <= 0:
        raise ValueError("tool definitions exceed available model context")
    # Preserve the existing 256-token minimum for legacy text-only chat. Tool
    # requests must never use that floor to exceed the actual engine capacity.
    input_budget = available_input if tools else max(256, available_input)

    system_indices = [
        index
        for index, message in enumerate(original)
        # Both directive roles are mandatory; never downgrade developer text
        # into a user turn or discard it as ordinary old conversation history.
        if getattr(message, "role", None) in {"system", "developer"}
    ]
    latest_user_index = next(
        (
            index
            for index in range(len(original) - 1, -1, -1)
            if getattr(original[index], "role", None) == "user"
        ),
        None,
    )

    mandatory_indices = set(system_indices)
    if latest_user_index is not None:
        mandatory_indices.add(latest_user_index)

    # The Brain's recall block is retained like a directive even though it is
    # deliberately NOT a directive.
    #
    # It used to be a system message, so it was mandatory as a side effect of
    # its role. It now uses the assistant role plus an explicit
    # ``untrusted_evidence`` envelope because stored user text must be neither
    # platform policy nor authenticated current-task intent (ADR-0038 §4).
    # That correction, on its own, made recall evictable because it is not a
    # system directive or the latest user message. It could otherwise compete
    # for leftover budget and disappear while the Brain's journal still
    # recorded a non-zero recall_count; the turn would then answer without the
    # Memory it says it used.
    #
    # Trust and retention are separate decisions. The role decides whether the
    # Engine may obey it; membership here decides whether the Engine sees it.
    mandatory_indices.update(
        index
        for index, message in enumerate(original)
        if getattr(message, "id", None) == RECALL_MESSAGE_ID
    )

    # A tool result at the end is the live input for the next model step. Keep
    # its whole assistant-call/result exchange, just as the latest user task is
    # kept. Dropping it would make the model repeat or invent the tool outcome.
    latest_tool_exchange = groups[-1] if groups and original[-1].role == "tool" else ()
    mandatory_indices.update(latest_tool_exchange)

    selected_indices = {
        index
        for group in groups
        if any(index in mandatory_indices for index in group)
        for index in group
    }
    used = sum(estimate_message_tokens(original[index]) for index in selected_indices)
    if used > input_budget:
        if latest_tool_exchange:
            raise ValueError("latest tool exchange exceeds available model context")
        if tools:
            raise ValueError("tool definitions leave insufficient model context")

    for group in reversed(groups):
        # The optional message-count limit counts the whole tool exchange. A
        # group that does not fit is skipped rather than split.
        if all(index in selected_indices for index in group):
            continue
        if MAX_ACTIVE_CONTEXT_MESSAGES is not None and (
            len(selected_indices) + len(group) > MAX_ACTIVE_CONTEXT_MESSAGES
        ):
            continue
        cost = sum(estimate_message_tokens(original[index]) for index in group)
        if used + cost > input_budget:
            continue
        selected_indices.update(group)
        used += cost

    selected = tuple(original[index] for index in sorted(selected_indices))
    before = estimate_messages_tokens(original)
    after = estimate_messages_tokens(selected)
    stable_prefix_tokens = sum(estimate_message_tokens(original[index]) for index in system_indices)
    cache_capable = _prompt_cache_capable(model_identity)
    cache_eligible = cache_capable and stable_prefix_tokens >= 64

    report = ContextBudgetReport(
        engine_context_limit=engine_limit,
        effective_context_limit=effective_limit,
        entitled_context_tokens=active_context_tokens,
        reserved_output_tokens=reserved_output_tokens,
        reserved_reasoning_tokens=reasoning_reserve,
        tool_definition_tokens=tool_definition_tokens,
        estimated_before_tokens=before,
        estimated_after_tokens=after,
        dropped_messages=len(original) - len(selected),
        stable_prefix_tokens=stable_prefix_tokens,
        prompt_cache_capable=cache_capable,
        prompt_cache_eligible=cache_eligible,
    )

    # Routine per-request accounting, not an anomaly: this fires on every
    # request, so it belongs at info. Emitting it at warning made ordinary
    # traffic look like a problem and buried real warnings.
    log.info(
        "context_budget engine_context_limit=%d effective_context_limit=%d "
        "entitled_context_tokens=%s "
        "reserved_output_tokens=%d reserved_reasoning_tokens=%d tool_definition_tokens=%d "
        "estimated_before_tokens=%d estimated_after_tokens=%d "
        "dropped_messages=%d stable_prefix_tokens=%d "
        "prompt_cache_capable=%s prompt_cache_eligible=%s",
        report.engine_context_limit,
        report.effective_context_limit,
        report.entitled_context_tokens,
        report.reserved_output_tokens,
        report.reserved_reasoning_tokens,
        report.tool_definition_tokens,
        report.estimated_before_tokens,
        report.estimated_after_tokens,
        report.dropped_messages,
        report.stable_prefix_tokens,
        report.prompt_cache_capable,
        report.prompt_cache_eligible,
    )

    return BudgetedContext(messages=selected, report=report)


__all__ = [
    "MAX_ACTIVE_CONTEXT_MESSAGES",
    "MAX_OUTPUT_TOKENS",
    "BudgetedContext",
    "ContextBudgetReport",
    "budget_messages",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "estimate_text_tokens",
    "recommended_output_tokens",
]
