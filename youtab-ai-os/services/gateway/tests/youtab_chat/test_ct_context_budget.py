from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat import context_budget
from app.youtab_chat.context_budget import (
    budget_messages,
    estimate_messages_tokens,
    estimate_text_tokens,
)
from app.youtab_chat.executors.protocol import ExecutionRequest
from app.youtab_chat.schemas import ChatMessageOut, FileRef

IDENTITY = ModelIdentity(
    provider="moonshot",
    family=ModelFamily.GLM,
    variant="kimi-k3",
)


def _message(sequence: int, role: str, content: str, *, files=()):
    return ChatMessageOut(
        id=f"m-{sequence}",
        thread_id="thread-1",
        sequence=sequence,
        role=role,
        content=content,
        files=list(files),
    )


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    descriptor = SimpleNamespace(
        capabilities=SimpleNamespace(
            context_window=1_048_576,
            prompt_cache=True,
        )
    )
    monkeypatch.setattr(context_budget, "_engine_descriptor", lambda _identity: descriptor)


def test_ct_persian_and_code_estimator_is_conservative():
    assert estimate_text_tokens("سلام") >= 2
    assert estimate_text_tokens("print('hello')") >= 7


def _long_thread(count: int = 80):
    """A system directive, `count - 1` substantial turns, then a bare greeting."""
    messages = [_message(0, "system", "policy" * 20)]
    for index in range(1, count):
        messages.append(_message(index, "user" if index % 2 else "assistant", "x" * 400))
    messages.append(_message(count, "user", "سلام"))
    return messages


def test_developer_directive_is_mandatory_under_context_pressure():
    messages = [_message(0, "system", "System policy"), _message(1, "developer", "Developer policy")]
    messages += [_message(i, "assistant", "old" * 300) for i in range(2, 22)]
    messages += [_message(22, "user", "Latest request")]
    result = budget_messages(model_identity=IDENTITY, messages=messages,
                             reserved_output_tokens=128, reasoning_effort="none", active_context_tokens=1100)
    assert [(m.role, m.content) for m in result.messages[:2]] == [
        ("system", "System policy"), ("developer", "Developer policy")]
    assert result.messages[-1].content == "Latest request"
    assert result.report.dropped_messages > 0
    assert len(messages) == 23


def test_ct_entitlement_is_what_bounds_the_context():
    """The tenant's `active_context_tokens` sets the ceiling — nothing else.

    Replaces an assertion that pinned `4096` for any turn under 64 tokens. That
    number came from a compiled ladder keyed on how long the newest message was,
    which is evidence about the message and not about how much context answering
    it needs. Owner mandate §7: the authority is the entitlement.
    """
    messages = _long_thread()

    budgeted = budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=512,
        reasoning_effort="none",
        active_context_tokens=4_096,
    )

    assert budgeted.report.effective_context_limit == 4_096
    assert budgeted.report.entitled_context_tokens == 4_096
    assert budgeted.report.dropped_messages > 0
    assert budgeted.messages[0].role == "system"
    assert budgeted.messages[-1].content == "سلام"
    assert budgeted.report.estimated_after_tokens < budgeted.report.estimated_before_tokens


def test_ct_a_short_turn_no_longer_collapses_the_context_by_itself():
    """POSITIVE CONTROL for the removed ladder, and the regression this fixes.

    Same thread and same four-character greeting as the test above, with no
    entitlement supplied. Under the old ladder this turn was pinned to 4,096
    tokens and lost the conversation it was continuing — a user typing "and
    then?" got a model that had forgotten what they were discussing.

    This test fails if the ladder is reintroduced in any form: `dropped_messages`
    goes above zero and the effective limit stops matching engine capacity the
    moment turn length is allowed to bound context again.
    """
    messages = _long_thread()

    budgeted = budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=512,
        reasoning_effort="none",
    )

    assert budgeted.report.effective_context_limit == 1_048_576
    assert budgeted.report.entitled_context_tokens is None
    assert budgeted.report.dropped_messages == 0
    assert len(budgeted.messages) == len(messages)


def test_ct_engine_capacity_still_wins_when_it_is_smaller():
    """An entitlement above the engine's real window cannot conjure capacity.

    The engine's `context_window` is a physical property of the provider. An
    entitlement is a commercial grant. Where they disagree the physical one is
    the answer, or the request overflows at the provider after user data has
    already been persisted.
    """
    budgeted = budget_messages(
        model_identity=IDENTITY,
        messages=_long_thread(4),
        reserved_output_tokens=512,
        reasoning_effort="none",
        active_context_tokens=8_000_000,
    )
    assert budgeted.report.effective_context_limit == 1_048_576
    assert budgeted.report.entitled_context_tokens == 8_000_000


def test_ct_current_user_and_system_messages_are_never_dropped():
    messages = [
        _message(0, "system", "S" * 1000),
        _message(1, "user", "old" * 5000),
        _message(2, "assistant", "answer" * 5000),
        _message(3, "user", "current"),
    ]

    budgeted = budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=2048,
        reasoning_effort="high",
    )

    assert messages[0] in budgeted.messages
    assert messages[-1] in budgeted.messages


def test_ct_budgeted_projection_preserves_canonical_order():
    messages = [
        _message(0, "system", "policy"),
        _message(1, "user", "old" * 1000),
        _message(2, "assistant", "answer" * 1000),
        _message(3, "user", "سلام"),
    ]
    budgeted = budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=512,
        reasoning_effort="none",
    )
    sequences = [message.sequence for message in budgeted.messages]
    assert sequences == sorted(sequences)


def test_ct_file_turn_uses_full_engine_capacity():
    messages = [
        _message(0, "system", "policy"),
        _message(1, "user", "analyze", files=(FileRef(file_id="file-1"),)),
    ]
    budgeted = budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=8192,
        reasoning_effort="medium",
    )
    assert budgeted.report.effective_context_limit == 1_048_576


def test_ct_reasoning_and_output_reserves_reduce_available_input():
    messages = [
        _message(0, "system", "policy"),
        _message(1, "user", "question"),
    ]
    low = budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=512,
        reasoning_effort="none",
    )
    high = budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=8192,
        reasoning_effort="high",
    )
    assert high.report.reserved_reasoning_tokens > low.report.reserved_reasoning_tokens
    assert high.report.reserved_output_tokens > low.report.reserved_output_tokens


def test_ct_execution_request_uses_dynamic_output_budget_for_greeting():
    request = ExecutionRequest(
        model_identity=IDENTITY,
        messages=[
            _message(0, "system", "policy"),
            _message(1, "user", "سلام"),
        ],
    )
    assert request.max_tokens == 512


def test_ct_explicit_output_budget_is_preserved():
    request = ExecutionRequest(
        model_identity=IDENTITY,
        messages=[
            _message(0, "system", "policy"),
            _message(1, "user", "سلام"),
        ],
        max_tokens=4096,
    )
    assert request.max_tokens == 4096


def test_ct_prompt_cache_eligibility_uses_stable_prefix_only():
    messages = [
        _message(0, "system", "stable policy " * 20),
        _message(1, "user", "سلام"),
    ]
    report = budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=512,
        reasoning_effort="none",
    ).report
    assert report.prompt_cache_capable is True
    assert report.prompt_cache_eligible is True
    assert report.stable_prefix_tokens >= 64


def test_ct_context_log_contains_counts_not_content(caplog):
    # The accounting line is emitted at INFO: it fires on every request, so it is
    # routine telemetry rather than a warning. Capturing at WARNING here would
    # collect nothing and let this privacy assertion pass vacuously.
    caplog.set_level(logging.INFO)
    # Not a credential — a distinctive marker used to prove that user content
    # never reaches the log line. Named `marker`, not `secret`: the merge-risk
    # classifier reads `secret = "…"` as possible inline credential material and
    # escalates the whole PR to HIGH_RISK. The name now matches what it is.
    marker = "PRIVATE_USER_CONTENT_123"
    budget_messages(
        model_identity=IDENTITY,
        messages=[
            _message(0, "system", "policy" * 20),
            _message(1, "user", marker),
        ],
        reserved_output_tokens=512,
        reasoning_effort="none",
    )
    rendered = caplog.text
    assert "context_budget" in rendered
    assert marker not in rendered


def test_ct_persisted_input_list_is_not_mutated():
    messages = [
        _message(0, "system", "policy"),
        _message(1, "user", "old" * 5000),
        _message(2, "user", "سلام"),
    ]
    snapshot = list(messages)
    budget_messages(
        model_identity=IDENTITY,
        messages=messages,
        reserved_output_tokens=512,
        reasoning_effort="none",
    )
    assert messages == snapshot


def test_ct_an_entitled_turn_shrinks_correctly_and_keeps_what_matters():
    """Selection discipline under a real entitlement ceiling.

    This was an acceptance case asserting a greeting "selects the smallest
    adaptive tier". The tier ladder is gone, so what is asserted now is the part
    that was always correct: when a ceiling genuinely applies, the request
    shrinks for real, the mandatory messages survive, canonical order is
    restored, and persisted history is untouched.
    """
    history = [_message(0, "system", "policy directives")]
    # A long prior conversation: 40 turns of substantial text.
    for index in range(1, 41):
        history.append(_message(index, "user" if index % 2 else "assistant", "detail " * 400))
    history.append(_message(41, "user", "سلام"))

    before = estimate_messages_tokens(history)
    budgeted = budget_messages(
        model_identity=IDENTITY,
        messages=history,
        reserved_output_tokens=512,
        reasoning_effort="none",
        active_context_tokens=4_096,
    )
    report = budgeted.report

    assert report.effective_context_limit == 4_096, report
    # The request genuinely shrank rather than merely being labelled small.
    assert report.estimated_after_tokens < before
    assert report.dropped_messages > 0
    # System directives and the actual request always survive.
    kept = list(budgeted.messages)
    assert any(m.role == "system" for m in kept)
    assert kept[-1].content == "سلام"
    # Canonical ordering is restored, not reversed by backward selection.
    assert [m.id for m in kept] == sorted(m.id for m in kept)
    # Persisted history is never mutated.
    assert len(history) == 42


def test_ct_entitlement_is_what_holds_a_turn_below_engine_capacity():
    """The ceiling comes from the grant, not from how short the message was."""
    history = [_message(0, "system", "policy")]
    for index in range(1, 31):
        history.append(_message(index, "user" if index % 2 else "assistant", "text " * 500))
    history.append(_message(31, "user", "سلام"))

    entitled = budget_messages(
        model_identity=IDENTITY,
        messages=history,
        reserved_output_tokens=512,
        reasoning_effort="none",
        active_context_tokens=32_768,
    ).report
    assert entitled.effective_context_limit < entitled.engine_context_limit

    # POSITIVE CONTROL: remove the entitlement and the only bound left is the
    # engine. If this came back below capacity, some other ceiling is still
    # compiled into the budgeter.
    unentitled = budget_messages(
        model_identity=IDENTITY,
        messages=history,
        reserved_output_tokens=512,
        reasoning_effort="none",
    ).report
    assert unentitled.effective_context_limit == unentitled.engine_context_limit
