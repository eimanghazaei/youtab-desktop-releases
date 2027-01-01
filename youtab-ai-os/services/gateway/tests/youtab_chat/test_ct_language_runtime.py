"""Contracts for per-turn language resolution in the Chat runtime.

`app.i18n.resolver` owns the precedence rules and is tested on its own. What is
tested here is the wiring: that Chat actually consults it, that the established-
thread signal is derived honestly, and that the resolved decision reaches the
model as an instruction rather than being left to per-engine inference.

The bug this replaces is subtle. `D_LANGUAGE_MIRRORING` tells the engine to
mirror the user's language, which sounds equivalent — but it is decided
per-engine, is invisible after the fact, and cannot see a stored preference at
all. A user who set Persian in their profile and then pasted an English error
message got an English answer, and nothing recorded why.
"""

from __future__ import annotations

import pytest
from app.i18n.languages import DEFAULT_LANGUAGE
from app.i18n.resolver import LanguageSource
from app.youtab_chat.language import establish_thread_language, resolve_turn_language
from app.youtab_chat.personality.directives import (
    BASELINE_DIRECTIVES,
    build_resolved_language_directive,
)
from app.youtab_chat.personality.injector import prepend_system_directives
from app.youtab_chat.schemas import ChatMessageOut

FA = "fa-IR"
EN = "en-US"


def _msg(seq: int, role: str, content: str) -> ChatMessageOut:
    return ChatMessageOut(
        id=f"m{seq}",
        thread_id="t1",
        sequence=seq,
        role=role,
        content=content,
    )


# --------------------------------------------------------------- precedence


def test_profile_preference_outranks_the_message_language():
    """An explicit choice must survive one message in another language.

    This is the case plain mirroring cannot serve: the user chose Persian, then
    pasted an English stack trace. Mirroring answers in English.
    """
    decision = resolve_turn_language(
        user_language=FA,
        thread_language=None,
        message_text="TypeError: cannot read property of undefined",
        history=[],
    )
    assert decision.code == FA
    assert decision.source is LanguageSource.USER_PROFILE


def test_thread_preference_outranks_detection():
    decision = resolve_turn_language(
        user_language=None,
        thread_language=EN,
        message_text="سلام حال شما چطور است",
        history=[],
    )
    assert decision.code == EN
    assert decision.source is LanguageSource.THREAD_PREFERENCE


def test_profile_outranks_thread():
    decision = resolve_turn_language(
        user_language=FA, thread_language=EN, message_text=None, history=[]
    )
    assert decision.source is LanguageSource.USER_PROFILE
    assert decision.code == FA


def test_detected_message_wins_when_nothing_was_stated():
    """English is the fallback, not a cap."""
    decision = resolve_turn_language(
        user_language=None,
        thread_language=None,
        message_text="سلام، امروز چطور پیش رفت؟",
        history=[],
    )
    assert decision.code == FA
    assert decision.source is LanguageSource.DETECTED_MESSAGE


def test_platform_default_is_the_last_resort():
    decision = resolve_turn_language(
        user_language=None, thread_language=None, message_text="```\nx = 1\n```", history=[]
    )
    assert decision.code == DEFAULT_LANGUAGE.code
    assert decision.source is LanguageSource.PLATFORM_DEFAULT


# ------------------------------------------------- established thread language


def test_established_language_is_used_when_the_message_is_undetectable():
    """A bare code snippet in a Persian thread should stay Persian."""
    history = [_msg(i, "user", "سلام و درود بر شما") for i in range(1, 5)]
    decision = resolve_turn_language(
        user_language=None, thread_language=None, message_text="42", history=history
    )
    assert decision.code == FA
    assert decision.source is LanguageSource.THREAD_ESTABLISHED


def test_assistant_turns_do_not_establish_the_language():
    """Otherwise one resolution reinforces itself and the thread stops following."""
    history = [_msg(i, "assistant", "سلام، بله درست است") for i in range(1, 6)]
    assert establish_thread_language(history) is None


def test_a_bilingual_thread_has_no_established_language():
    """A 50/50 split is not an established language; guessing is worse than falling through."""
    history = [
        _msg(1, "user", "سلام حال شما چطور است"),
        _msg(2, "user", "hello how are you doing today"),
        _msg(3, "user", "امروز هوا خیلی خوب است"),
        _msg(4, "user", "the weather is quite nice today"),
    ]
    assert establish_thread_language(history) is None


def test_empty_history_establishes_nothing():
    assert establish_thread_language([]) is None


def test_established_language_reads_only_the_recent_window():
    """An old exchange must not outvote the recent shape of the conversation."""
    old = [_msg(i, "user", "hello there my friend") for i in range(1, 21)]
    recent = [_msg(i, "user", "سلام دوست من حال شما") for i in range(21, 29)]
    assert establish_thread_language(old + recent) == FA


# ------------------------------------------------------------- the directive


def test_directive_states_the_resolved_language():
    decision = resolve_turn_language(
        user_language=FA, thread_language=None, message_text=None, history=[]
    )
    directive = build_resolved_language_directive(decision)
    assert directive.id == "resolved_language"
    assert "Persian" in directive.body or "فارسی" in directive.body


def test_explicit_choice_produces_a_binding_instruction():
    """An explicit choice must hold even against a differing message."""
    decision = resolve_turn_language(
        user_language=FA, thread_language=None, message_text=None, history=[]
    )
    body = build_resolved_language_directive(decision).body
    assert "explicit choice" in body
    assert "even if" in body


def test_inferred_choice_produces_a_yielding_instruction():
    """A guess must not override the user writing in something else next turn."""
    decision = resolve_turn_language(
        user_language=None,
        thread_language=None,
        message_text="سلام، حال شما چطور است؟",
        history=[],
    )
    body = build_resolved_language_directive(decision).body
    assert "follow them instead" in body


def test_directive_forbids_announcing_the_language_choice():
    for user_language in (FA, None):
        decision = resolve_turn_language(
            user_language=user_language,
            thread_language=None,
            message_text="سلام",
            history=[],
        )
        assert "Never announce" in build_resolved_language_directive(decision).body


# ------------------------------------------------------------- the injection


def test_resolved_directive_is_appended_after_the_baseline():
    """Last position means it wins on conflict with the general principle.

    The property is unchanged; the packaging is not. The resolved-language
    directive now rides in its OWN system message after the baseline block,
    instead of being concatenated onto the end of it, so the large block stays
    byte-identical across requests and a provider-side prompt cache can hold it.
    Order is still what makes the specific instruction beat the general one.
    """
    decision = resolve_turn_language(
        user_language=FA, thread_language=None, message_text=None, history=[]
    )
    messages = prepend_system_directives([_msg(1, "user", "hi")], language=decision)
    system_bodies = [m.content for m in messages if m.role == "system"]
    assert len(system_bodies) == 2, "baseline block and language decision are separate messages"
    combined = "\n\n".join(system_bodies)
    assert "resolved language" in combined.lower()
    assert combined.index("Operating principle — language.") < combined.index(
        "Operating principle — resolved language"
    )


def test_omitting_the_language_preserves_the_previous_behaviour_exactly():
    """The pure directive tests depend on this seam staying additive."""
    history = [_msg(1, "user", "hi")]
    without = prepend_system_directives(history)
    assert "resolved language" not in without[0].content.lower()
    assert len(without[0].content) == len("\n\n".join(d.body for d in BASELINE_DIRECTIVES))


def test_injection_does_not_mutate_the_caller_history():
    history = [_msg(1, "user", "سلام")]
    snapshot = list(history)
    decision = resolve_turn_language(
        user_language=None, thread_language=None, message_text="سلام", history=history
    )
    prepend_system_directives(history, language=decision)
    assert history == snapshot


def test_baseline_directives_are_not_mutated_by_injection():
    """The baseline is a module-level tuple shared by every request."""
    before = tuple(BASELINE_DIRECTIVES)
    decision = resolve_turn_language(
        user_language=FA, thread_language=None, message_text=None, history=[]
    )
    prepend_system_directives([_msg(1, "user", "hi")], language=decision)
    assert tuple(BASELINE_DIRECTIVES) == before
    assert all(d.id != "resolved_language" for d in BASELINE_DIRECTIVES)


@pytest.mark.parametrize("text", ["سلام", "salam", "hello", "", None])
def test_resolution_never_raises_on_ordinary_input(text):
    decision = resolve_turn_language(
        user_language=None, thread_language=None, message_text=text, history=[]
    )
    assert decision.code
    assert decision.source is not None


# ------------------------------------------------------------- the endpoint
#
# Everything above tests the pieces. These test that the Chat endpoint actually
# assembles them — which is the part that was missing entirely: the resolver
# shipped in #197 and no runtime path called it.


@pytest.fixture
def as_user(request):
    """Drive the endpoint as a user with (or without) a stored preference."""
    from app.auth.dependencies import get_current_user
    from app.main import app

    def _apply(language: str | None):
        app.dependency_overrides[get_current_user] = lambda: {
            "user_id": "ct_user_layer1",
            "username": "ct_user_layer1",
            "role": "tenant_admin",
            "tenant_id": "ct_tenant_layer1",
            "must_change_password": False,
            "mfa_enabled": False,
            "language": language,
        }

    request.addfinalizer(lambda: app.dependency_overrides.pop(get_current_user, None))
    return _apply


@pytest.fixture
def thread_pinned_to(request):
    """Pin the thread's stored language without needing a database."""
    from app.main import app
    from app.youtab_chat.deps import get_conversation_repo_factory

    def _apply(language: str | None):
        class _Repo:
            async def read_thread_language(self, **_kwargs):
                return language

        app.dependency_overrides[get_conversation_repo_factory] = lambda: _Repo()

    request.addfinalizer(lambda: app.dependency_overrides.pop(get_conversation_repo_factory, None))
    return _apply


def _post(client, content: str):
    return client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json={"schema_version": "1.0", "content": content, "files": []},
    )


def _system_message(executor) -> str:
    """Everything the model is told before the conversation starts.

    Reads ALL leading system messages, not just the first. The personality
    block was split in two on 2026-08-06: a large, byte-stable head that a
    provider-side prompt cache can hold across requests, and a small per-turn
    tail carrying the resolved-language decision. Concatenating them here keeps
    these tests asserting what the MODEL sees — which is unchanged — rather than
    how the request happens to be packaged, which is what actually moved.
    """
    request = executor.last_request
    assert request is not None, "the executor was never reached"
    assert request.messages[0].role == "system"
    leading = []
    for message in request.messages:
        if message.role != "system":
            break
        leading.append(message.content or "")
    return "\n\n".join(leading)


def test_endpoint_sends_the_profile_language_even_against_the_message(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
    as_user,
    thread_pinned_to,
):
    """The whole point of the phase, end to end.

    Persian in the profile, an English stack trace in the message. Mirroring
    alone answers in English; the resolved directive must say Persian.
    """
    as_user(FA)
    thread_pinned_to(None)

    assert _post(ct_test_client, "TypeError: undefined is not a function").status_code == 200

    system = _system_message(ct_mock_executor_resolver)
    assert "resolved language (authoritative)" in system
    assert "Respond in Persian" in system
    assert "explicit choice" in system


def test_endpoint_uses_a_thread_pin_when_the_profile_is_unset(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
    as_user,
    thread_pinned_to,
):
    """A thread pin governs a user who never set a profile preference.

    It does NOT outrank one who did — rule 1 sits above rule 2 in the resolver,
    so a stated profile choice wins and the pin applies to everyone else. That
    ordering is the platform rule, not this endpoint's; the endpoint's job is
    only to hand both values over in the right slots.
    """
    as_user(None)
    thread_pinned_to(EN)

    _post(ct_test_client, "سلام")

    system = _system_message(ct_mock_executor_resolver)
    assert "Respond in English" in system
    assert "explicit choice" in system, "a thread pin is a stated choice, not a guess"


def test_endpoint_keeps_the_profile_above_a_conflicting_thread_pin(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
    as_user,
    thread_pinned_to,
):
    """Pins the precedence so a future change to it has to be deliberate."""
    as_user(FA)
    thread_pinned_to(EN)

    _post(ct_test_client, "سلام")

    system = _system_message(ct_mock_executor_resolver)
    assert "Respond in Persian" in system
    assert "Respond in English" not in system


def test_endpoint_follows_the_message_when_nothing_is_stored(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
    as_user,
    thread_pinned_to,
):
    as_user(None)
    thread_pinned_to(None)

    _post(ct_test_client, "سلام، امروز چطور پیش رفت؟")

    system = _system_message(ct_mock_executor_resolver)
    assert "Respond in Persian" in system
    assert "follow them instead" in system, "an inferred language must stay yielding"


def test_endpoint_still_carries_the_baseline_persona(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
    as_user,
    thread_pinned_to,
):
    """The language directive is additive; it must not displace the persona.

    Narrowed from "every baseline directive" to "every CORE directive" on
    2026-08-06. A turn now carries only the directives it can use, and "hello"
    can use none of the conditional ones — asserting the OWASP codegen rules
    reach a greeting would be pinning the 2,553 characters of per-turn waste
    that change removed. What must never be situational is the core set, and
    that is what this now checks.
    """
    from app.youtab_chat.personality.directives import CORE_DIRECTIVES, EXTENDED_DIRECTIVES

    as_user(FA)
    thread_pinned_to(None)

    _post(ct_test_client, "hello")

    system = _system_message(ct_mock_executor_resolver)
    for directive in CORE_DIRECTIVES:
        assert directive.body in system, directive.id
    for directive in EXTENDED_DIRECTIVES:
        assert directive.body not in system, f"{directive.id} is not needed by a greeting"


def test_endpoint_survives_a_thread_language_read_failure(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
    as_user,
):
    """A preference lookup must never be able to fail a turn.

    The thread read is a soft signal. If it raises — a lock timeout, a replica
    hiccup — the turn should still be answered using what is left, not 500.
    """
    from app.main import app
    from app.youtab_chat.deps import get_conversation_repo_factory

    class _BrokenRepo:
        async def read_thread_language(self, **_kwargs):
            raise RuntimeError("thread language unavailable")

    app.dependency_overrides[get_conversation_repo_factory] = lambda: _BrokenRepo()
    try:
        as_user(FA)
        assert _post(ct_test_client, "hello").status_code == 200
        assert "Respond in Persian" in _system_message(ct_mock_executor_resolver)
    finally:
        app.dependency_overrides.pop(get_conversation_repo_factory, None)
