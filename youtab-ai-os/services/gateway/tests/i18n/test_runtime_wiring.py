"""Contracts for the language resolver reaching every runtime that speaks.

The resolver and its precedence rules are tested in ``test_language_resolver``.
What is tested here is that the surfaces actually consult it, and — the part
that regressed silently before — that they all say the *same thing*.

The failure this guards against is not a crash. Chat had a language directive
and the Agents runtime had none, so the same user asking the same agent got a
Persian answer in Chat and an English one over the phone, with nothing in either
path recording that a choice had been made. Every assertion below is about that
class of divergence rather than about any single call site.
"""

from __future__ import annotations

import asyncio

import pytest
from app.agents.budgets import Budget, BudgetTracker
from app.brain.agent_run_ledger import ReplayLog
from app.agents.strategies import PlanAndSolveStrategy, ReActStrategy
from app.agents.strategies.base import StrategyContext
from app.i18n.instruction import language_instruction
from app.i18n.languages import (
    DEFAULT_LANGUAGE,
    LanguageNotSupported,
    tts_voice_for,
)
from app.i18n.preferences import describe, validate_preference
from app.i18n.resolver import LanguageSource, resolve_language
from app.memory.types import MemoryScope
from app.youtab_chat.personality.directives import build_resolved_language_directive

FA = "fa-IR"
NL = "nl-NL"

FA_STATED = resolve_language(user_preference=FA)
FA_INFERRED = resolve_language(message_text="سلام، حال شما چطور است؟")


# --------------------------------------------------------------- preferences


@pytest.mark.parametrize("alias", ["fa", "FA-IR", "fa-ir", " fa-IR "])
def test_aliases_canonicalise_to_one_stored_code(alias):
    """Two users who picked the same language must compare equal afterwards."""
    assert validate_preference(alias) == FA


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_unset_stays_unset(empty):
    """'Has not chosen' must not collapse into 'chose English'.

    Only a stated preference may outrank what the user actually writes, so the
    distinction has to survive storage.
    """
    assert validate_preference(empty) is None


def test_unsupported_code_is_rejected_not_rounded():
    """Silently storing English would then enforce English as though chosen."""
    with pytest.raises(LanguageNotSupported):
        validate_preference("en-GG")


def test_describe_carries_what_a_picker_needs():
    rendered = describe(FA)
    assert rendered == {
        "code": FA,
        "name": "Persian / Farsi (Iran)",
        "native_name": "فارسی",
        "rtl": True,
    }


def test_describe_of_unset_is_none_not_the_default():
    assert describe(None) is None


# ------------------------------------------------------------- spoken voice


def test_voice_follows_the_language():
    """An English voice reading Persian is unintelligible, not merely degraded."""
    assert tts_voice_for(FA) == "youtab_warm_female_fa"
    assert tts_voice_for(NL) == "youtab_warm_female_nl"


@pytest.mark.parametrize("code", [None, "", "zz-ZZ", "not a language"])
def test_unknown_language_falls_back_to_a_real_voice(code):
    """The prior default ('youtab_female_fa') was in no catalog at all."""
    assert tts_voice_for(code) == DEFAULT_LANGUAGE.tts_voice_default


def test_alias_resolves_to_the_same_voice_as_the_canonical_code():
    assert tts_voice_for("fa") == tts_voice_for(FA)


# --------------------------------------------------------- shared instruction


def test_stated_preference_is_binding():
    body = language_instruction(FA_STATED)
    assert "Persian" in body
    assert "explicit choice" in body
    assert "even if" in body


def test_inferred_language_yields_to_the_user():
    """A guess must not override the user writing in something else next turn."""
    body = language_instruction(FA_INFERRED)
    assert "follow them instead" in body
    assert "explicit choice" not in body


@pytest.mark.parametrize("decision", [FA_STATED, FA_INFERRED])
def test_the_language_choice_is_never_announced(decision):
    assert "Never announce" in language_instruction(decision)


def test_thread_preference_is_as_binding_as_a_profile_preference():
    """Both are the user stating a choice; only the scope differs."""
    thread = resolve_language(thread_preference=FA)
    assert thread.source is LanguageSource.THREAD_PREFERENCE
    assert language_instruction(thread) == language_instruction(FA_STATED)


def test_chat_directive_wraps_the_shared_text_verbatim():
    """The anti-drift invariant.

    If Chat ever phrases the rule itself again, the same user can get a Persian
    reply in Chat and an English one from the same agent by phone.
    """
    directive = build_resolved_language_directive(FA_STATED)
    assert directive.id == "resolved_language"
    assert directive.body.endswith(language_instruction(FA_STATED))


# ------------------------------------------------------- agents runtime seam


class _NullSession:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _StubBus:
    async def recall(self, query):
        from app.memory.types import RecallResult

        return RecallResult(hits=[], query=query, elapsed_ms=0.0)


class _RecordingProvider:
    """Scripted provider that keeps every prompt it was sent."""

    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.calls: list[str] = []
        self.message_calls: list[list[object]] = []

    async def chat(self, message: str):
        self.calls.append(message)
        return {"message": self._replies.pop(0) if self._replies else ""}

    async def chat_messages(self, messages):
        captured = list(messages)
        self.message_calls.append(captured)
        self.calls.append("\n".join(message.content for message in captured))
        return {"message": self._replies.pop(0) if self._replies else ""}


def _ctx(task: str, *, language=None) -> StrategyContext:
    return StrategyContext(
        agent={
            "id": "agent-1",
            "name": "test",
            "version": 1,
            "description": "test agent",
            "permissions": ["read_memory", "read_rag", "write_memory"],
            "memory_recall_kinds": ["episodic"],
            "memory_recall_limit": 4,
        },
        scope=MemoryScope(tenant_id="t", user_id="u", agent_id="test", run_id="r"),
        task=task,
        bus=_StubBus(),
        tracker=BudgetTracker(
            Budget(token_max=100_000, cost_cents_max=1000, latency_ms_max=60_000)
        ),
        replay=ReplayLog(run_id="r", session_factory=_NullSession),
        seed=1234,
        recalled=[],
        language=language,
    )


def test_preamble_is_empty_when_no_language_was_resolved():
    """A strategy built without one must not invent a language."""
    assert _ctx("hi").language_preamble() == ""


def test_preamble_is_spliceable_without_leaving_a_stray_gap():
    preamble = _ctx("hi", language=FA_STATED).language_preamble()
    assert preamble.endswith("\n\n")
    assert not preamble.startswith("\n")


def test_react_states_the_language_before_the_format_rules(monkeypatch):
    """ReAct re-sends the whole transcript each turn.

    Leading with the instruction keeps it adjacent to the format rules the model
    is already following closely, instead of being buried under six turns of
    Thought/Observation.
    """
    provider = _RecordingProvider(["Thought: trivial.\nAnswer: 42"])
    monkeypatch.setattr("app.agents.strategies.react.get_provider", lambda purpose=None: provider)

    asyncio.run(ReActStrategy().run(_ctx("What is the answer?", language=FA_STATED)))

    prompt = provider.calls[0]
    assert [message.authority for message in provider.message_calls[0]] == [
        "trusted_policy",
        "authenticated_task",
    ]
    assert language_instruction(FA_STATED) in prompt
    assert prompt.index("Respond in Persian") < prompt.index("ReAct format")


def test_react_without_a_language_sends_the_prompt_unchanged(monkeypatch):
    provider = _RecordingProvider(["Thought: trivial.\nAnswer: 42"])
    monkeypatch.setattr("app.agents.strategies.react.get_provider", lambda purpose=None: provider)

    asyncio.run(ReActStrategy().run(_ctx("What is the answer?")))

    assert provider.message_calls[0][0].content.startswith("You are test v1")


def test_plan_and_solve_states_the_language_in_every_phase(monkeypatch):
    """Three independent prompts with no shared history.

    The combine phase produces the user-visible answer and the solve phases feed
    it, so stating the language once is not enough.
    """
    provider = _RecordingProvider(
        ["1. First step\n2. Second step", "answer one", "answer two", "final answer"]
    )
    monkeypatch.setattr(
        "app.agents.strategies.plan_and_solve.get_provider", lambda purpose=None: provider
    )

    asyncio.run(PlanAndSolveStrategy().run(_ctx("Do the thing", language=FA_STATED)))

    assert len(provider.calls) == 4  # plan + 2 solves + combine
    instruction = language_instruction(FA_STATED)
    for phase, prompt in enumerate(provider.calls):
        assert instruction in prompt, f"phase {phase} dropped the language instruction"


def test_plan_and_solve_degraded_path_still_carries_the_language(monkeypatch):
    """When the planner emits prose instead of a list, that prose IS the answer."""
    provider = _RecordingProvider(["I cannot break this down into steps."])
    monkeypatch.setattr(
        "app.agents.strategies.plan_and_solve.get_provider", lambda purpose=None: provider
    )

    result = asyncio.run(PlanAndSolveStrategy().run(_ctx("Do the thing", language=FA_STATED)))

    assert result.response == "I cannot break this down into steps."
    assert language_instruction(FA_STATED) in provider.calls[0]
