"""Conversation engine tests.

The engine talks to the agent runtime + memory bus + STT + TTS + a
WebSocket. We stub each collaborator so the engine's state machine,
turn dispatch, interruption handling, and memory writes can be locked
in without a live call or real provider keys.
"""

from __future__ import annotations

import asyncio

from app.voice.streaming.base import (
    AudioChunk,
    StreamSession,
    Transcript,
)
from app.voice.streaming.engine import (
    ConversationEngine,
    EngineState,
    TurnRecord,
    _summarise_turns,
)


# ---- Stubs ----------------------------------------------------------------


class _StubWebSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_text(self, payload: str) -> None:
        self.sent.append(payload)


class _ScriptedSTT:
    """Yields a pre-baked sequence of transcripts regardless of the audio in."""

    name = "scripted"

    def __init__(self, script: list[Transcript]) -> None:
        self._script = list(script)

    async def stream(self, audio, *, session):  # noqa: ANN001 — duck-type the audio iterator
        # Drain the audio so back-pressure tests work; the audio content is
        # irrelevant for this stub.
        consumer = asyncio.create_task(_drain(audio))
        try:
            for t in self._script:
                # Short await so the engine sees state transitions in
                # interleaving order before the next transcript.
                await asyncio.sleep(0)
                yield t
        finally:
            consumer.cancel()
            try:
                await consumer
            except asyncio.CancelledError:
                pass


async def _drain(audio):
    async for _ in audio:
        pass


class _SilentTTS:
    """Single mulaw-silence chunk per synthesis call; counts invocations."""

    name = "silent"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def synthesise(self, text: str, *, session):  # noqa: ANN001
        self.calls.append(text)
        yield AudioChunk(data=b"\xff" * 160)


class _SlowTTS(_SilentTTS):
    """TTS that holds a chunk for a moment so interruption can race in."""

    async def synthesise(self, text: str, *, session):  # noqa: ANN001
        self.calls.append(text)
        # Wait long enough for a partial transcript to arrive mid-stream.
        await asyncio.sleep(0.05)
        yield AudioChunk(data=b"\xff" * 160)


# ---- Helpers --------------------------------------------------------------


def _session(call_id: str = "c-1") -> StreamSession:
    return StreamSession(
        call_id=call_id,
        tenant_id="t",
        user_id="u",
        language="en-US",
        voice_id="youtab_warm_female_en",
        stream_sid="SM-test",
    )


async def _audio(n: int):
    for i in range(n):
        yield AudioChunk(data=b"\xff" * 160, sequence=i)


def _patch_agent(monkeypatch, *, response: str = "OK.", status: str = "completed"):
    async def fake_run(*, agent_name, user_id, task, tenant_id, **_kw):  # noqa: ANN001
        return {
            "ok": status == "completed",
            "status": status,
            "verified": status == "completed",
            "response": response,
            "recalled": [],
            "agent": agent_name,
        }

    monkeypatch.setattr("app.agents.runtime.run_agent_async", fake_run)


def _patch_bus_noop(monkeypatch):
    """The engine writes to memory.bus.get_memory_bus().remember(...). We
    monkey-patch the bus to a no-op so tests don't depend on a real DB."""

    class _Bus:
        async def remember(self, event):  # noqa: ANN001
            return None

    monkeypatch.setattr("app.memory.bus.get_memory_bus", lambda: _Bus())


# ---- The actual tests ----------------------------------------------------


def test_engine_runs_one_turn_end_to_end(monkeypatch):
    _patch_agent(monkeypatch, response="Hello back.")
    _patch_bus_noop(monkeypatch)

    sess = _session()
    ws = _StubWebSocket()
    stt = _ScriptedSTT([Transcript(text="Hi there.", is_final=True)])
    tts = _SilentTTS()
    engine = ConversationEngine(session=sess, websocket=ws, stt=stt, tts=tts)

    asyncio.run(engine.run(_audio(20)))

    assert len(engine.turns) == 1
    turn = engine.turns[0]
    assert turn.transcript == "Hi there."
    assert turn.response == "Hello back."
    assert turn.error is None
    # TTS was invoked with the agent's response
    assert tts.calls == ["Hello back."]
    # The WS got at least one media event + a mark
    assert any('"event": "media"' in s for s in ws.sent)
    assert any('"event": "mark"' in s for s in ws.sent)
    assert engine.state is EngineState.CLOSED


def test_engine_skips_empty_transcripts(monkeypatch):
    _patch_agent(monkeypatch)
    _patch_bus_noop(monkeypatch)

    sess = _session()
    ws = _StubWebSocket()
    stt = _ScriptedSTT(
        [
            Transcript(text="   ", is_final=True),  # whitespace-only — skip
            Transcript(text="", is_final=True),  # empty — skip
            Transcript(text="Real utterance.", is_final=True),
        ]
    )
    tts = _SilentTTS()
    engine = ConversationEngine(session=sess, websocket=ws, stt=stt, tts=tts)

    asyncio.run(engine.run(_audio(20)))

    # Only the non-empty transcript drove a turn.
    assert len(engine.turns) == 1
    assert engine.turns[0].transcript == "Real utterance."


def test_engine_handles_agent_budget_kill_switch(monkeypatch):
    _patch_agent(monkeypatch, response="cut off", status="kill_switched")
    _patch_bus_noop(monkeypatch)

    sess = _session()
    ws = _StubWebSocket()
    stt = _ScriptedSTT(
        [
            Transcript(text="Are you there?", is_final=True),
            Transcript(text="hello again", is_final=True),  # should NOT run; engine closes
        ]
    )
    tts = _SilentTTS()
    engine = ConversationEngine(session=sess, websocket=ws, stt=stt, tts=tts)

    asyncio.run(engine.run(_audio(20)))

    # One turn ran; it picked up the budget-exhaustion graceful close.
    assert len(engine.turns) == 1
    assert engine.turns[0].error == "budget_exhausted"
    assert "limits of this conversation" in engine.turns[0].response


def test_engine_falls_back_to_generic_error_on_agent_exception(monkeypatch):
    async def fake_run(*, agent_name, user_id, task, tenant_id, **_kw):  # noqa: ANN001
        raise RuntimeError("boom")

    monkeypatch.setattr("app.agents.runtime.run_agent_async", fake_run)
    _patch_bus_noop(monkeypatch)

    sess = _session()
    ws = _StubWebSocket()
    stt = _ScriptedSTT([Transcript(text="Hi", is_final=True)])
    tts = _SilentTTS()
    engine = ConversationEngine(session=sess, websocket=ws, stt=stt, tts=tts)

    asyncio.run(engine.run(_audio(20)))

    assert len(engine.turns) == 1
    assert engine.turns[0].error == "RuntimeError"
    assert "trouble responding" in engine.turns[0].response


def test_engine_does_not_learn_or_present_an_unverified_agent_result(monkeypatch):
    _patch_agent(monkeypatch, response="", status="blocked")
    remembered = []

    class _Bus:
        async def remember(self, event):  # noqa: ANN001
            remembered.append(event)

    monkeypatch.setattr("app.memory.bus.get_memory_bus", lambda: _Bus())
    sess = _session()
    ws = _StubWebSocket()
    stt = _ScriptedSTT([Transcript(text="Perform an unadmitted task", is_final=True)])
    tts = _SilentTTS()
    engine = ConversationEngine(session=sess, websocket=ws, stt=stt, tts=tts)

    asyncio.run(engine.run(_audio(20)))

    assert len(engine.turns) == 1
    assert engine.turns[0].error == "agent_admission_refused"
    assert "trouble responding" in engine.turns[0].response
    # ADR-0044: voice now enters the same one Brain as Chat, which preserves the
    # caller's OWN utterance on a failed turn (their question is theirs even when
    # inference fails). The security invariant is unchanged: the unverified agent
    # RESULT is never learned or presented — the engine speaks the generic line,
    # and no assistant answer is ever written (response="" writes no assistant
    # event). Only the caller's utterance may survive, tagged failed.
    assert not any("assistant" in e.tags for e in remembered), remembered


def test_engine_does_not_learn_a_fallback_for_empty_verified_response(monkeypatch):
    _patch_agent(monkeypatch, response="", status="completed")
    remembered = []

    class _Bus:
        async def remember(self, event):  # noqa: ANN001
            remembered.append(event)

    monkeypatch.setattr("app.memory.bus.get_memory_bus", lambda: _Bus())
    sess = _session()
    ws = _StubWebSocket()
    stt = _ScriptedSTT([Transcript(text="Return nothing", is_final=True)])
    tts = _SilentTTS()
    engine = ConversationEngine(session=sess, websocket=ws, stt=stt, tts=tts)

    asyncio.run(engine.run(_audio(20)))

    assert engine.turns[0].error == "agent_admission_refused"
    assert "trouble responding" in engine.turns[0].response
    # ADR-0044: voice now enters the same one Brain as Chat, which preserves the
    # caller's OWN utterance on a failed turn (their question is theirs even when
    # inference fails). The security invariant is unchanged: the unverified agent
    # RESULT is never learned or presented — the engine speaks the generic line,
    # and no assistant answer is ever written (response="" writes no assistant
    # event). Only the caller's utterance may survive, tagged failed.
    assert not any("assistant" in e.tags for e in remembered), remembered


def test_engine_partial_transcript_interrupts_speaking(monkeypatch):
    """A partial transcript while we're SPEAKING cancels TTS.

    We use a SlowTTS that holds the synthesis briefly so the next
    transcript (a partial) arrives during the SPEAKING state.
    """
    _patch_agent(monkeypatch, response="A long answer that gets interrupted.")
    _patch_bus_noop(monkeypatch)

    sess = _session()
    ws = _StubWebSocket()
    stt = _ScriptedSTT(
        [
            Transcript(text="Tell me a story.", is_final=True),
            Transcript(text="actually wait", is_final=False),  # interruption!
            Transcript(text="never mind.", is_final=True),
        ]
    )
    tts = _SlowTTS()
    engine = ConversationEngine(session=sess, websocket=ws, stt=stt, tts=tts)

    asyncio.run(engine.run(_audio(20)))

    # Two final transcripts → two turns.
    assert len(engine.turns) == 2
    # TTS was called twice (one per final turn).
    assert tts.calls == [
        "A long answer that gets interrupted.",
        "A long answer that gets interrupted.",
    ]


def test_summarise_turns_returns_compact_shape():
    turns = [
        TurnRecord(transcript="hi", response="hi back", recalled_ids=["m-1", "m-2"]),
        TurnRecord(transcript="bye", response="goodbye"),
    ]
    summary = _summarise_turns(turns)
    assert summary["n_turns"] == 2
    assert summary["turns"][0]["transcript"] == "hi"
    assert summary["turns"][0]["recalled_count"] == 2
    assert summary["turns"][1]["transcript"] == "bye"


def test_engine_skips_tts_if_stream_sid_not_yet_set(monkeypatch):
    """If Twilio hasn't fired the ``start`` event, ``stream_sid`` is None.
    The engine must NOT crash; it just declines to send audio."""
    _patch_agent(monkeypatch, response="hi")
    _patch_bus_noop(monkeypatch)

    sess = _session()
    sess.stream_sid = None  # explicitly: stream not started
    ws = _StubWebSocket()
    stt = _ScriptedSTT([Transcript(text="Hi.", is_final=True)])
    tts = _SilentTTS()
    engine = ConversationEngine(session=sess, websocket=ws, stt=stt, tts=tts)

    asyncio.run(engine.run(_audio(5)))

    # Turn ran (agent dispatched, response captured) but no TTS audio sent.
    assert len(engine.turns) == 1
    assert tts.calls == []
    assert ws.sent == []
