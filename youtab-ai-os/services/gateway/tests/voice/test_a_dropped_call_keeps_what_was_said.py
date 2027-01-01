"""What was said survives the call that carried it.

The defect
----------
`self.turns` reached the database exactly once: inside the closing event, at
`stream_closed`. A call that ended any other way — the callee hanging up
mid-sentence, the network cutting, the relay process dying — wrote no closing
event, so `_conversation_turns` found nothing and the report showed an **empty
transcript for a conversation that had really happened**.

There is no transcript table to fall back on. `call.transcription` is filled by
Twilio's own transcription callback, which only fires on the `<Record>` path,
so on a realtime call it stays empty. The closing event was the only copy of
the conversation in the entire system.

The fix, and why it is additive
-------------------------------
The relay now writes one `transcript_turn` event as each turn completes, using
the same `_persist_event` it already uses for its other events. No new table,
no migration, no change to the closing event.

That matters for a system that is in use: the old path is untouched, so a
completed call behaves exactly as before, and reverting the writer loses the
new rows and breaks nothing else. The per-turn rows are a floor under the
transcript, never its only copy — when a closing event exists it still wins,
because it holds the complete set including any turn whose own write failed.
"""

from __future__ import annotations

from app.voice.reports import _conversation_turns


def _turn_event(index: int, said: str, replied: str) -> dict:
    return {
        "kind": "transcript_turn",
        "payload": {"index": index, "transcript": said, "response": replied},
    }


def _closing_event(turns: list[dict]) -> dict:
    return {"kind": "stream_closed", "payload": {"turns": turns, "n_turns": len(turns)}}


def test_a_call_that_never_closed_still_has_its_conversation() -> None:
    """The defect itself. Before the fix this returned []."""
    events = [
        {"kind": "stream_opened", "payload": {}},
        _turn_event(0, "Hallo?", "Goedemiddag, ik bel namens Youtab."),
        _turn_event(1, "Waarover gaat het?", "Over uw afspraak van dinsdag."),
    ]
    turns = _conversation_turns(events)
    assert turns == [
        {"callee": "Hallo?", "agent": "Goedemiddag, ik bel namens Youtab."},
        {"callee": "Waarover gaat het?", "agent": "Over uw afspraak van dinsdag."},
    ], "a dropped call lost every word that was said"


def test_the_closing_event_still_wins_when_there_is_one() -> None:
    """A completed call must behave exactly as it did before.

    The closing event carries the complete set — including any turn whose own
    per-turn write failed — so it outranks the accumulated rows rather than
    being merged with them.
    """
    events = [
        _turn_event(0, "one", "1"),
        _closing_event(
            [
                {"transcript": "one", "response": "1"},
                {"transcript": "two", "response": "2"},
                {"transcript": "three", "response": "3"},
            ]
        ),
    ]
    assert len(_conversation_turns(events)) == 3


def test_a_repeated_turn_index_is_not_a_repeated_turn() -> None:
    """A reconnect replays turn 0. The customer must not read it twice."""
    events = [_turn_event(0, "Hallo?", "Goedemiddag."), _turn_event(0, "Hallo?", "Goedemiddag.")]
    assert len(_conversation_turns(events)) == 1


def test_turns_are_ordered_by_index_not_by_arrival() -> None:
    """A retried write lands after a later turn's. Order is the conversation."""
    events = [_turn_event(1, "second", "B"), _turn_event(0, "first", "A")]
    assert [t["callee"] for t in _conversation_turns(events)] == ["first", "second"]


def test_a_turn_with_no_index_is_ignored_rather_than_guessed() -> None:
    """Position in the event list is not position in the conversation.

    Inferring an index from arrival order would put a retried write in the
    wrong place and silently reorder what somebody said.
    """
    events = [
        {"kind": "transcript_turn", "payload": {"transcript": "no index", "response": "x"}},
        _turn_event(0, "indexed", "y"),
    ]
    assert [t["callee"] for t in _conversation_turns(events)] == ["indexed"]


def test_an_empty_turn_is_still_dropped() -> None:
    """Unchanged behaviour, asserted on the new path too: a turn with neither
    side's text is relay bookkeeping, not conversation."""
    assert _conversation_turns([_turn_event(0, "", "")]) == []


def test_no_events_is_no_conversation_rather_than_an_error() -> None:
    assert _conversation_turns([]) == []
    assert _conversation_turns([{"kind": "stream_opened", "payload": {}}]) == []
