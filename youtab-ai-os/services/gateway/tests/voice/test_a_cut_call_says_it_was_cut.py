"""A call that was cut must say it was cut.

The defect
----------
#274 made the words survive a dropped call. Nothing makes the *drop* survive
it. A conversation that ended mid-sentence and a conversation that ran to its
natural end both come back from ``GET /v1/voice/calls/{id}/report`` as:

    "status": "completed"

because that is Twilio's word for *the call is over*, not for *the conversation
finished*. Twilio cannot know the difference — it hung up either way. So the
customer reads a transcript that stops in the middle of a sentence with nothing
anywhere in the report saying why, and the Owner's stated requirement — "the
agent must report that the call was cut" — is unmet even though every word was
saved.

Where the difference is written down
------------------------------------
The relay writes its closing event from a ``finally:`` block
(``realtime_relay.py:298``), so ``realtime_session_closed`` appears whenever the
relay coroutine reached its own exit — including when it exited by raising. It
is therefore evidence of an *orderly* end, and its absence, on a call that had
started talking, is evidence the process never got there at all: it died, or the
container went down under it. That is exactly the case #274 built the per-turn
fallback for, and it is the case that has no name today.

Why the derivation and not a column
-----------------------------------
Every input is already in ``voice_call_events``. Deriving costs no migration,
nothing to roll back on the box, and — the reason that decided it — it applies
to **calls that have already happened**. A column would start empty and answer
the question only for calls placed after it shipped, which is the wrong half:
the dropped calls we know about are in the past.

Where it is honest about not knowing
------------------------------------
``_persist_event`` logs rather than raises, so a closing event that failed to
*write* is indistinguishable from one that was never *reached*. Both are read
here as ``disconnected``. That is the safe direction to be wrong in: it makes a
human look at a call that was probably fine. Wrong the other way, the report
tells a customer that a call which was cut off ended normally.

Anything the rules cannot place is ``unknown``, never a guess.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.voice.reports import (
    DISPOSITIONS,
    _heuristic_summary,
    call_disposition,
    with_disposition,
)

# The two events that stand for "the session reached its own exit".
CLOSED = {"kind": "realtime_session_closed", "payload": {"n_turns": 2}}
STREAM_CLOSED = {"kind": "stream_closed", "payload": {"n_turns": 2}}
ERRORED = {"kind": "realtime_session_error", "payload": {"kind": "ConnectionClosed"}}


def _turn(index: int = 0) -> dict:
    return {
        "kind": "transcript_turn",
        "payload": {"index": index, "transcript": "Hallo?", "response": "Goedemiddag."},
    }


# ------------------------------------------------------------------ the defect


def test_a_conversation_that_was_cut_is_not_reported_as_completed() -> None:
    """The defect itself.

    Turns were written, the callee was talking, and then nothing — no closing
    event, because the relay never reached its ``finally:``. Twilio still says
    ``completed``. The report must not.
    """
    assert (
        call_disposition(status="completed", answered=True, events=[_turn(0), _turn(1)])
        == "disconnected"
    )


def test_a_conversation_that_ended_properly_still_says_completed() -> None:
    """The other half of the same claim: this must not cry wolf on every call.

    If ``disconnected`` appeared on healthy calls it would be ignored within a
    day and the cut ones would go back to being invisible.
    """
    assert (
        call_disposition(status="completed", answered=True, events=[_turn(0), CLOSED])
        == "completed"
    )


def test_the_chain_engine_closing_event_counts_as_an_orderly_end_too() -> None:
    """Two engines, two closing event kinds — ``_conversation_turns`` already
    reads both and this must agree with it, or a chain-engine call that ended
    normally would be reported as cut."""
    assert (
        call_disposition(status="completed", answered=True, events=[_turn(0), STREAM_CLOSED])
        == "completed"
    )


def test_a_relay_that_raised_is_cut_even_though_it_wrote_a_closing_event() -> None:
    """``realtime_session_error`` is written on the exception path and the
    ``finally:`` then writes the closing event anyway. Reading only the closing
    event would call this a clean end. The error outranks it."""
    assert (
        call_disposition(status="completed", answered=True, events=[_turn(0), ERRORED, CLOSED])
        == "disconnected"
    )


def test_a_call_that_answered_and_said_nothing_at_all_is_still_cut() -> None:
    """The callee picked up, the stream opened, and no turn ever completed. The
    customer is owed the reason their call produced an empty transcript."""
    assert (
        call_disposition(
            status="completed", answered=True, events=[{"kind": "stream_opened", "payload": {}}]
        )
        == "disconnected"
    )


# ------------------------------------------------- statuses Twilio settles itself


@pytest.mark.parametrize(
    "status,expected",
    [
        ("busy", "busy"),
        ("no-answer", "no_answer"),
        ("canceled", "canceled"),
        ("cancelled", "canceled"),
        ("failed", "failed"),
    ],
)
def test_a_call_that_never_became_a_conversation_keeps_its_own_name(
    status: str, expected: str
) -> None:
    """These are not cut calls and must never be labelled as such — "the call
    was cut" on a number that was simply busy would send the customer looking
    for a fault that is not there.

    ``canceled`` keeps its own value rather than folding into ``no_answer``:
    nobody failed to answer, we withdrew the call.
    """
    assert call_disposition(status=status, answered=False, events=[]) == expected


def test_a_call_still_running_is_not_given_an_outcome() -> None:
    """``build_report`` also serves in-flight calls (``routes.py``'s partial
    report). An outcome invented mid-call would be wrong for the whole call."""
    for status in ("queued", "ringing", "in-progress", "answered", ""):
        assert call_disposition(status=status, answered=False, events=[]) == "in_progress"


def test_a_terminal_call_with_nothing_on_its_timeline_says_unknown() -> None:
    """Never answered, nothing recorded, and Twilio says completed. There is no
    evidence either way and the report says exactly that."""
    assert call_disposition(status="completed", answered=False, events=[]) == "unknown"


# --------------------------------------------------------- what the human reads


def _call(status: str = "completed") -> SimpleNamespace:
    return SimpleNamespace(
        duration_seconds=42,
        to_number="+31612345678",
        from_number="+3197010254321",
        provider="twilio",
        status=status,
        recording_consent="not_asked",
        transcription=None,
    )


def test_the_summary_says_the_call_was_cut() -> None:
    """The disposition is a machine-readable field; the Owner asked for the
    agent to *report* it. The summary is the line a person actually reads."""
    summary = _heuristic_summary(call=_call(), has_recording=False, disposition="disconnected")
    assert "cut" in summary.lower()


def test_the_summary_of_a_normal_call_does_not_mention_being_cut() -> None:
    summary = _heuristic_summary(call=_call(), has_recording=False, disposition="completed")
    assert "cut" not in summary.lower()


# ------------------------------------------- reports written before this existed


def test_a_report_stored_before_dispositions_existed_gets_one_on_read() -> None:
    """Every dropped call we already know about has a persisted report with no
    disposition, and the read path returns that payload untouched. Backfilling
    on read is what makes this answer the question for the calls that prompted
    it rather than only for future ones."""
    stored = {"schema_version": 1, "call_id": "c1", "status": "completed", "summary": "..."}
    filled = with_disposition(payload=stored, answered=True, events=[_turn(0)])
    assert filled["disposition"] == "disconnected"


def test_backfilling_adds_the_disposition_and_changes_nothing_else() -> None:
    """A persisted report can hold things no longer derivable — a recording URL
    whose object has since been swept, a summary from a different engine. It is
    overlaid, never rebuilt, so nothing already written can be lost."""
    stored = {
        "schema_version": 1,
        "call_id": "c1",
        "status": "completed",
        "recording_url": "s3://mirror/c1.wav",
        "turns": [{"callee": "Hallo?", "agent": "Goedemiddag."}],
    }
    filled = with_disposition(payload=stored, answered=True, events=[_turn(0), CLOSED])
    assert {k: v for k, v in filled.items() if k != "disposition"} == stored
    assert stored.get("disposition") is None, "the stored payload was mutated in place"


def test_an_existing_disposition_is_never_recomputed() -> None:
    """Once a report carries one it is the record of what happened, not a view
    to be re-derived against a timeline that may since have been trimmed."""
    stored = {"call_id": "c1", "disposition": "disconnected"}
    assert with_disposition(payload=stored, answered=True, events=[CLOSED]) == stored


# ------------------------------------------------------------------- the set


def test_every_disposition_the_rules_can_produce_is_a_declared_one() -> None:
    """``DISPOSITIONS`` is what the panel will switch on in Slice 1's
    end-of-call summary. A value produced but not declared renders as nothing
    at all, which is the silence this whole item exists to remove."""
    produced = set()
    for status in ("completed", "busy", "no-answer", "canceled", "cancelled", "failed", "ringing"):
        for answered in (True, False):
            for events in ([], [_turn(0)], [_turn(0), CLOSED], [ERRORED, CLOSED]):
                produced.add(call_disposition(status=status, answered=answered, events=events))
    assert produced <= set(DISPOSITIONS), f"undeclared: {produced - set(DISPOSITIONS)}"


def test_the_declared_set_is_reachable() -> None:
    """The mirror of the test above: a declared value no rule can produce is a
    branch the panel would carry forever without it ever being true."""
    reachable = {
        call_disposition(status=s, answered=a, events=e)
        for s, a, e in (
            ("completed", True, [_turn(0), CLOSED]),
            ("completed", True, [_turn(0)]),
            ("completed", False, []),
            ("busy", False, []),
            ("no-answer", False, []),
            ("canceled", False, []),
            ("failed", False, []),
            ("ringing", False, []),
        )
    }
    assert reachable == set(DISPOSITIONS)
