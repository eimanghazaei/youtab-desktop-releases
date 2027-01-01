"""The call report must surface what was actually said.

``call.transcription`` is filled by Twilio's transcription callback,
which only fires on the ``<Record>`` path. A realtime call never touches
it — the conversation is written into the payload of the relay's closing
event instead. So the one field a caller would naturally read is empty
for exactly the calls that had the most to say, and the owner asked, not
unreasonably, why the transcript never appeared after a call.

``_conversation_turns`` lifts those turns onto the report.
"""

from __future__ import annotations

import pytest

from app.voice.reports import _conversation_turns


def _closed(turns, kind="realtime_session_closed"):
    return [{"kind": kind, "occurred_at": None, "payload": {"turns": turns}}]


def test_turns_are_lifted_from_the_closing_event():
    events = _closed(
        [
            {"transcript": "Hallo?", "response": "Hoi, met Youtab."},
            {"transcript": "Waar gaat het over?", "response": "Over de afspraak."},
        ]
    )
    assert _conversation_turns(events) == [
        {"callee": "Hallo?", "agent": "Hoi, met Youtab."},
        {"callee": "Waar gaat het over?", "agent": "Over de afspraak."},
    ]


def test_stream_closed_is_read_too():
    """The chain engine closes with a different event kind than the relay."""
    events = _closed([{"transcript": "Ja?", "response": "Goedemiddag."}], "stream_closed")
    assert _conversation_turns(events) == [{"callee": "Ja?", "agent": "Goedemiddag."}]


def test_the_last_closing_event_wins():
    """A reconnect emits more than one; the final one holds the full set."""
    events = _closed([{"transcript": "a", "response": "b"}]) + _closed(
        [{"transcript": "a", "response": "b"}, {"transcript": "c", "response": "d"}]
    )
    assert len(_conversation_turns(events)) == 2


def test_turns_with_nothing_said_are_dropped():
    """Relay bookkeeping is not conversation."""
    events = _closed(
        [
            {"transcript": "", "response": ""},
            {"transcript": "  ", "response": "\n"},
            {"transcript": "Hoi", "response": ""},
        ]
    )
    assert _conversation_turns(events) == [{"callee": "Hoi", "agent": ""}]


def test_agent_only_turn_survives():
    """The opening greeting has no callee text and still belongs on the report."""
    events = _closed([{"transcript": "", "response": "Hoi, met Youtab."}])
    assert _conversation_turns(events) == [{"callee": "", "agent": "Hoi, met Youtab."}]


@pytest.mark.parametrize(
    "events",
    [
        [],
        [{"kind": "status_change", "occurred_at": None, "payload": {"to": "completed"}}],
        _closed([]),
        [{"kind": "realtime_session_closed", "occurred_at": None, "payload": {}}],
        [{"kind": "realtime_session_closed", "occurred_at": None, "payload": None}],
    ],
)
def test_absent_or_empty_turns_yield_an_empty_list(events):
    """A call with no conversation returns [], never None and never a crash."""
    assert _conversation_turns(events) == []


def test_malformed_turn_entries_are_skipped_not_raised():
    """The payload is JSON from a live relay; it must not be trusted to be tidy."""
    events = _closed(["not a dict", 42, None, {"transcript": "ok", "response": "yes"}])
    assert _conversation_turns(events) == [{"callee": "ok", "agent": "yes"}]


def test_report_includes_turns(monkeypatch):
    """End-to-end through build_report, so the field cannot be dropped silently."""
    from types import SimpleNamespace

    from app.voice import reports

    call = SimpleNamespace(
        id="c1",
        tenant_id="t1",
        user_id="u1",
        agent_call_task_id=None,
        provider="twilio",
        external_call_sid="CA1",
        from_number="+31600000000",
        to_number="+31611111111",
        display_name="Youtab",
        voice_id="marin",
        language="nl-NL",
        status="completed",
        duration_seconds=42,
        started_at=None,
        answered_at=None,
        ended_at=None,
        recording_consent="consent_bypassed",
        consent_response_raw=None,
        consent_asked_at=None,
        consent_recorded_at=None,
        recording_url=None,
        recording_external_url=None,
        transcription=None,
        message="Hoi",
    )

    class _Q:
        def filter(self, *a, **k):
            return self

        def order_by(self, *a, **k):
            return self

        def all(self):
            return [
                SimpleNamespace(
                    kind="realtime_session_closed",
                    occurred_at=None,
                    payload={"turns": [{"transcript": "Hallo", "response": "Hoi"}]},
                )
            ]

    class _DB:
        def query(self, *a, **k):
            return _Q()

    payload = reports.build_report(db=_DB(), call=call)
    assert payload["turns"] == [{"callee": "Hallo", "agent": "Hoi"}]
    assert payload["transcription"] is None, (
        "the Twilio field stays empty on a realtime call — which is why " "`turns` has to exist"
    )
