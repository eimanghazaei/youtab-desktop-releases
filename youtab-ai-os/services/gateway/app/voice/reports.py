"""Conversation reports.

Every completed call produces a structured report regardless of recording
consent. With consent, the report links to the audio mirror in MinIO and
includes the full transcription. Without consent, the report includes
only the metadata + the outbound message the user authored — never any
audio of the callee.

The report is stored on the row (``voice_calls.report_payload``) so a
delete cascade for the row also drops the report. ``GET
/v1/voice/calls/{id}/report`` reads the same field.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.db.voice_models import VoiceCall, VoiceCallEvent

log = logging.getLogger(__name__)

#: Every outcome a report can carry, and the whole set the panel's end-of-call
#: summary switches on. A value produced but not declared here renders as
#: nothing at all, which is the silence this field exists to remove.
DISPOSITIONS: tuple[str, ...] = (
    "in_progress",
    "completed",
    "disconnected",
    "no_answer",
    "busy",
    "canceled",
    "failed",
    "unknown",
)

#: Twilio's terminal statuses. The same literal set appears in ``webhooks.py``
#: and ``routes.py``, which decide when to generate a report; this copy decides
#: how to read one, and a status missing here shows up as ``in_progress`` on a
#: finished call rather than as a wrong outcome.
TERMINAL_CALL_STATUSES = frozenset(
    {"completed", "busy", "failed", "no-answer", "canceled", "cancelled"}
)

#: Written from the relay's ``finally:`` and the bridge's close path, so either
#: one is evidence that the session reached its own exit.
CLOSING_EVENT_KINDS = frozenset({"realtime_session_closed", "stream_closed"})

#: Written on the relay's exception path, before the ``finally:`` writes the
#: closing event — so this outranks it.
SESSION_ERROR_KINDS = frozenset({"realtime_session_error"})

#: Any one of these means audio was flowing: there was a conversation to cut.
CONVERSATION_STARTED_KINDS = frozenset(
    {"transcript_turn", "stream_opened", "realtime_session_opened"}
)


def call_disposition(
    *, status: str | None, answered: bool, events: list[dict[str, Any]]
) -> str:
    """How the call actually ended, which ``status`` alone cannot say.

    ``completed`` is Twilio's word for *the call is over*, not for *the
    conversation finished* — it hangs up the same way whether the callee rang
    off mid-sentence or said goodbye. So a cut call and a clean one arrive here
    indistinguishable, and the customer reads a transcript that stops in the
    middle with nothing saying why.

    The difference is on the timeline. The relay writes its closing event from
    a ``finally:`` block, so ``realtime_session_closed`` appears whenever the
    relay coroutine reached its own exit — including when it exited by raising.
    Its **absence**, on a call that had started talking, means the process never
    got there: it died, or the container went down under it.

    Where this is deliberately not certain: ``_persist_event`` logs rather than
    raises, so a closing event that failed to *write* looks exactly like one
    that was never *reached*, and both read as ``disconnected``. That is the
    safe direction to be wrong in — it makes a human look at a call that was
    probably fine. Wrong the other way, the report assures a customer that a
    call which was cut off ended normally.

    Anything the rules cannot place is ``unknown``. None of them is a guess.
    """
    normalised = (status or "").strip().lower()
    if normalised not in TERMINAL_CALL_STATUSES:
        return "in_progress"

    # Statuses Twilio settles by itself. These are not cut calls and must never
    # be labelled as such: "the call was cut" on a number that was merely busy
    # sends the customer looking for a fault that is not there.
    if normalised == "busy":
        return "busy"
    if normalised == "no-answer":
        return "no_answer"
    if normalised in {"canceled", "cancelled"}:
        # Kept apart from ``no_answer``: nobody failed to answer, we withdrew.
        return "canceled"
    if normalised == "failed":
        return "failed"

    kinds = {e.get("kind") for e in events if isinstance(e, dict)}
    if kinds & SESSION_ERROR_KINDS:
        return "disconnected"
    if kinds & CLOSING_EVENT_KINDS:
        return "completed"
    if answered or (kinds & CONVERSATION_STARTED_KINDS):
        return "disconnected"
    return "unknown"


def with_disposition(
    *, payload: dict[str, Any], answered: bool, events: list[dict[str, Any]]
) -> dict[str, Any]:
    """Fill in a disposition on a report written before dispositions existed.

    Every dropped call we already know about has a persisted ``report_payload``
    with no disposition, and the read path returns that payload untouched.
    Overlaid rather than rebuilt: a stored report can hold things no longer
    derivable — a recording URL whose object has since been swept, a summary
    from a different engine — and none of it may be lost to answer one
    question. An existing disposition is the record of what happened and is
    never recomputed.
    """
    if payload.get("disposition"):
        return payload
    return {
        **payload,
        "disposition": call_disposition(
            status=payload.get("status"), answered=answered, events=events
        ),
    }


def _timeline(db: Session, call: VoiceCall) -> list[dict[str, Any]]:
    rows = (
        db.query(VoiceCallEvent)
        .filter(VoiceCallEvent.call_id == call.id)
        .order_by(VoiceCallEvent.occurred_at.asc())
        .all()
    )
    return [
        {
            "kind": e.kind,
            "occurred_at": e.occurred_at.isoformat() if e.occurred_at else None,
            "payload": e.payload or {},
        }
        for e in rows
    ]


def report_with_disposition(*, db: Session, call: VoiceCall) -> dict[str, Any]:
    """The persisted report, with a disposition derived if it lacks one.

    Read-only: the backfill is not written back. A GET must not rewrite the
    historical record of a call, and the derivation is cheap enough to repeat.
    """
    payload = call.report_payload or {}
    if payload.get("disposition"):
        return payload
    return with_disposition(
        payload=payload,
        answered=call.answered_at is not None,
        events=_timeline(db, call),
    )


def build_report(*, db: Session, call: VoiceCall) -> dict[str, Any]:
    """Compose the structured conversation report for ``call``.

    Pure function over the row + its event timeline. Does not call any
    LLM in Phase 3.3 — Phase 4's conversation engine produces the
    natural-language summary on top of this skeleton.
    """
    events: list[dict[str, Any]] = _timeline(db, call)

    disposition = call_disposition(
        status=call.status,
        answered=call.answered_at is not None,
        events=events,
    )

    consent = call.recording_consent or "not_asked"
    has_recording = bool(call.recording_url) and consent == "granted"
    delivery_mode = (
        "recording_with_transcript" if has_recording else "transcript_only"
    )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "call_id": call.id,
        "tenant_id": call.tenant_id,
        "user_id": call.user_id,
        "provider": call.provider,
        "external_call_sid": call.external_call_sid,
        "from_number": call.from_number,
        "to_number": call.to_number,
        "display_name": call.display_name,
        "voice_id": call.voice_id,
        "language": call.language,
        "status": call.status,
        # What `status` cannot say: whether the conversation finished or was
        # cut. See `call_disposition`.
        "disposition": disposition,
        "duration_seconds": call.duration_seconds,
        "started_at": call.started_at.isoformat() if call.started_at else None,
        "answered_at": call.answered_at.isoformat() if call.answered_at else None,
        "ended_at": call.ended_at.isoformat() if call.ended_at else None,
        "recording_consent": consent,
        "consent_response_raw": call.consent_response_raw,
        "consent_asked_at": call.consent_asked_at.isoformat()
        if call.consent_asked_at
        else None,
        "consent_recorded_at": call.consent_recorded_at.isoformat()
        if call.consent_recorded_at
        else None,
        "delivery_mode": delivery_mode,
        "recording_url": call.recording_url if has_recording else None,
        "recording_external_url": call.recording_external_url
        if has_recording
        else None,
        "transcription": call.transcription,
        "turns": _conversation_turns(events),
        "outbound_message": call.message,
        "events": events,
        "summary": _heuristic_summary(
            call=call, has_recording=has_recording, disposition=disposition
        ),
    }
    return payload


def _conversation_turns(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Lift the realtime conversation out of the raw event timeline.

    The relay records what was said in the payload of its closing event,
    not on the call row: ``call.transcription`` is filled by Twilio's own
    transcription callback, which only fires on the ``<Record>`` path.
    On a realtime call that field stays empty while the actual
    conversation sits in ``realtime_session_closed``. A caller reading
    only ``transcription`` therefore sees nothing for exactly the calls
    that had the most to say.

    Takes the LAST closing event that carries turns: a reconnect can
    produce more than one, and the final one holds the complete set.
    Turns with neither side's text are dropped — they are relay
    bookkeeping, not conversation.

    And when there is no closing event at all, falls back to the
    ``transcript_turn`` rows the relay now writes as each turn completes.

    That fallback is the point of this function, not a detail of it. A
    closing event is written when a call ends the way calls are supposed to
    end. A call that dropped — the callee hanging up mid-sentence, the
    network cutting, the relay dying — produced no closing event and
    therefore no transcript at all, for a conversation that had really
    happened and that the customer was entitled to read. The per-turn rows
    mean the words survive the call that carried them.
    """
    turns: list[dict[str, Any]] = []
    for event in events:
        if event.get("kind") not in {"realtime_session_closed", "stream_closed"}:
            continue
        candidate = (event.get("payload") or {}).get("turns")
        if isinstance(candidate, list) and candidate:
            turns = candidate

    if not turns:
        # Keyed by index rather than appended, so a reconnect that repeats
        # turn 0 leaves one turn 0 and not two. Sorted by index because the
        # event timeline is ordered by arrival, and a retried write can
        # arrive after a later turn's.
        by_index: dict[int, dict[str, Any]] = {}
        for event in events:
            if event.get("kind") != "transcript_turn":
                continue
            payload = event.get("payload") or {}
            index = payload.get("index")
            if isinstance(index, int):
                by_index[index] = payload
        turns = [by_index[i] for i in sorted(by_index)]

    out: list[dict[str, Any]] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        said = (turn.get("transcript") or "").strip()
        replied = (turn.get("response") or "").strip()
        if not said and not replied:
            continue
        out.append({"callee": said, "agent": replied})
    return out


def _heuristic_summary(
    *, call: VoiceCall, has_recording: bool, disposition: str = "unknown"
) -> str:
    parts: list[str] = []
    parts.append(
        f"{(call.duration_seconds or 0)}s call to {call.to_number} from {call.from_number}"
        f" via {call.provider}; status={call.status}."
    )
    # The disposition is machine-readable; the Owner asked for the agent to
    # *report* that a call was cut, and this is the line a person reads.
    if disposition == "disconnected":
        parts.append(
            "The call was cut before it ended normally — the transcript is what "
            "was captured up to that point, not the whole conversation."
        )
    if call.recording_consent == "granted":
        parts.append("Callee consented to recording.")
    elif call.recording_consent == "denied":
        parts.append("Callee declined recording — only the outbound message is on file.")
    elif call.recording_consent == "ambiguous":
        parts.append(
            "Consent response was ambiguous — recording was not captured "
            "(default-deny)."
        )
    else:
        parts.append("Consent was not asked (e.g. simulated provider).")
    if has_recording:
        parts.append("Recording is mirrored in MinIO; transcription available.")
    elif call.transcription:
        parts.append("Transcript-only delivery: no audio retained.")
    return " ".join(parts)


def generate_and_persist_report(
    *, db: Session, call: VoiceCall
) -> dict[str, Any]:
    """Generate the report and persist it on the row. Idempotent."""
    payload = build_report(db=db, call=call)
    call.report_payload = payload
    call.report_generated_at = datetime.now(timezone.utc)
    db.add(
        VoiceCallEvent(
            call_id=call.id,
            tenant_id=call.tenant_id,
            kind="report_generated",
            payload={"delivery_mode": payload["delivery_mode"]},
        )
    )
    db.commit()
    return payload
