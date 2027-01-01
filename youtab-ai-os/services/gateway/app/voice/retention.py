"""Call recordings and transcripts stop being kept forever.

A call recording is a third party's voice, and a transcript is a third party's
words. They were kept with no end date at all — there was no sweep, no expiry
column, and nothing anywhere in the gateway that deleted either one. The Owner
set the policy: **audio for thirty days, transcripts for ninety.**

What made this worth writing carefully is where the words actually live. A
reader of the schema would conclude the transcript is ``voice_calls.transcription``
and erase that. On a realtime call that column is *empty* — it is filled by
Twilio's ``<Record>`` transcription callback, which only fires on the recorded
path. The conversation itself sits in ``voice_call_events`` payloads, written
by the relay (``transcript_turn`` per turn, ``realtime_session_closed`` /
``stream_closed`` at the end), and ``reports.build_report`` lifts it out of
there. So a sweep that cleared the obvious column would have deleted nothing
at all for exactly the calls that had the most to say, while the product
claimed a ninety-day policy.

Three places, therefore, every time: the column, the persisted report, and the
event payloads.

Erasure removes content and keeps continuity — the same split the repo's own
``contracts.lifecycle.Tombstone`` pins. The event rows stay, with their kind
and their timestamps, because they are the audit log; only the spoken text
inside them goes. The call keeps its number, its duration, its cost and its
consent record: that is the customer's receipt and our evidence that consent
was given, and none of it is anybody's voice.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from app.db.voice_models import VoiceCall, VoiceCallEvent
from app.voice import storage
from sqlalchemy import func
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

#: The Owner's policy. Plain constants, not settings: an environment variable
#: has to be declared in the compose ``environment:`` block to reach the
#: container at all, and a declared-but-unset one arrives as ``""``. A blank
#: retention period is not a tuning mistake, it is an unbounded one.
AUDIO_RETENTION_DAYS = 30
TRANSCRIPT_RETENTION_DAYS = 90

#: Event kinds whose payload carries what someone said out loud.
TRANSCRIPT_EVENT_KINDS = frozenset({"realtime_session_closed", "stream_closed", "transcript_turn"})

#: Keys inside those payloads holding speech. ``transcript`` is the callee,
#: ``response`` is the agent — and the agent's line quotes the callee often
#: enough that keeping it would defeat the point.
SPOKEN_KEYS = ("transcript", "response")

#: Report keys that are transcript, as opposed to metadata about the call.
REPORT_TRANSCRIPT_KEYS = ("transcription", "turns")

#: Why an erasure happened. Same vocabulary as ``contracts.lifecycle``.
REASON_RETENTION = "retention_expiry"
REASON_USER_REQUEST = "user_request"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime | None:
    """Postgres hands these back aware; SQLite drops the offset on write."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def call_age_reference(call: VoiceCall) -> datetime | None:
    """When the retention clock starts: the end of the call, else its start.

    ``ended_at`` is null on a call that never completed — one that is still
    running, or that died without a final webhook. Falling back to
    ``started_at`` means an abandoned call still ages out; using only
    ``ended_at`` would keep those forever, and a call that failed halfway is
    exactly the kind that never gets tidied up by hand.
    """
    return _aware(call.ended_at) or _aware(call.started_at)


# ---------------------------------------------------------------------------
# What is still here to erase
# ---------------------------------------------------------------------------


def has_audio(call: VoiceCall) -> bool:
    return bool(call.recording_url or call.recording_external_url)


def _report_has_transcript(call: VoiceCall) -> bool:
    payload = call.report_payload
    if not isinstance(payload, dict):
        return False
    transcription = payload.get("transcription")
    if isinstance(transcription, str) and transcription.strip():
        return True
    turns = payload.get("turns")
    return isinstance(turns, list) and len(turns) > 0


def _event_has_speech(event: VoiceCallEvent) -> bool:
    payload = event.payload
    if not isinstance(payload, dict):
        return False
    for key in SPOKEN_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return True
    turns = payload.get("turns")
    if isinstance(turns, list):
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            for key in SPOKEN_KEYS:
                value = turn.get(key)
                if isinstance(value, str) and value.strip():
                    return True
    return False


def _transcript_events(db: Session, call: VoiceCall) -> list[VoiceCallEvent]:
    return (
        db.query(VoiceCallEvent)
        .filter(
            VoiceCallEvent.call_id == call.id,
            VoiceCallEvent.kind.in_(tuple(TRANSCRIPT_EVENT_KINDS)),
        )
        .all()
    )


def has_transcript(db: Session, call: VoiceCall) -> bool:
    """True while any of the three places still holds speech."""
    if (call.transcription or "").strip():
        return True
    if _report_has_transcript(call):
        return True
    return any(_event_has_speech(e) for e in _transcript_events(db, call))


# ---------------------------------------------------------------------------
# Erasure
# ---------------------------------------------------------------------------


def _record(
    db: Session, call: VoiceCall, *, what: str, reason: str, detail: dict[str, Any]
) -> None:
    """Append the proof. Without this, 'we deleted it' is only a claim."""
    db.add(
        VoiceCallEvent(
            call_id=call.id,
            tenant_id=call.tenant_id,
            kind="retention_erasure",
            payload={"erased": what, "reason": reason, "at": _now().isoformat(), **detail},
        )
    )


def erase_audio(db: Session, call: VoiceCall, *, reason: str = REASON_RETENTION) -> bool:
    """Delete the recording. False when nothing was erased.

    False covers both "there was no audio" and "the bytes could not be
    removed" — a caller that needs to tell those apart asks ``has_audio``
    first.

    The object goes first and the row forgets the URL only if that succeeded.
    The other order loses the address of a file that still exists, which no
    later sweep can then find — a leak dressed up as a deletion.
    """
    if not has_audio(call):
        return False

    stored_url = call.recording_url or ""
    if stored_url and not storage.delete_recording(stored_url):
        log.warning("retention: object not deleted, keeping the pointer for call %s", call.id)
        return False

    call.recording_url = None
    # The provider-hosted copy. Twilio ages its own recordings out, but the
    # URL is a pointer to a third party's voice and we do not keep pointers to
    # audio we have promised to stop holding.
    call.recording_external_url = None

    payload = call.report_payload
    if isinstance(payload, dict):
        # Reassigned, not mutated: SQLAlchemy does not track in-place edits to
        # a JSON column, so an in-place change is written nowhere.
        call.report_payload = {**payload, "recording_url": None, "recording_external_url": None}

    _record(db, call, what="audio", reason=reason, detail={"policy_days": AUDIO_RETENTION_DAYS})
    return True


def _redact_turn(turn: Any) -> Any:
    if not isinstance(turn, dict):
        return turn
    return {**turn, **{k: "" for k in SPOKEN_KEYS if k in turn}}


def erase_transcript(db: Session, call: VoiceCall, *, reason: str = REASON_RETENTION) -> bool:
    """Remove the words from all three places they live in."""
    if not has_transcript(db, call):
        return False

    call.transcription = None

    payload = call.report_payload
    if isinstance(payload, dict):
        cleaned = {**payload}
        for key in REPORT_TRANSCRIPT_KEYS:
            if key in cleaned:
                cleaned[key] = None if key == "transcription" else []
        # The report embeds a copy of the timeline, so the words are in there
        # twice; leaving this one would make the erasure cosmetic.
        events = cleaned.get("events")
        if isinstance(events, list):
            cleaned["events"] = [_redact_event_payload(e) for e in events]
        call.report_payload = cleaned

    redacted_events = 0
    for event in _transcript_events(db, call):
        if not _event_has_speech(event):
            continue
        original = event.payload if isinstance(event.payload, dict) else {}
        cleaned_payload = {**original}
        for key in SPOKEN_KEYS:
            if key in cleaned_payload:
                cleaned_payload[key] = ""
        turns = cleaned_payload.get("turns")
        if isinstance(turns, list):
            cleaned_payload["turns"] = [_redact_turn(t) for t in turns]
        cleaned_payload["redacted"] = True
        # The row itself stays. Its kind and its timestamp are the audit log
        # (OWASP A09) and are not personal data; only the speech goes.
        event.payload = cleaned_payload
        redacted_events += 1

    _record(
        db,
        call,
        what="transcript",
        reason=reason,
        detail={"policy_days": TRANSCRIPT_RETENTION_DAYS, "events_redacted": redacted_events},
    )
    return True


def _redact_event_payload(event: Any) -> Any:
    if not isinstance(event, dict):
        return event
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return event
    cleaned = {**payload}
    for key in SPOKEN_KEYS:
        if key in cleaned:
            cleaned[key] = ""
    turns = cleaned.get("turns")
    if isinstance(turns, list):
        cleaned["turns"] = [_redact_turn(t) for t in turns]
    return {**event, "payload": cleaned}


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------


def sweep(
    db: Session,
    *,
    now: datetime | None = None,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Erase everything past its policy. Safe to run as often as you like.

    Idempotent without a flag column: a call is picked up only while it still
    holds something, so a second run finds nothing to do. That also means a
    call that never had a recording — consent denied — is never touched and
    never generates an erasure event for a thing that never existed.

    Committed per call. One row whose object storage is unreachable must not
    roll back the erasures that did succeed.

    ``dry_run`` walks the same rows through the same tests and skips only the
    writing. It is a branch inside this function rather than a second counting
    routine on purpose: a preview that selects rows by its own logic can report
    zero while the real run erases hundreds, and the whole use of a preview is
    that it is trustworthy.
    """
    now = now or _now()
    audio_cutoff = now - timedelta(days=AUDIO_RETENTION_DAYS)
    transcript_cutoff = now - timedelta(days=TRANSCRIPT_RETENTION_DAYS)

    counts = {"examined": 0, "audio_erased": 0, "transcripts_erased": 0, "audio_failed": 0}

    # Narrowed in SQL, not in Python. `voice_calls` grows with every call ever
    # placed and the sweep runs on a schedule forever; loading the whole table
    # to discard almost all of it gets slower every day it runs. The audio
    # cutoff is the more recent of the two, so it is the wider net: a row too
    # young for it is too young for the transcript cutoff as well.
    reference_column = func.coalesce(VoiceCall.ended_at, VoiceCall.started_at)
    query = (
        db.query(VoiceCall)
        .filter(reference_column <= audio_cutoff)
        .order_by(VoiceCall.started_at.asc())
    )
    if limit is not None:
        query = query.limit(limit)

    for call in query.all():
        reference = call_age_reference(call)
        if reference is None:
            continue
        counts["examined"] += 1

        touched = False
        if reference <= audio_cutoff and has_audio(call):
            if dry_run:
                counts["audio_erased"] += 1
            elif erase_audio(db, call):
                counts["audio_erased"] += 1
                touched = True
            else:
                counts["audio_failed"] += 1

        if reference <= transcript_cutoff:
            if dry_run:
                if has_transcript(db, call):
                    counts["transcripts_erased"] += 1
            elif erase_transcript(db, call):
                counts["transcripts_erased"] += 1
                touched = True

        if touched:
            db.commit()
        elif not dry_run:
            db.rollback()

    if dry_run:
        # Nothing above wrote, but a failed `has_transcript` read or a stray
        # autoflush must not be left sitting in the session either.
        db.rollback()

    return counts
