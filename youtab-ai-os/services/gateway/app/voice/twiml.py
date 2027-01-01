"""TwiML generation — the markup Twilio executes when our call connects.

We assemble TwiML as plain XML rather than pulling in
``twilio.twiml.voice_response`` for the simple cases (``<Say>``,
``<Record>``); when realtime voice (Phase 4) lands we will use
``<Connect><Stream>`` and at that point a stronger builder is justified.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from app.i18n.languages import DEFAULT_LANGUAGE

DEFAULT_SAY_VOICE = "alice"
DEFAULT_SAY_LANGUAGE = DEFAULT_LANGUAGE.code

# How long Twilio is allowed to record the *callee* answering. Capped at 1 hour
# by Twilio anyway; we cap at 10 minutes here for cost predictability.
DEFAULT_MAX_RECORDING_SECONDS = 600


def speak_then_record_twiml(
    *,
    message: str,
    record: bool = True,
    voice: str = DEFAULT_SAY_VOICE,
    language: str = DEFAULT_SAY_LANGUAGE,
    record_callback_url: str | None = None,
    transcribe_callback_url: str | None = None,
    max_recording_seconds: int = DEFAULT_MAX_RECORDING_SECONDS,
) -> str:
    """Compose the TwiML Twilio renders when the call connects.

    Plays ``message`` via Twilio's TTS, then optionally records the callee's
    response. Recording + transcription callbacks deliver async to our
    webhooks.

    The Phase 4 streaming voice path will replace ``<Record>`` with
    ``<Connect><Stream url="wss://api.youtab.io/v1/voice/stream/..." />``.
    """
    parts: list[str] = ['<?xml version="1.0" encoding="UTF-8"?>', "<Response>"]
    safe_message = escape(message or "")
    parts.append(
        f'  <Say voice="{escape(voice)}" language="{escape(language)}">{safe_message}</Say>'
    )

    if record:
        attrs = [
            f'maxLength="{int(max_recording_seconds)}"',
            'playBeep="true"',
            'trim="trim-silence"',
        ]
        if record_callback_url:
            attrs.append(f'recordingStatusCallback="{escape(record_callback_url)}"')
            attrs.append('recordingStatusCallbackEvent="completed"')
        if transcribe_callback_url:
            attrs.append('transcribe="true"')
            attrs.append(f'transcribeCallback="{escape(transcribe_callback_url)}"')
        parts.append(f'  <Record {" ".join(attrs)} />')

    parts.append("</Response>")
    return "\n".join(parts)


def consent_prompt_twiml(
    *,
    prompt: str,
    consent_callback_url: str,
    voice: str = DEFAULT_SAY_VOICE,
    language: str = DEFAULT_SAY_LANGUAGE,
    speech_timeout_seconds: int = 6,
) -> str:
    """Compose the TwiML that asks the callee for recording consent.

    Uses Twilio's ``<Gather>`` to capture either DTMF (1 = yes, 2 = no) or
    speech ("yes" / "no" / etc.). The gather POSTs the result to
    ``consent_callback_url``; the consent webhook (``/twiml/consent``) then
    chooses whether to include ``<Record>`` in the next TwiML.

    Without input the gather falls through to ``<Hangup/>`` — silence is
    treated as no-consent (and the call ends rather than continues
    silently, which the conversation engine of Phase 4 will revisit).
    """
    safe_prompt = escape(prompt)
    return "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<Response>",
            f'  <Gather input="dtmf speech" '
            f'action="{escape(consent_callback_url)}" '
            f'method="POST" '
            f'numDigits="1" '
            f'speechTimeout="{int(speech_timeout_seconds)}" '
            f'language="{escape(language)}">',
            f'    <Say voice="{escape(voice)}" language="{escape(language)}">'
            f"{safe_prompt}</Say>",
            "  </Gather>",
            "  <Hangup />",
            "</Response>",
        ]
    )


def speak_only_twiml(
    *,
    message: str,
    voice: str = DEFAULT_SAY_VOICE,
    language: str = DEFAULT_SAY_LANGUAGE,
    transcribe_callback_url: str | None = None,
) -> str:
    """TwiML used when the callee declined recording.

    We still play the message and (optionally) capture a Twilio
    transcription of the OUTBOUND audio only — that's already what the
    user authored, so it's not subject to two-party consent rules in any
    jurisdiction. The user gets a structured report based on metadata +
    the message they wrote, but no audio of the callee.
    """
    safe_message = escape(message or "")
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<Response>",
        f'  <Say voice="{escape(voice)}" language="{escape(language)}">{safe_message}</Say>',
        "  <Hangup />",
        "</Response>",
    ]
    return "\n".join(parts)


def connect_stream_twiml(
    *,
    stream_url: str,
    track: str | None = None,
    action: str | None = None,
    method: str | None = None,
) -> str:
    """Compose a ``<Connect><Stream>`` TwiML response.

    Used in the consent-granted branch (Phase 4.1) and the bypass-mode
    branch (Phase 4.5) when ``STREAMING_MODE=stream``. Twilio opens a
    WebSocket to ``stream_url`` for the duration of the call and bridges
    audio in both directions.

    ``action`` / ``method`` are emitted on the ``<Connect>`` verb (NOT the
    ``<Stream>`` noun) so Twilio notifies us when the connected stream ends —
    the inbound voicemail flow relies on this to know the agent leg completed
    and to email the transcript. Twilio's ``<Connect>`` verb supports only
    ``action`` and ``method`` (there is no ``statusCallback`` there); the
    ``<Stream>`` noun's ``statusCallback`` reports stream lifecycle events, not
    terminal ``CallStatus``. Outbound calls get their status callback at
    call-creation time via the REST API, so they omit it here.

    Important: the ``track`` attribute is **only valid under** ``<Start>``,
    not ``<Connect>``. Inside ``<Connect>`` Twilio rejects the TwiML if
    ``track`` is set. We default to ``None`` (no attribute emitted)
    which gives Twilio's correct ``<Connect>`` default behaviour (both
    directions bridged). Callers wanting ``<Start><Stream>`` (the
    parallel-streaming flavour, lands in a future phase) will use a
    different helper.
    """
    # Inside an XML attribute value we must escape the quote character too.
    # ``xml.sax.saxutils.escape`` only handles & < > by default; pass the
    # entities map so a stream_url containing ``"`` renders as ``&quot;``
    # (required for Twilio to accept the TwiML — and asserted by
    # ``test_connect_stream_twiml_escapes_url``).
    _ATTR_ENTITIES = {'"': "&quot;", "'": "&apos;"}
    stream_attrs = [f'url="{escape(stream_url, _ATTR_ENTITIES)}"']
    if track:
        stream_attrs.append(f'track="{escape(track, _ATTR_ENTITIES)}"')
    connect_attrs: list[str] = []
    if action:
        connect_attrs.append(f'action="{escape(action, _ATTR_ENTITIES)}"')
    if method:
        connect_attrs.append(f'method="{escape(method, _ATTR_ENTITIES)}"')
    connect_open = "  <Connect"
    if connect_attrs:
        connect_open += " " + " ".join(connect_attrs)
    connect_open += ">"
    return "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<Response>",
            connect_open,
            f'    <Stream {" ".join(stream_attrs)} />',
            "  </Connect>",
            "</Response>",
        ]
    )


def hangup_twiml(reason: str = "") -> str:
    """Minimal hang-up response. Used when a call comes in but we have no
    business taking it (e.g. an unrecognised inbound number)."""
    if reason:
        safe = escape(reason)
        return (
            '<?xml version="1.0" encoding="UTF-8"?><Response>'
            f'<Say voice="{DEFAULT_SAY_VOICE}">{safe}</Say><Hangup /></Response>'
        )
    return '<?xml version="1.0" encoding="UTF-8"?><Response><Hangup /></Response>'


def dial_then_agent_twiml(
    *,
    owner_number: str,
    timeout: int,
    no_answer_action_url: str,
) -> str:
    """Dial the owner, then hand off to the agent on no-answer.

    Used by the inbound voicemail flow: Twilio rings ``owner_number`` for
    ``timeout`` seconds. When the dial ends, Twilio POSTs to
    ``no_answer_action_url`` with a ``DialCallStatus`` form field so the
    no-answer handler can connect the realtime agent (or hang up if the owner
    answered).
    """
    return "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<Response>",
            f'  <Dial timeout="{int(timeout)}" '
            f'action="{escape(no_answer_action_url)}" method="POST">',
            f"    <Number>{escape(owner_number)}</Number>",
            "  </Dial>",
            "</Response>",
        ]
    )
