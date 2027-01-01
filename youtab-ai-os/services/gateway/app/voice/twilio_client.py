"""Twilio API client — wraps the official SDK with retries + a clean signature.

The Twilio SDK is imported lazily so the gateway boots even when ``twilio``
isn't installed (e.g. running with ``CALL_PROVIDER=simulated`` in CI).
The real outbound-call path requires the SDK; if it's missing or the
account credentials are absent we fail loudly with a clear error.

Retries
-------
Twilio's REST API is largely idempotent for read paths; for ``calls.create``
we retry only on the 5xx + 429 class of errors. We pass the same
``StatusCallback`` URL on each attempt so a retried POST doesn't fire
duplicate webhooks. The retry window is bounded (3 attempts, exponential
backoff with jitter via ``time.sleep`` — ``tenacity`` is *not* used here
because we need to inspect the Twilio exception's HTTP status to decide
retryability, which is cleaner with a hand-rolled loop than nested
predicates).
"""

from __future__ import annotations

import logging
import secrets
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.security.communication_provider_mutations import (
    CommunicationProviderError,
    twilio_create_call,
    twilio_fetch_recording_bytes,
)
from app.security.effect_kill_switch import communication_effect_permit

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


class TwilioConfigurationError(RuntimeError):
    """Raised when Twilio creds are missing in a path that needs them."""


@dataclass(slots=True)
class CallPlacementResult:
    external_call_sid: str
    status: str
    raw: dict[str, Any]


def place_outbound_call(
    *,
    from_number: str,
    to_number: str,
    twiml_url: str,
    status_callback_url: str,
    status_callback_events: tuple[str, ...] = (
        "initiated",
        "ringing",
        "answered",
        "completed",
    ),
    machine_detection: str | None = None,
    timeout_seconds: int = 60,
    db: Session | None = None,
) -> CallPlacementResult:
    """Place an outbound call. Returns the Twilio Call SID + initial status.

    On any retryable error, retries up to 3 times with exponential backoff
    (1s, 2s, 4s) plus jitter. Non-retryable errors (auth, invalid number)
    surface immediately so the caller can mark the run failed.
    """

    def _do_create(authority):
        create_args = {
            "from_": from_number,
            "to": to_number,
            "url": twiml_url,
            "status_callback": status_callback_url,
            "status_callback_event": list(status_callback_events),
            "status_callback_method": "POST",
            "timeout": timeout_seconds,
        }
        # Interactive AI calls must start TwiML/MediaStream immediately.
        # Twilio's synchronous AMD blocks that path until detection finishes,
        # which presented as ~9 seconds of dead air after the callee answered.
        if machine_detection:
            create_args["machine_detection"] = machine_detection
        return twilio_create_call(
            authority,
            create_args=create_args,
        )

    def _is_retryable(exc: BaseException) -> bool:
        if not isinstance(exc, CommunicationProviderError):
            return False
        status = exc.http_status or 0
        return status == 429 or status >= 500

    # Manual retry loop. 3 attempts; exponential backoff with jitter
    # (1s, 2s, 4s) on retryable errors only.
    call = None
    last_exc: Exception | None = None
    # One permit covers the complete bounded retry lifecycle. Releasing between
    # retries would let arming race a later duplicate-capable POST.
    with communication_effect_permit(db) as authority:
        for attempt in range(3):
            try:
                call = _do_create(authority)
                break
            except CommunicationProviderError as exc:
                last_exc = exc
                if not _is_retryable(exc) or attempt == 2:
                    raise
                wait_seconds = (2**attempt) + secrets.SystemRandom().random()
                log.warning(
                    "twilio call create attempt %d/3 failed (status=%s); retrying in %.1fs",
                    attempt + 1,
                    exc.http_status or "?",
                    wait_seconds,
                )
                time.sleep(wait_seconds)

    if call is None:
        # Defensive: the loop either breaks (success) or raises. If we
        # somehow fall through, surface the last exception clearly.
        raise RuntimeError(f"twilio call create exhausted retries: {last_exc}")

    return CallPlacementResult(
        external_call_sid=call.sid,
        status=call.status or "initiated",
        raw={
            "sid": call.sid,
            "status": call.status,
            "direction": call.direction,
            "from": call.from_formatted or from_number,
            "to": call.to_formatted or to_number,
            "uri": call.uri,
        },
    )


def fetch_recording_bytes(recording_url: str) -> bytes:
    """Download a Twilio-hosted recording into memory, then return bytes.

    Twilio's recording URLs require HTTP Basic with ``(account_sid, auth_token)``.
    We avoid streaming to disk because the gateway's worker uploads to MinIO
    in the same handler.
    """
    try:
        return twilio_fetch_recording_bytes(recording_url)
    except CommunicationProviderError as exc:
        raise RuntimeError(f"failed to fetch Twilio recording: {exc.message}") from exc
