"""Shared authentication for requests initiated by Twilio.

Twilio webhooks and Media Stream WebSocket upgrades use the same HMAC-SHA1
signature contract.  Keeping that contract in one module prevents the socket
path from drifting into trusting the client-supplied ``accountSid`` frame as
authentication while the HTTP webhook path verifies the actual provider.
"""

from __future__ import annotations

import logging
import os

from twilio.request_validator import RequestValidator

log = logging.getLogger(__name__)


def verify_twilio_signature(*, url: str, params: dict[str, str], signature: str) -> bool:
    """Verify Twilio's signature over an exact public URL and form fields.

    ``ALLOW_UNSIGNED_TWILIO_WEBHOOKS`` remains an explicit local-development
    escape hatch shared with the existing webhook path. Production is
    fail-closed when the token or signature is absent.
    """
    bypass_requested = os.getenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "").lower() in {
        "1",
        "true",
        "yes",
    }
    if bypass_requested:
        app_env = os.getenv("APP_ENV", "").lower()
        if app_env not in {"local", "development", "test"}:
            log.error("unsigned Twilio bypass requested outside explicit development; refusing")
            return False
        log.warning("ALLOW_UNSIGNED_TWILIO_WEBHOOKS is set — skipping HMAC check")
        return True

    token = os.getenv("TWILIO_AUTH_TOKEN")
    if not token:
        log.warning("TWILIO_AUTH_TOKEN missing; refusing Twilio request")
        return False
    if not signature:
        return False

    # Use Twilio's maintained canonicalisation. Provider parameters may evolve;
    # a hand-rolled allow-list would eventually validate a different message.
    try:
        return RequestValidator(token).validate(url, params, signature)
    except Exception as exc:  # noqa: BLE001 — malformed provider input fails closed
        log.warning("Twilio signature validation failed: %s", exc.__class__.__name__)
        return False
