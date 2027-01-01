"""Tests for Twilio HMAC signature verification.

We exercise the shared helper with signatures computed independently from the
SDK-backed verifier. The algorithm is the public Twilio spec: HMAC-SHA1 over
``URL + sorted(key+value).join("")``, base64-encoded.
"""

from __future__ import annotations

import base64
import hashlib
import hmac

import pytest

from app.voice import request_auth
from app.voice.webhooks import _verify_twilio_signature


def _sign(token: str, url: str, params: dict[str, str]) -> str:
    payload = url
    for k in sorted(params.keys()):
        payload += k + params[k]
    return base64.b64encode(
        hmac.new(token.encode("utf-8"), payload.encode("utf-8"), hashlib.sha1).digest()
    ).decode("ascii")


def test_valid_signature_passes(monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok_test")
    monkeypatch.delenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", raising=False)
    url = "https://api.youtab.io/v1/voice/webhooks/twilio/status?call_id=abc"
    params = {"CallSid": "CAxyz", "CallStatus": "completed"}
    sig = _sign("tok_test", url, params)
    assert _verify_twilio_signature(url=url, params=params, signature=sig) is True


def test_tampered_signature_rejected(monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok_test")
    monkeypatch.delenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", raising=False)
    url = "https://api.youtab.io/v1/voice/webhooks/twilio/status?call_id=abc"
    params = {"CallSid": "CAxyz", "CallStatus": "completed"}
    sig = _sign("tok_test", url, params)
    # Flip a bit in the (decoded) signature.
    bad = list(base64.b64decode(sig))
    bad[0] ^= 0xFF
    tampered = base64.b64encode(bytes(bad)).decode("ascii")
    assert _verify_twilio_signature(url=url, params=params, signature=tampered) is False


def test_wrong_token_rejected(monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok_test")
    monkeypatch.delenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", raising=False)
    url = "https://api.youtab.io/v1/voice/webhooks/twilio/status?call_id=abc"
    params = {"CallSid": "CAxyz", "CallStatus": "completed"}
    sig = _sign("DIFFERENT", url, params)
    assert _verify_twilio_signature(url=url, params=params, signature=sig) is False


def test_missing_token_rejected_even_with_signature(monkeypatch):
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", raising=False)
    url = "https://api.youtab.io/v1/voice/webhooks/twilio/status"
    params = {"CallStatus": "completed"}
    assert _verify_twilio_signature(url=url, params=params, signature="anything") is False


def test_validator_exception_is_a_refusal(monkeypatch):
    class BrokenValidator:
        def __init__(self, _token):
            pass

        def validate(self, _url, _params, _signature):
            raise ValueError("malformed signature")

    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok_test")
    monkeypatch.delenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", raising=False)
    monkeypatch.setattr(request_auth, "RequestValidator", BrokenValidator)
    assert _verify_twilio_signature(url="https://example.test", params={}, signature="bad") is False


def test_param_reordering_does_not_change_signature(monkeypatch):
    """Sanity check on the canonicalisation: the order params arrive in
    doesn't affect the signature — the spec requires sorting by key."""
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok_test")
    monkeypatch.delenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", raising=False)
    url = "https://api.youtab.io/v1/voice/webhooks/twilio/status"
    a = {"CallStatus": "completed", "CallSid": "CAxyz"}
    b = {"CallSid": "CAxyz", "CallStatus": "completed"}
    assert _sign("tok_test", url, a) == _sign("tok_test", url, b)


def test_unsigned_mode_when_explicitly_enabled(monkeypatch):
    """The dev-only escape hatch is honoured."""
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")
    assert _verify_twilio_signature(url="x", params={}, signature="") is True


def test_unsigned_mode_cannot_be_enabled_in_production(monkeypatch):
    """A stray production env value cannot silently remove provider auth."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")
    assert _verify_twilio_signature(url="x", params={}, signature="") is False


def test_unsigned_mode_fails_closed_when_environment_is_unspecified(monkeypatch):
    """A missing APP_ENV is unknown authority, not implicit development."""
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")
    assert _verify_twilio_signature(url="x", params={}, signature="") is False
