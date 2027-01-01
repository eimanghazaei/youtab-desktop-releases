"""Legacy Twilio Verify v2 shim (kept for Phase 5 backward-compat).

The real implementation moved to
:mod:`app.voice.verification.channels.sms_twilio` as part of the Phase
5.A channel abstraction. This module re-exports the old names so any
code (and tests) that still imports them keeps working::

    from app.voice.verify_client import start_verification, check_verification
    from app.voice.verify_client import VerifyServiceError, VerifyConfigurationError

New code should use the channel API directly::

    from app.voice.verification import get_channel
    channel = get_channel("sms")
    channel.start(recipient=..., locale=...)

The exception classes here are subclasses of the new
:class:`ChannelError` / :class:`ChannelConfigError` so a single
``except`` block in the routes layer covers both old and new call
sites during the migration window.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.voice.verification import (
    CheckResult,
    ChannelConfigError,
    ChannelError,
    StartResult,
    get_channel,
)


# ---------------------------------------------------------------------------
# Legacy exception classes — preserved import paths.
# ---------------------------------------------------------------------------


class VerifyConfigurationError(ChannelConfigError):
    """Operator misconfiguration. Use :class:`ChannelConfigError` in new code."""

    def __init__(self, message: str, *, code: str = "verify_misconfigured") -> None:
        super().__init__(code, message, provider="twilio_verify")


class VerifyServiceError(ChannelError):
    """Provider rejected the request. Use :class:`ChannelError` in new code."""

    def __init__(self, code: str, message: str, http_status: int | None = None):
        super().__init__(code, message, http_status=http_status, provider="twilio_verify")


# ---------------------------------------------------------------------------
# Legacy result dataclasses — preserved for any caller that hadn't yet
# migrated to the new StartResult / CheckResult.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StartVerificationResult:
    sid: str
    status: str
    channel: str
    to: str

    @classmethod
    def _from_new(cls, r: StartResult) -> "StartVerificationResult":
        return cls(sid=r.request_sid, status=r.status, channel=r.channel, to=r.recipient)


@dataclass(frozen=True, slots=True)
class CheckVerificationResult:
    sid: str
    status: str
    valid: bool
    channel: str

    @classmethod
    def _from_new(cls, r: CheckResult) -> "CheckVerificationResult":
        return cls(sid=r.request_sid, status=r.status, valid=r.valid, channel=r.channel)


# ---------------------------------------------------------------------------
# Legacy function entrypoints — thin wrappers over the SMS channel.
# ---------------------------------------------------------------------------


def start_verification(
    to: str,
    *,
    channel: Literal["sms", "call", "whatsapp", "email"] = "sms",
    locale: str | None = None,
) -> StartVerificationResult:
    """Legacy entrypoint. New code: :func:`app.voice.verification.get_channel`."""
    ch = get_channel(channel)
    return StartVerificationResult._from_new(
        ch.start(recipient=to, locale=locale)
    )


def check_verification(to: str, code: str) -> CheckVerificationResult:
    """Legacy entrypoint. New code: :func:`app.voice.verification.get_channel`."""
    ch = get_channel("sms")
    return CheckVerificationResult._from_new(ch.check(recipient=to, code=code))


__all__ = [
    "VerifyConfigurationError",
    "VerifyServiceError",
    "StartVerificationResult",
    "CheckVerificationResult",
    "start_verification",
    "check_verification",
]
