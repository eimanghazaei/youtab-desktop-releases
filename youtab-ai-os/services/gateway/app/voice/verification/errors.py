"""Stable error vocabulary for verification channels (Phase 5.A).

Channels raise :class:`ChannelError` for runtime failures and
:class:`ChannelConfigError` for operator-misconfiguration. Both carry
stable ``code`` strings so the API layer can return RFC 7807 problems
without leaking provider-specific identifiers.

Legacy aliases (``VerifyServiceError``, ``VerifyConfigurationError``)
are kept in :mod:`app.voice.verify_client` for backward compat with
Phase 5 routes that haven't been migrated to the channel API yet.
"""
from __future__ import annotations


class ChannelError(RuntimeError):
    """A channel rejected the request for a non-transient reason.

    Attributes
    ----------
    code:
        Stable Youtab error code (e.g. ``"invalid_code"``,
        ``"max_send_attempts_reached"``). Maps 1:1 to a problem+json
        ``detail`` so SDKs can switch on it.
    message:
        Human-readable explanation. Safe to surface to the end user.
    http_status:
        HTTP status the API should return (400 / 403 / 429 / 502 / 503).
    provider:
        Originating channel/provider name (``"sms_twilio"``,
        ``"email_sendgrid"``, ...). Used by the 5.D health-feedback loop
        to decay a provider's score when it misbehaves.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int | None = None,
        provider: str | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.http_status = http_status
        self.provider = provider
        super().__init__(f"{code}: {message}")


class ChannelConfigError(RuntimeError):
    """A channel can't run because its operator-controlled env is missing
    or malformed.

    Distinct from :class:`ChannelError` because the API layer treats this
    as a 503 (operator must fix config) rather than a 4xx (caller error).
    """

    def __init__(self, code: str, message: str, *, provider: str | None = None) -> None:
        self.code = code
        self.message = message
        self.provider = provider
        super().__init__(f"{code}: {message}")


__all__ = ["ChannelError", "ChannelConfigError"]
