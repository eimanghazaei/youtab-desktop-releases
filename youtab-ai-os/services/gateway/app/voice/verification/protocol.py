"""Verification channel protocol (Phase 5.A).

A *channel* is one way to prove control of a recipient:

    SMS   — Twilio Verify v2, Africa's Talking (5.E), Aliyun (5.E), ...
    Email — SendGrid / SES / Postmark   (5.B)
    WhatsApp — Twilio + Infobip          (5.C)
    Voice — Twilio call OTP              (5.C)

Every channel implements the same minimal contract:

    start(recipient, locale=None, country_code=None) -> StartResult
    check(recipient, code, request_sid=None)         -> CheckResult
    is_configured()                                  -> bool
    supports_recipient(recipient)                    -> bool

Channels are stateless beyond provider config. They are looked up by
``name`` from :mod:`app.voice.verification.registry`. The intelligent
router (5.D) picks a channel using the country-capabilities matrix,
then calls these primitives — channels never know about routing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

# The kinds of recipients a channel knows how to address. Phone-channels
# expect E.164; email-channels expect RFC 5322. A channel declares which
# kind(s) it accepts via :meth:`VerifyChannel.recipient_kind`.
RecipientKind = Literal["phone_e164", "email"]


@dataclass(frozen=True, slots=True)
class StartResult:
    """Outcome of an OTP issuance.

    ``request_sid`` is the *provider's* handle for this verification —
    Twilio's ``VEXXXX``, SendGrid's ``message_id``, etc. The verification
    service stores it on the row so subsequent ``check`` calls can be
    correlated.
    """

    request_sid: str
    status: str                                  # 'pending' | 'approved' | 'canceled'
    channel: str                                 # the channel.name (canonical)
    recipient: str                               # echo back what the provider used
    provider: str                                # e.g. 'twilio_verify', 'sendgrid'
    expires_in_seconds: int = 600


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of a code submission.

    ``valid`` is ``True`` iff the provider says the code matches and the
    verification is now approved. Channels MUST set ``valid=False`` for
    any non-approved status — the verification service treats that as a
    failure and increments the attempt counter.
    """

    request_sid: str
    status: str                                  # 'approved' | 'pending' | 'canceled' | 'denied'
    valid: bool
    channel: str
    provider: str


@runtime_checkable
class VerifyChannel(Protocol):
    """The contract every verification channel implements."""

    #: Canonical, stable channel identifier. Persisted in
    #: ``verified_phone_numbers.verification_channel`` and emitted in
    #: audit logs — never rename without a migration.
    name: str

    #: Provider identifier for telemetry / health scoring. May be
    #: shared across channels of the same provider
    #: (``"twilio"`` for ``sms_twilio`` and ``whatsapp_twilio``).
    provider: str

    #: What kind of recipient string this channel accepts.
    recipient_kind: RecipientKind

    def is_configured(self) -> bool:
        """Return ``True`` iff the channel has the env it needs to run.

        The intelligent router consults this so an unconfigured channel
        is skipped during fallback rather than failing the entire
        verification attempt.
        """
        ...

    def supports_recipient(self, recipient: str) -> bool:
        """Return ``True`` iff this channel can address ``recipient``.

        Phone channels return False for emails and vice-versa. Channels
        with country restrictions (e.g. Aliyun for non-CN numbers) can
        return False here too.
        """
        ...

    def start(
        self,
        *,
        recipient: str,
        locale: str | None = None,
        country_code: str | None = None,
    ) -> StartResult:
        """Issue an OTP.

        Raises
        ------
        ChannelConfigError
            Operator hasn't configured the channel.
        ChannelError
            Provider rejected the request (invalid recipient, quota
            exceeded, etc.).
        """
        ...

    def check(
        self,
        *,
        recipient: str,
        code: str,
        request_sid: str | None = None,
    ) -> CheckResult:
        """Validate ``code`` for ``recipient``.

        ``request_sid`` is the value returned by a previous ``start``.
        Channels that need it (e.g. SES email verification, where there
        is no global Service SID) MUST raise ``ChannelError`` with code
        ``"missing_request_sid"`` if it's not provided.

        Raises
        ------
        ChannelConfigError, ChannelError — see :meth:`start`.
        """
        ...


__all__ = ["VerifyChannel", "StartResult", "CheckResult", "RecipientKind"]
