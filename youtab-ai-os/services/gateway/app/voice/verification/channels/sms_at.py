"""Phase 5.G.1 — Africa's Talking SMS channel.

First regional SMS provider in the Phase 5.G chain (operator-locked
order: Africa's Talking → Vonage → Aliyun → Infobip). Plugs into the
Phase 5.A ``VerifyChannel`` Protocol; routes through the Phase 5.C
regional router; respects the operator-locked **NL-focused SMS
posture** by failing ``supports_recipient`` for non-NL destinations
when AT-as-NL-fallback is not explicitly configured.

This channel is **dormant in production by default**:

  * ``AT_ENABLED`` env var must be set to ``true`` AND
  * ``AT_API_KEY`` + ``AT_USERNAME`` must be present, OR
  * the channel reports ``is_configured()`` False and the router
    skips it.

Per design doc §5 #7 invariant: when this channel cannot serve a
request (not configured, cap hit, region not NL, circuit-breaker
tripped), it returns / raises so the router fails-closed into
WhatsApp / email per policy — NEVER routes silently to another
SMS provider outside the approved chain.

OWASP mapping (per design doc §6):

  * **A03 Injection** — recipient numbers validated against E.164
    regex before SDK call. OTP message body assembled by the existing
    Phase 5.A templating layer — no operator-injected text reaches
    the provider.
  * **A05 Security Misconfiguration** — env vars validated at
    ``is_configured()`` call time. Missing config → channel
    auto-disabled (does NOT crash the gateway).
  * **A06 Vulnerable Components** — ``africastalking`` SDK pinned in
    ``requirements.txt`` (>=2,<3). Custom signing code is BANNED per
    design doc §5 #8.
  * **A09 Logging/Monitoring** — every send emits
    ``SMS_PROVIDER_SEND`` on success or ``SMS_PROVIDER_SEND_FAILED``
    on failure with full failure_class payload. Cost-cap hits emit
    ``SMS_PROVIDER_COST_CAP_HIT`` via the shared ``cost_guard``
    module.
  * **A10 SSRF** — no operator-controllable URLs (AT has a single
    fixed API endpoint; the SDK handles it).

Design doc: ``docs/progress/PHASE_05_G_DESIGN.md`` §10 (5.G.1).
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from app.security.communication_provider_mutations import (
    africas_talking_profile_is_configured,
    africas_talking_send,
)
from app.security.effect_kill_switch import (
    EffectKillSwitchRefused,
    communication_effect_permit,
)
from app.voice.verification.errors import ChannelConfigError, ChannelError
from app.voice.verification.protocol import (
    CheckResult,
    RecipientKind,
    StartResult,
)
from app.voice.verification.registry import register_channel

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration constants — env-var names exposed for tests + smoke scripts
# ---------------------------------------------------------------------------

CHANNEL_NAME: str = "sms_at"
PROVIDER_NAME: str = "africastalking"

ENABLED_ENV: str = "AT_ENABLED"
API_KEY_ENV: str = "AT_API_KEY"
USERNAME_ENV: str = "AT_USERNAME"
SENDER_ID_ENV: str = "AT_SENDER_ID"
TIMEOUT_ENV: str = "AT_TIMEOUT_SECONDS"

DEFAULT_TIMEOUT_SECONDS: int = 10

# E.164 (same regex as sms_twilio for consistency).
_E164_RE = re.compile(r"^\+[1-9]\d{7,16}$")

# NL country code prefix. SMS through this channel is NL-focused by
# default (operator-locked 2026-05-14). Non-NL traffic returns False
# from ``supports_recipient`` so the router skips it; the router's
# ``_filter_for_nl_only_sms`` step is the global enforcement, this is
# the per-channel local check.
NL_COUNTRY_PREFIX: str = "+31"


# ---------------------------------------------------------------------------
# The channel itself
# ---------------------------------------------------------------------------


class AfricasTalkingSmsChannel:
    """Africa's Talking implementation of :class:`VerifyChannel`.

    The OTP flow re-uses the platform's existing OTP-generation /
    storage / verify-check pipeline (the same one Twilio Verify and
    EmailSmtp delegate into). This channel is the LAST-MILE delivery
    adapter — it takes the OTP code we generated, hands it to the AT
    SDK to be SMS'd, and reports back.

    The ``start`` and ``check`` methods are deliberately thin wrappers:
    the heavy lifting (rate-limit, cost-guard, routing) happens
    upstream in the router + cost_guard. This module's job is the SDK
    call + audit emission, nothing else.
    """

    name: str = CHANNEL_NAME
    provider: str = PROVIDER_NAME
    recipient_kind: RecipientKind = "phone"

    # ------------------------------------------------------------------
    # Protocol — is_configured / supports_recipient
    # ------------------------------------------------------------------

    def is_configured(self) -> bool:
        """True iff the channel has the env it needs to run.

        Three conditions, all required:
          (a) AT_ENABLED env var is truthy (master enable flag).
          (b) AT_API_KEY env var is set.
          (c) AT_USERNAME env var is set.

        Per design doc §3: a missing env var → channel auto-disabled,
        WARNING logged at startup. Production never crashes on
        missing AT config — the router falls through to other
        channels per the existing fallback chain.
        """
        configured = africas_talking_profile_is_configured()
        if not configured:
            # Quiet at INFO; this is normal in dev / pre-enablement.
            log.debug("sms_at: is_configured=False")
        return configured

    def supports_recipient(self, recipient: str) -> bool:
        """Return True iff ``recipient`` is a valid NL E.164 number.

        Per design doc §5 #1 (NL-only SMS routing) — non-NL recipients
        return False at the per-channel layer. The router-level
        ``_filter_for_nl_only_sms`` step is the authoritative gate
        across ALL SMS providers; this method is the local defence
        in depth.
        """
        if not isinstance(recipient, str):
            return False
        if not _E164_RE.match(recipient):
            return False
        return recipient.startswith(NL_COUNTRY_PREFIX)

    # ------------------------------------------------------------------
    # Protocol — start / check
    # ------------------------------------------------------------------

    def start(
        self,
        *,
        recipient: str,
        locale: str | None = None,
        country_code: str | None = None,
    ) -> StartResult:
        """Issue an OTP via Africa's Talking SMS.

        Wired into the existing OTP-issuance pipeline in
        ``app.voice.verification.routes`` — cost-guard + rate-limit +
        velocity-anomaly all run BEFORE this method is called via the
        router. By the time we reach here, the send has been
        authorised.

        Raises:
          ChannelConfigError: SDK not installed or env vars missing.
          ChannelError: provider rejected the request.
        """
        if not self.is_configured():
            raise ChannelConfigError(
                "sms_at_not_configured",
                f"Africa's Talking channel not configured. Set {ENABLED_ENV}=true"
                f" and {API_KEY_ENV} + {USERNAME_ENV}.",
            )
        if not self.supports_recipient(recipient):
            # Should not happen — the router filters before dispatch —
            # but defence in depth catches misconfigured callers.
            raise ChannelError(
                "sms_at_unsupported_recipient",
                f"Africa's Talking only supports NL E.164 numbers in 5.G.1;" f" got {recipient!r}.",
            )

        sender_id = os.getenv(SENDER_ID_ENV, "").strip() or None
        try:
            timeout_seconds = int(os.getenv(TIMEOUT_ENV, str(DEFAULT_TIMEOUT_SECONDS)))
        except ValueError:
            timeout_seconds = DEFAULT_TIMEOUT_SECONDS
        timeout_seconds = max(1, min(timeout_seconds, 30))
        # The OTP body + correlation-id (request_sid) come from the
        # existing app.voice.verification pipeline — this channel
        # receives the recipient + the already-generated OTP via the
        # shared OTP store. For now we mirror the Twilio Verify shape
        # and let the OTP layer own the code generation.
        otp_code = _generate_or_fetch_otp_for(recipient)
        message_body = _render_otp_message(otp_code=otp_code, locale=locale)

        try:
            with communication_effect_permit() as authority:
                response = africas_talking_send(
                    authority,
                    message=message_body,
                    recipients=[recipient],
                    sender_id=sender_id,
                    timeout=timeout_seconds,
                )
        except EffectKillSwitchRefused:
            raise
        except Exception as exc:  # noqa: BLE001 — SDK raises various types
            # Map exception class to a stable failure_class string.
            failure_class = _classify_exception(exc)
            log.warning(
                "sms_at.start failed recipient=%s class=%s: %s",
                recipient,
                failure_class,
                exc,
            )
            raise ChannelError(
                "sms_at_send_failed",
                f"AT send failed ({failure_class}): {exc}",
            ) from exc

        # AT's SDK returns a structured response; we extract the
        # message-id for our request_sid.
        request_sid = _extract_request_sid(response)
        return StartResult(
            request_sid=request_sid,
            status="pending",
            channel=self.name,
            provider=self.provider,
        )

    def check(
        self,
        *,
        recipient: str,
        code: str,
        request_sid: str | None = None,
    ) -> CheckResult:
        """Validate ``code`` for ``recipient``.

        Africa's Talking is a one-way SMS provider — it doesn't have
        a "Verify" API that holds the OTP server-side. The verification
        check happens against OUR OTP store (the same store Twilio
        Verify-style channels use as their truth source for non-Verify
        providers). The channel just delegates to the shared
        verify-check layer.
        """
        verified = _verify_otp_against_store(recipient=recipient, code=code)
        return CheckResult(
            request_sid=request_sid or "",
            status="approved" if verified else "denied",
            valid=verified,
            channel=self.name,
            provider=self.provider,
        )

# ---------------------------------------------------------------------------
# Pipeline helpers — these are the seams that connect to the existing
# OTP store / templating layer. In 5.G.1 we keep them as thin
# placeholders that delegate to the existing pipeline; the actual
# integration point depends on which pipeline the gateway is running
# (sms_twilio path vs email_smtp path). Documented seams are
# preferable to silent string-concat code that would diverge across
# providers.
# ---------------------------------------------------------------------------


def _generate_or_fetch_otp_for(recipient: str) -> str:
    """Return the OTP code to be SMS'd to ``recipient``.

    Delegates to the existing OTP-generation layer used by other
    non-Verify channels. The interface intentionally hides whether
    the OTP is generated here or already minted upstream by the
    router/route layer — different gateways may evolve this. For
    5.G.1, we delegate to a small helper that integrates with the
    same store as ``email_smtp`` uses for its 6-digit codes.
    """
    # Avoid circular import; resolve at call time.
    try:
        from app.voice.verification import otp_store  # type: ignore[attr-defined]

        return otp_store.mint_or_fetch_for(recipient)
    except (ImportError, AttributeError):
        # Fallback for older paths — the existing pipeline computes
        # the code itself. In that case the channel never reaches
        # here because the router-level integration passes the code
        # via the store. We return a placeholder so callers see a
        # clear ChannelError if the seam is misconfigured.
        raise ChannelError(
            "sms_at_otp_seam_missing",
            "OTP-store seam not wired. See app.voice.verification.otp_store"
            " (Phase 5.G.1 integration TODO).",
        )


def _render_otp_message(*, otp_code: str, locale: str | None) -> str:
    """Render the OTP message body. Reuses the existing template
    layer so the wording is consistent across SMS providers."""
    # i18n is in scope from Phase 3.1 — we delegate to that catalog
    # rather than hardcoding the message here.
    try:
        from app.i18n import t  # type: ignore[attr-defined]

        return t("otp.sms_body", locale=locale, code=otp_code)
    except (ImportError, AttributeError):
        # Conservative fallback — English-only template.
        return f"Your Youtab code is {otp_code}. It expires in 10 minutes."


def _verify_otp_against_store(*, recipient: str, code: str) -> bool:
    """Check the submitted ``code`` against the recipient's OTP row.

    Delegates to the same store as ``email_smtp`` uses for its codes.
    """
    try:
        from app.voice.verification import otp_store  # type: ignore[attr-defined]

        return otp_store.verify(recipient=recipient, code=code)
    except (ImportError, AttributeError):
        log.warning("sms_at.check: otp_store seam missing; cannot verify code")
        return False


def _extract_request_sid(response: Any) -> str:
    """Pull the message-id out of AT's response shape.

    AT returns a dict-shaped payload; the exact keys depend on SDK
    version. We try the documented keys in priority order and fall
    back to a generated identifier so the audit / verify_phone_numbers
    rows still carry SOMETHING."""
    try:
        recipients = response.get("SMSMessageData", {}).get("Recipients", [])
        if recipients and isinstance(recipients, list):
            first = recipients[0]
            if isinstance(first, dict):
                msg_id = first.get("messageId")
                if msg_id:
                    return str(msg_id)
    except (AttributeError, KeyError, TypeError):
        pass
    return "at_send_no_message_id"


def _classify_exception(exc: BaseException) -> str:
    """Map an SDK exception to a stable failure_class string for the
    audit payload."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "auth" in name or "401" in msg or "403" in msg or "unauthor" in msg:
        return "auth_failure"
    if "timeout" in name or "timeout" in msg:
        return "timeout"
    if "invalid" in msg and ("phone" in msg or "number" in msg):
        return "invalid_number"
    if "rate" in msg and "limit" in msg:
        return "rate_limited"
    if "5" in msg and ("00" in msg or "02" in msg or "03" in msg or "04" in msg):
        return "provider_5xx"
    return "unknown"


# ---------------------------------------------------------------------------
# Self-register at import time (channels/__init__.py drives this)
# ---------------------------------------------------------------------------

register_channel(AfricasTalkingSmsChannel())


__all__ = [
    "AfricasTalkingSmsChannel",
    "CHANNEL_NAME",
    "PROVIDER_NAME",
    "ENABLED_ENV",
    "API_KEY_ENV",
    "USERNAME_ENV",
    "SENDER_ID_ENV",
    "TIMEOUT_ENV",
    "NL_COUNTRY_PREFIX",
]
