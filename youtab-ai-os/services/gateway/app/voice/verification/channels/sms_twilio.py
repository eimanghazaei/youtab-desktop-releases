"""Twilio Verify v2 SMS channel (Phase 5.A).

The Twilio implementation that's been carrying the SMS OTP flow since
Phase 5 ships here. The legacy entry points in ``app.voice.verify_client``
delegate to this class so existing routes keep working unchanged while
new code uses the channel API.

Configuration (all via env, read at call-time so test fixtures can
patch them):

    TWILIO_ACCOUNT_SID         — required (already mandated by Phase 3)
    TWILIO_AUTH_TOKEN          — required
    TWILIO_VERIFY_SERVICE_SID  — required for this channel
                                  (one Verify Service per environment)

The channel is *registered with the verification registry under both*
``"sms"`` and ``"sms_twilio"`` — operators who want to pin the routing
to a specific provider can reference the long name; the short name is
the default the verification service uses today and the routing
matrix uses in 5.D.
"""

from __future__ import annotations

import logging
import random
import re
import time

from app.security.communication_provider_mutations import (
    CommunicationProviderError,
    twilio_check_verification,
    twilio_profile_is_configured,
    twilio_start_verification,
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


# E.164 — '+' followed by 8–15 digits. We're deliberately lenient on the
# upper bound; some providers (PhoneNumberUtil et al.) cap at 15, but
# we'd rather defer to Twilio's validator than reject a legitimate edge.
_E164_RE = re.compile(r"^\+[1-9]\d{7,16}$")


# Stable Youtab error codes for Twilio Verify return codes.
# Reference: https://www.twilio.com/docs/api/errors
_TWILIO_CODE_MAP: dict[int, str] = {
    60200: "invalid_parameter",
    60202: "max_check_attempts_reached",
    60203: "max_send_attempts_reached",
    60205: "sms_not_supported",
    60212: "too_many_concurrent_requests",
    60223: "verification_disabled",
    60410: "verification_already_approved",
    60600: "ineligible_number",
}


def _map_twilio_code(code: int | None) -> str:
    if code is None:
        return "unknown_twilio_error"
    return _TWILIO_CODE_MAP.get(code, f"twilio_error_{code}")


class SmsTwilioChannel:
    """SMS one-time-passcode via Twilio Verify v2."""

    name: str = "sms"
    provider: str = "twilio_verify"
    recipient_kind: RecipientKind = "phone_e164"

    _MAX_RETRIES = 3
    _BASE_BACKOFF_S = 0.4

    # ------------------------------------------------------------------
    # Capability gates — consulted by the router in 5.D
    # ------------------------------------------------------------------

    def is_configured(self) -> bool:
        return twilio_profile_is_configured("verify")

    def supports_recipient(self, recipient: str) -> bool:
        return bool(recipient) and bool(_E164_RE.match(recipient))

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def start(
        self,
        *,
        recipient: str,
        locale: str | None = None,
        country_code: str | None = None,  # noqa: ARG002 — reserved for 5.D telemetry
    ) -> StartResult:
        self._require_e164(recipient)
        if not self.is_configured():
            raise ChannelConfigError(
                "verify_misconfigured",
                "Twilio account credentials and Verify service are required.",
                provider=self.provider,
            )
        kwargs: dict[str, str] = {"to": recipient, "channel": "sms"}
        if locale:
            kwargs["locale"] = locale

        last_exc: Exception | None = None
        with communication_effect_permit() as authority:
            for attempt in range(self._MAX_RETRIES):
                try:
                    v = twilio_start_verification(
                        authority,
                        create_args=kwargs,
                    )
                    return StartResult(
                        request_sid=v.sid,
                        status=v.status,
                        channel=self.name,
                        recipient=v.to,
                        provider=self.provider,
                    )
                except Exception as exc:  # noqa: BLE001 — Twilio exception hierarchy is wide
                    last_exc = exc
                    if isinstance(exc, CommunicationProviderError):
                        try:
                            provider_code = int(exc.code)
                        except ValueError:
                            provider_code = None
                        raise ChannelError(
                            _map_twilio_code(provider_code),
                            exc.message,
                            http_status=exc.http_status or 503,
                            provider=self.provider,
                        ) from exc
                    # Network / transient — backoff with jitter.
                    wait = self._BASE_BACKOFF_S * (2**attempt) + random.uniform(0, 0.2)
                    log.warning(
                        "sms_twilio.start transient failure attempt=%d/%d sleeping=%.2fs: %s",
                        attempt + 1,
                        self._MAX_RETRIES,
                        wait,
                        exc,
                    )
                    time.sleep(wait)

        raise ChannelError(
            "service_unavailable",
            f"Twilio Verify unreachable after {self._MAX_RETRIES} attempts: {last_exc}",
            http_status=503,
            provider=self.provider,
        )

    def check(
        self,
        *,
        recipient: str,
        code: str,
        request_sid: str | None = None,  # noqa: ARG002 — Twilio looks up by to=
    ) -> CheckResult:
        self._require_e164(recipient)
        if not self.is_configured():
            raise ChannelConfigError(
                "verify_misconfigured",
                "Twilio account credentials and Verify service are required.",
                provider=self.provider,
            )
        if not code or not code.strip():
            raise ChannelError(
                "missing_code",
                "Verification code is required.",
                http_status=400,
                provider=self.provider,
            )

        try:
            with communication_effect_permit() as authority:
                vc = twilio_check_verification(
                    authority,
                    recipient=recipient,
                    code=code.strip(),
                )
                return CheckResult(
                    request_sid=vc.sid,
                    status=vc.status,
                    valid=(vc.status == "approved"),
                    channel=self.name,
                    provider=self.provider,
                )
        except EffectKillSwitchRefused:
            raise
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, CommunicationProviderError):
                try:
                    provider_code = int(exc.code)
                except ValueError:
                    provider_code = None
                raise ChannelError(
                    _map_twilio_code(provider_code),
                    exc.message,
                    http_status=exc.http_status or 503,
                    provider=self.provider,
                ) from exc
            raise ChannelError(
                "service_unavailable",
                f"Twilio Verify unreachable: {exc}",
                http_status=503,
                provider=self.provider,
            ) from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_e164(self, recipient: str) -> None:
        if not self.supports_recipient(recipient):
            raise ChannelError(
                "invalid_phone_number",
                "Phone number must be E.164 (begin with '+' followed by 8–17 digits).",
                http_status=400,
                provider=self.provider,
            )

# ---------------------------------------------------------------------------
# Self-registration — fires on first import of the package.
# ---------------------------------------------------------------------------


_singleton = SmsTwilioChannel()
register_channel(_singleton)


# Provider-pinned alias so routing can address "sms_twilio" explicitly
# without changing the canonical channel name. Same instance — same
# rate-limit + health-score state.
class _SmsTwilioAlias(SmsTwilioChannel):
    name: str = "sms_twilio"


register_channel(_SmsTwilioAlias())


__all__ = ["SmsTwilioChannel"]
