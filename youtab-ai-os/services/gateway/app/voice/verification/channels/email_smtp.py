"""Self-managed SMTP email channel for the Phase 5.A VerifyChannel
abstraction (delivered in Phase 5.B).

The channel **does not** own the verification lifecycle — that lives in
:mod:`app.email_verify.service`, which uses its own tables and rate
limiter. The channel is the routing seam: when the Phase 5.C router
picks ``email`` for a verification, it dispatches through this class so
the request shape matches every other channel.

Why two layers (channel + service)?

* Channels are stateless and registered at import time.
* Services own DB state and rate-limit logic.
* This keeps :mod:`app.voice.verification.registry` decoupled from
  SQLAlchemy sessions, which makes Phase 5.D's routing decisions
  testable without spinning up a database.

For now the channel uses :mod:`app.db.database.SessionLocal` directly
when invoked, matching how the SMS channel reaches Twilio via env. A
future refactor can pass the session in via context.
"""
from __future__ import annotations

import logging
import os
import re

from app.security.communication_provider_mutations import smtp_profile_is_configured
from app.voice.verification.errors import ChannelConfigError, ChannelError
from app.voice.verification.protocol import (
    CheckResult,
    RecipientKind,
    StartResult,
    VerifyChannel,
)
from app.voice.verification.registry import register_channel

log = logging.getLogger(__name__)


_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"
)


class EmailSmtpChannel:
    """Self-managed SMTP-relay implementation of :class:`VerifyChannel`."""

    name: str = "email"
    provider: str = "smtp_relay"
    recipient_kind: RecipientKind = "email"

    # ------------------------------------------------------------------
    # Capability gates — consulted by the 5.D router.
    # ------------------------------------------------------------------

    def is_configured(self) -> bool:
        """True iff the operator has enough env to even attempt a send.

        We accept fake-delivery as a valid configuration so Phase 5.B can
        prove the channel works end-to-end during the DNS-propagation
        window. The 5.D health-feedback loop already knows the difference
        because the provider name flips to ``smtp_relay_fake``.
        """
        domain = os.getenv("MAIL_DOMAIN")
        if not domain:
            return False
        if os.getenv("MAIL_FAKE_DELIVERY", "").lower() in {"1", "true", "yes"}:
            return True
        # Real-relay mode requires host + a sender envelope.
        return smtp_profile_is_configured("relay") and bool(
            os.getenv("MAIL_SENDER") or domain
        )

    def supports_recipient(self, recipient: str) -> bool:
        return bool(recipient) and bool(_EMAIL_RE.match(recipient))

    # ------------------------------------------------------------------
    # Operations — delegate to the email_verify service for state.
    # ------------------------------------------------------------------

    def start(
        self,
        *,
        recipient: str,
        locale: str | None = None,
        country_code: str | None = None,  # noqa: ARG002 — reserved for 5.D telemetry
    ) -> StartResult:
        if not self.is_configured():
            raise ChannelConfigError(
                "email_misconfigured",
                "MAIL_DOMAIN / MAIL_HOST / MAIL_SENDER not set; set "
                "MAIL_FAKE_DELIVERY=true for dev or configure a relay.",
                provider=self.provider,
            )
        if not self.supports_recipient(recipient):
            raise ChannelError(
                "invalid_email",
                "Recipient is not a valid email address.",
                http_status=400,
                provider=self.provider,
            )

        # Lazy imports so the channel module stays importable without
        # SQLAlchemy session machinery loaded yet (matters for tests).
        from app.db.database import SessionLocal
        from app.email_verify import service as email_service

        # The channel layer doesn't know the tenant context the way the
        # HTTP route does. Operators driving this channel via the 5.D
        # router always pass tenant via the agent's request context;
        # until that wiring lands, we surface a clear error so nobody
        # accidentally talks to the channel without a tenant.
        org_id = os.getenv("MAIL_DEFAULT_ORG_ID") or ""
        if not org_id:
            raise ChannelError(
                "missing_tenant_context",
                "EmailSmtpChannel called without a tenant — Phase 5.B "
                "routes provide it; the 5.D router will inject it from "
                "the agent's request context. For ad-hoc testing set "
                "MAIL_DEFAULT_ORG_ID in the gateway env.",
                http_status=500,
                provider=self.provider,
            )

        db = SessionLocal()
        try:
            out = email_service.start(
                db,
                org_id=org_id,
                user_id=None,
                email=recipient,
                locale=locale,
            )
        except email_service.RateLimited as exc:
            raise ChannelError(
                exc.code,
                f"rate limited; retry after {exc.retry_after}s",
                http_status=429,
                provider=self.provider,
            ) from exc
        except email_service.AddressSuppressed as exc:
            raise ChannelError(
                "address_suppressed",
                str(exc),
                http_status=410,
                provider=self.provider,
            ) from exc
        except email_service.EmailVerifyError as exc:
            raise ChannelError(
                exc.code,
                exc.message,
                http_status=exc.http_status or 502,
                provider=self.provider,
            ) from exc
        finally:
            db.close()

        return StartResult(
            request_sid=out["id"],
            status=out.get("status", "pending"),
            channel=self.name,
            recipient=recipient,
            provider=out.get("provider", self.provider),
            expires_in_seconds=int(out.get("expires_in_seconds") or 600),
        )

    def check(
        self,
        *,
        recipient: str,
        code: str,
        request_sid: str | None = None,  # noqa: ARG002 — DB looks up by email
    ) -> CheckResult:
        if not self.supports_recipient(recipient):
            raise ChannelError(
                "invalid_email",
                "Recipient is not a valid email address.",
                http_status=400,
                provider=self.provider,
            )

        from app.db.database import SessionLocal
        from app.email_verify import service as email_service

        org_id = os.getenv("MAIL_DEFAULT_ORG_ID") or ""
        if not org_id:
            raise ChannelError(
                "missing_tenant_context",
                "EmailSmtpChannel.check called without a tenant.",
                http_status=500,
                provider=self.provider,
            )

        db = SessionLocal()
        try:
            email_service.check(
                db,
                org_id=org_id,
                user_id=None,
                email=recipient,
                code=code,
            )
        except email_service.EmailVerifyError:
            return CheckResult(
                request_sid=request_sid or "",
                status="denied",
                valid=False,
                channel=self.name,
                provider=self.provider,
            )
        except email_service.RateLimited as exc:
            raise ChannelError(
                exc.code,
                f"rate limited; retry after {exc.retry_after}s",
                http_status=429,
                provider=self.provider,
            ) from exc
        finally:
            db.close()

        return CheckResult(
            request_sid=request_sid or "",
            status="approved",
            valid=True,
            channel=self.name,
            provider=self.provider,
        )


# ---------------------------------------------------------------------------
# Self-registration. Same pattern as sms_twilio: register under canonical
# name + provider-pinned alias so the 5.D router can address either.
# ---------------------------------------------------------------------------

register_channel(EmailSmtpChannel())


class _EmailSmtpAlias(EmailSmtpChannel):
    name: str = "email_smtp"


register_channel(_EmailSmtpAlias())


__all__ = ["EmailSmtpChannel"]
