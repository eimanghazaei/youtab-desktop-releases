"""Mechanically exclusive transport boundary for communication providers.

Provider SDK imports, client construction, destination opening and mutations
live in this module only. Callers pass inert configuration and payloads. A live
opaque authority is checked immediately before every observable mutation.

Twilio recording retrieval is centralized for destination confinement but is
registered as a read: the emergency effect switch does not revoke already-made
call media or unrelated read-only paths.
"""

from __future__ import annotations

import os
import re
import smtplib
import ssl
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, NoReturn
from urllib.parse import urlsplit

from app.security.effect_kill_switch import (
    CommunicationEffectAuthority,
    require_communication_effect_authority,
)


class CommunicationProviderError(RuntimeError):
    """Stable provider failure that does not leak an SDK type to callers."""

    def __init__(
        self,
        provider: str,
        code: str,
        message: str,
        *,
        http_status: int | None = None,
    ) -> None:
        self.provider = provider
        self.code = code
        self.message = message
        self.http_status = http_status
        super().__init__(f"{provider}:{code}: {message}")


class CommunicationProviderIndeterminateError(CommunicationProviderError):
    """Provider may have accepted an irreversible mutation; never retry blind."""


_SMTP_EOL_RE = re.compile(r"(?:\r\n|\n|\r(?!\n))")
_SMTP_LEADING_PERIOD_RE = re.compile(rb"(?m)^\.")


class _IndeterminateAwareSMTP(smtplib.SMTP):
    """Expose loss after DATA starts as an indeterminate provider outcome."""

    def __init__(
        self,
        authority: CommunicationEffectAuthority,
        *,
        host: str,
        port: int,
        timeout: float,
    ) -> None:
        # SMTP.__init__ opens the provider socket when host is non-empty.  The
        # capability therefore has to dominate super construction, not merely
        # the later send_message call made by the registered adapter.
        require_communication_effect_authority(authority)
        self._communication_effect_authority = authority
        super().__init__(host=host, port=port, timeout=timeout)

    def data(self, msg: Any) -> tuple[int, bytes]:
        # A capability can expire after connection/authentication.  Re-check at
        # the irreversible DATA boundary before handing any payload to SMTP.
        require_communication_effect_authority(self._communication_effect_authority)
        self.putcmd("data")
        code, reply = self.getreply()
        if code != 354:
            raise smtplib.SMTPDataError(code, reply)
        if isinstance(msg, str):
            msg = _SMTP_EOL_RE.sub(smtplib.CRLF, msg).encode("ascii")
        payload = _SMTP_LEADING_PERIOD_RE.sub(b"..", msg)
        if payload[-2:] != smtplib.bCRLF:
            payload += smtplib.bCRLF
        payload += b"." + smtplib.bCRLF
        try:
            # Once any DATA bytes are handed to the socket, a disconnect can
            # no longer prove non-acceptance. Treat both write loss and final
            # reply loss as indeterminate so no caller retries blindly.
            self.send(payload)
            code, reply = self.getreply()
        except (OSError, smtplib.SMTPException) as exc:
            raise CommunicationProviderIndeterminateError(
                "smtp",
                "smtp_final_ack_indeterminate",
                "SMTP DATA outcome is unknown after transport loss",
            ) from exc
        return code, reply


@dataclass(frozen=True, slots=True)
class TwilioCallResult:
    sid: str
    status: str | None
    direction: str | None
    from_formatted: str | None
    to_formatted: str | None
    uri: str | None


@dataclass(frozen=True, slots=True)
class TwilioVerificationResult:
    sid: str
    status: str
    to: str | None


@dataclass(frozen=True, slots=True)
class TwilioCheckResult:
    sid: str
    status: str


def _inert_provider_value(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return {str(key): _inert_provider_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_inert_provider_value(item) for item in value]
    raise CommunicationProviderError("provider", "non_inert_response", type(value).__name__)


def _bounded_float(name: str, default: float) -> float:
    try:
        configured = float(os.getenv(name, str(default)))
    except ValueError:
        configured = default
    return max(1.0, min(configured, 30.0))


def _smtp_config(profile: str) -> dict[str, Any]:
    if profile == "legacy":
        sender = os.getenv("EMAIL_FROM") or "direct@youtab.nl"
        return {
            "host": os.getenv("SMTP_HOST") or "",
            "port": int(os.getenv("SMTP_PORT") or "587"),
            "timeout": _bounded_float("SMTP_TIMEOUT", 15.0),
            "username": os.getenv("SMTP_USERNAME") or sender,
            "password": os.getenv("SMTP_PASSWORD") or "",
            "use_tls": (os.getenv("SMTP_TLS") or "true").lower() == "true",
            "tls_if_available": False,
            "require_ehlo": False,
        }
    if profile == "relay":
        try:
            port = int(os.getenv("MAIL_PORT", "25"))
        except ValueError:
            port = 25
        return {
            "host": os.getenv("MAIL_HOST", "mail-relay"),
            "port": port,
            "timeout": _bounded_float("MAIL_TIMEOUT_SECONDS", 20.0),
            "username": os.getenv("MAIL_USERNAME"),
            "password": os.getenv("MAIL_PASSWORD"),
            "use_tls": os.getenv("MAIL_USE_TLS", "").lower() in {"1", "true", "yes"},
            "tls_if_available": True,
            "require_ehlo": True,
        }
    raise CommunicationProviderError("smtp", "unknown_profile", profile)


def smtp_profile_is_configured(profile: str) -> bool:
    config = _smtp_config(profile)
    if profile == "legacy":
        return bool(config["host"] and config["password"])
    return bool(config["host"])


def twilio_profile_is_configured(profile: str) -> bool:
    """Resolve outbound Twilio credential readiness inside the boundary."""
    try:
        _twilio_credentials()
    except CommunicationProviderError:
        return False
    if profile == "calls":
        return True
    if profile == "verify":
        return bool(os.getenv("TWILIO_VERIFY_SERVICE_SID"))
    raise CommunicationProviderError("twilio", "unknown_profile", profile)


def africas_talking_profile_is_configured() -> bool:
    """Resolve outbound Africa's Talking enablement and credentials here."""
    enabled = os.getenv("AT_ENABLED", "").lower() in {"true", "1", "yes", "on"}
    return bool(
        enabled and os.getenv("AT_API_KEY", "").strip() and os.getenv("AT_USERNAME", "").strip()
    )


def _smtp_client(
    authority: CommunicationEffectAuthority,
    config: Mapping[str, Any],
) -> _IndeterminateAwareSMTP:
    require_communication_effect_authority(authority)
    return _IndeterminateAwareSMTP(
        authority,
        host=str(config["host"]),
        port=int(config["port"]),
        timeout=float(config["timeout"]),
    )


def smtp_send_message(
    authority: CommunicationEffectAuthority,
    message: Any,
    profile: str,
) -> Mapping[str, Any]:
    """Open, authenticate and mutate SMTP under one live permit."""
    require_communication_effect_authority(authority)
    config = _smtp_config(profile)
    provider_accepted = False
    try:
        with _smtp_client(authority, config) as smtp:
            if config["require_ehlo"]:
                smtp.ehlo()
            if config["use_tls"] and (not config["tls_if_available"] or smtp.has_extn("STARTTLS")):
                smtp.starttls(context=ssl.create_default_context())
                if config["require_ehlo"]:
                    smtp.ehlo()
            if config["username"] and config["password"]:
                smtp.login(config["username"], config["password"])
            require_communication_effect_authority(authority)
            refused = smtp.send_message(message)
            provider_accepted = not bool(refused)
    except CommunicationProviderIndeterminateError:
        raise
    except smtplib.SMTPResponseException as exc:
        detail = (
            exc.smtp_error.decode(errors="replace")
            if isinstance(exc.smtp_error, bytes)
            else str(exc.smtp_error)
        )
        raise CommunicationProviderError("smtp", f"smtp_{exc.smtp_code}", detail) from exc
    except (OSError, smtplib.SMTPException) as exc:
        if provider_accepted:
            return {}
        raise CommunicationProviderError(
            "smtp",
            "smtp_unreachable",
            f"Could not reach {config['host']}:{config['port']} - {exc}",
        ) from exc
    except Exception:
        if provider_accepted:
            return {}
        raise
    if refused:
        raise CommunicationProviderError(
            "smtp", "smtp_recipients_refused", f"Relay refused recipients: {refused}"
        )
    return refused


def _twilio_credentials() -> tuple[str, str]:
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    if not account_sid or not auth_token:
        raise CommunicationProviderError(
            "twilio", "credentials_missing", "Twilio credentials missing"
        )
    return account_sid, auth_token


def _twilio_client(authority: CommunicationEffectAuthority) -> Any:
    require_communication_effect_authority(authority)
    try:
        from twilio.rest import Client
    except ImportError as exc:
        raise CommunicationProviderError(
            "twilio", "sdk_missing", "Twilio SDK is not installed"
        ) from exc
    account_sid, auth_token = _twilio_credentials()
    client = Client(account_sid, auth_token)
    if hasattr(client, "http_client"):
        client.http_client.timeout = _bounded_float("TWILIO_HTTP_TIMEOUT_SECONDS", 15.0)
    return client


def _raise_twilio(exc: Exception) -> NoReturn:
    try:
        from twilio.base.exceptions import TwilioRestException
    except ImportError:
        raise CommunicationProviderError("twilio", "transport_error", str(exc)) from exc
    if isinstance(exc, TwilioRestException):
        raise CommunicationProviderError(
            "twilio",
            str(exc.code or "provider_error"),
            exc.msg or str(exc),
            http_status=exc.status,
        ) from exc
    raise CommunicationProviderError("twilio", "transport_error", str(exc)) from exc


def twilio_create_call(
    authority: CommunicationEffectAuthority,
    *,
    create_args: Mapping[str, Any],
) -> Any:
    require_communication_effect_authority(authority)
    try:
        client = _twilio_client(authority)
        require_communication_effect_authority(authority)
        call = client.calls.create(**create_args)
        return TwilioCallResult(
            sid=str(call.sid),
            status=call.status,
            direction=call.direction,
            from_formatted=call.from_formatted,
            to_formatted=call.to_formatted,
            uri=call.uri,
        )
    except CommunicationProviderError:
        raise
    except Exception as exc:
        _raise_twilio(exc)


def twilio_start_verification(
    authority: CommunicationEffectAuthority,
    *,
    create_args: Mapping[str, Any],
) -> Any:
    require_communication_effect_authority(authority)
    try:
        client = _twilio_client(authority)
        service_sid = os.getenv("TWILIO_VERIFY_SERVICE_SID")
        if not service_sid:
            raise CommunicationProviderError("twilio", "service_missing", "Verify service missing")
        service = client.verify.v2.services(service_sid)
        require_communication_effect_authority(authority)
        verification = service.verifications.create(**create_args)
        return TwilioVerificationResult(
            sid=str(verification.sid),
            status=str(verification.status),
            to=verification.to,
        )
    except CommunicationProviderError:
        raise
    except Exception as exc:
        _raise_twilio(exc)


def twilio_check_verification(
    authority: CommunicationEffectAuthority,
    *,
    recipient: str,
    code: str,
) -> Any:
    require_communication_effect_authority(authority)
    try:
        client = _twilio_client(authority)
        service_sid = os.getenv("TWILIO_VERIFY_SERVICE_SID")
        if not service_sid:
            raise CommunicationProviderError("twilio", "service_missing", "Verify service missing")
        service = client.verify.v2.services(service_sid)
        require_communication_effect_authority(authority)
        check = service.verification_checks.create(to=recipient, code=code)
        return TwilioCheckResult(sid=str(check.sid), status=str(check.status))
    except CommunicationProviderError:
        raise
    except Exception as exc:
        _raise_twilio(exc)


def africas_talking_send(
    authority: CommunicationEffectAuthority,
    *,
    message: str,
    recipients: list[str],
    sender_id: str | None,
    timeout: int,
) -> Any:
    require_communication_effect_authority(authority)
    try:
        import africastalking
    except ImportError as exc:
        raise CommunicationProviderError(
            "africastalking", "sdk_missing", "Africa's Talking SDK is not installed"
        ) from exc
    africastalking.initialize(
        os.getenv("AT_USERNAME", "").strip(),
        os.getenv("AT_API_KEY", "").strip(),
    )
    sdk = africastalking.SMS
    require_communication_effect_authority(authority)
    return _inert_provider_value(
        sdk.send(
            message=message,
            recipients=recipients,
            sender_id=sender_id,
            timeout=timeout,
        )
    )


def twilio_fetch_recording_bytes(
    recording_url: str,
) -> bytes:
    """Centralized read-only destination; deliberately needs no effect permit."""
    parsed = urlsplit(recording_url)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    try:
        port = parsed.port
    except ValueError as exc:
        raise CommunicationProviderError(
            "twilio", "recording_destination_refused", "invalid recording URL port"
        ) from exc
    if (
        parsed.scheme != "https"
        or not hostname.endswith(".twilio.com")
        or parsed.username is not None
        or parsed.password is not None
        or port not in {None, 443}
    ):
        raise CommunicationProviderError(
            "twilio", "recording_destination_refused", "non-Twilio recording URL"
        )
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - direct dependency
        raise CommunicationProviderError("twilio", "httpx_missing", "httpx not installed") from exc
    last_error: Exception | None = None
    account_sid, auth_token = _twilio_credentials()
    for suffix in (".wav", ""):
        url = (
            recording_url + suffix
            if suffix and not recording_url.endswith(suffix)
            else recording_url
        )
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.get(url, auth=(account_sid, auth_token))
                response.raise_for_status()
                return response.content
        except Exception as exc:
            last_error = exc
    raise CommunicationProviderError(
        "twilio", "recording_fetch_failed", str(last_error)
    ) from last_error


CommunicationMutation = Callable[..., Any]

COMMUNICATION_PROVIDER_MUTATIONS: Mapping[str, CommunicationMutation] = MappingProxyType(
    {
        "africas_talking.sms.send": africas_talking_send,
        "smtp.send_message": smtp_send_message,
        "twilio.calls.create": twilio_create_call,
        "twilio.verify.check": twilio_check_verification,
        "twilio.verify.start": twilio_start_verification,
    }
)

COMMUNICATION_PROVIDER_READS: Mapping[str, CommunicationMutation] = MappingProxyType(
    {
        "africas_talking.profile.configured": africas_talking_profile_is_configured,
        "smtp.profile.configured": smtp_profile_is_configured,
        "twilio.recordings.fetch": twilio_fetch_recording_bytes,
        "twilio.profile.configured": twilio_profile_is_configured,
    }
)


__all__ = [
    "COMMUNICATION_PROVIDER_MUTATIONS",
    "COMMUNICATION_PROVIDER_READS",
    "CommunicationProviderError",
    "CommunicationProviderIndeterminateError",
    "TwilioCallResult",
    "TwilioCheckResult",
    "TwilioVerificationResult",
    "africas_talking_profile_is_configured",
    "africas_talking_send",
    "smtp_send_message",
    "smtp_profile_is_configured",
    "twilio_check_verification",
    "twilio_create_call",
    "twilio_fetch_recording_bytes",
    "twilio_profile_is_configured",
    "twilio_start_verification",
]
