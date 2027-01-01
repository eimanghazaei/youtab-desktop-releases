"""Phase 5.A — VerifyChannel abstraction tests.

These tests run *without* a real Twilio account. They prove:

1. The SMS channel self-registers under both ``sms`` and ``sms_twilio``.
2. ``is_configured`` reports False when env is missing, True when set.
3. ``supports_recipient`` accepts E.164 and rejects garbage.
4. The verification service dispatches through the registry — we
   register a fake channel and observe the side-effects.
5. Legacy ``verify_client.start_verification`` / ``check_verification``
   still work via the new channel.
6. ``ChannelError`` / ``ChannelConfigError`` propagate with stable codes.

The verification service is exercised end-to-end against an in-memory
SQLite session so the rate-limit + DB lifecycle code is also covered.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import pytest

# Register the tables this suite's Base.metadata.create_all() must build. The
# voice service transitively imports app.office.models, whose
# organization_workspace_authorities carries a ForeignKey to "organizations";
# without app.db.org_models (which defines that table) in the metadata,
# create_all raises NoReferencedTableError. Importing it here — as voice_models
# is imported below — keeps the FK resolvable. Organization has no further FKs.
from app.db import org_models  # noqa: F401
from app.db.database import Base
from app.db.voice_models import PhoneVerificationAttempt, VerifiedPhoneNumber  # noqa: F401
from app.voice import verify_service
from app.voice.verification import (
    ChannelConfigError,
    ChannelError,
    CheckResult,
    StartResult,
    VerifyChannel,
    get_channel,
    list_channels,
    register_channel,
)
from app.voice.verification.channels.sms_twilio import SmsTwilioChannel
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _FakeSmsChannel:
    """Records every call, returns canned results."""

    name = "sms"
    provider = "fake_sms"
    recipient_kind = "phone_e164"

    def __init__(self, *, approve: bool = True) -> None:
        self.approve = approve
        self.start_calls: list[dict[str, Any]] = []
        self.check_calls: list[dict[str, Any]] = []
        self._last_sid: str | None = None

    def is_configured(self) -> bool:
        return True

    def supports_recipient(self, recipient: str) -> bool:
        return recipient.startswith("+")

    def start(
        self, *, recipient: str, locale: str | None = None, country_code: str | None = None
    ) -> StartResult:
        sid = f"VE{uuid.uuid4().hex[:24]}"
        self._last_sid = sid
        self.start_calls.append(
            {"recipient": recipient, "locale": locale, "country_code": country_code}
        )
        return StartResult(
            request_sid=sid,
            status="pending",
            channel=self.name,
            recipient=recipient,
            provider=self.provider,
        )

    def check(self, *, recipient: str, code: str, request_sid: str | None = None) -> CheckResult:
        self.check_calls.append({"recipient": recipient, "code": code, "request_sid": request_sid})
        approved = self.approve and code == "111111"
        return CheckResult(
            request_sid=request_sid or self._last_sid or "VEunknown",
            status="approved" if approved else "pending",
            valid=approved,
            channel=self.name,
            provider=self.provider,
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_session() -> Iterator[Session]:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)
    Session_ = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    s = Session_()
    try:
        yield s
    finally:
        s.close()
        engine.dispose()


@contextmanager
def _registered(channel: VerifyChannel) -> Iterator[VerifyChannel]:
    """Temporarily replace the registered channel for the test, restoring
    the real Twilio SMS channel afterwards."""
    try:
        previous: VerifyChannel | None = get_channel(channel.name)
    except ChannelConfigError:
        previous = None
    register_channel(channel)
    try:
        yield channel
    finally:
        if previous is not None:
            register_channel(previous)


# ---------------------------------------------------------------------------
# Protocol + registry
# ---------------------------------------------------------------------------


def test_sms_twilio_self_registers_under_both_names() -> None:
    names = {c.name for c in list_channels()}
    assert "sms" in names
    assert "sms_twilio" in names


def test_protocol_runtime_check() -> None:
    ch = SmsTwilioChannel()
    assert isinstance(ch, VerifyChannel)


def test_sms_twilio_is_configured_reflects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_VERIFY_SERVICE_SID", raising=False)
    assert SmsTwilioChannel().is_configured() is False

    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACxxx")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "secret")
    monkeypatch.setenv("TWILIO_VERIFY_SERVICE_SID", "VAxxx")
    assert SmsTwilioChannel().is_configured() is True


@pytest.mark.parametrize(
    "recipient,expected",
    [
        ("+31617436969", True),
        ("+1234567890", True),
        ("31617436969", False),  # missing '+'
        ("", False),
        ("+abc1234567", False),
        ("+0123456789", False),  # E.164 disallows leading-zero country
    ],
)
def test_sms_twilio_recipient_validation(recipient: str, expected: bool) -> None:
    assert SmsTwilioChannel().supports_recipient(recipient) is expected


def test_get_channel_raises_for_unknown_name() -> None:
    with pytest.raises(ChannelConfigError) as ei:
        get_channel("definitely_not_a_channel")
    assert ei.value.code == "channel_not_registered"


def test_sms_twilio_start_without_env_raises_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_VERIFY_SERVICE_SID", raising=False)
    with pytest.raises(ChannelConfigError) as ei:
        SmsTwilioChannel().start(recipient="+31617436969")
    assert ei.value.code == "verify_misconfigured"


# ---------------------------------------------------------------------------
# verify_service dispatch
# ---------------------------------------------------------------------------


def test_service_start_dispatches_through_registry(db_session: Session) -> None:
    fake = _FakeSmsChannel()
    with _registered(fake):
        out = verify_service.start(
            db_session,
            org_id="org_test",
            user_id="user_test",
            phone_number="+31617436969",
            channel="sms",
            audit_ctx={"ip": "1.2.3.4", "ua": "pytest", "request_id": "req-1"},
        )

    assert out["channel"] == "sms"
    assert out["status"] == "pending"
    assert len(fake.start_calls) == 1
    assert fake.start_calls[0]["recipient"] == "+31617436969"
    assert fake.start_calls[0]["country_code"] == "NL"

    row = (
        db_session.query(VerifiedPhoneNumber)
        .filter(VerifiedPhoneNumber.phone_number == "+31617436969")
        .one()
    )
    assert row.verification_status == "pending"
    assert row.verification_channel == "sms"
    assert row.verification_request_sid is not None


def test_service_check_marks_row_verified_on_approval(db_session: Session) -> None:
    fake = _FakeSmsChannel(approve=True)
    with _registered(fake):
        verify_service.start(
            db_session,
            org_id="org_test",
            user_id="user_test",
            phone_number="+31617436969",
            channel="sms",
        )
        out = verify_service.check(
            db_session,
            org_id="org_test",
            user_id="user_test",
            phone_number="+31617436969",
            code="111111",
        )

    assert out["status"] == "verified"
    row = (
        db_session.query(VerifiedPhoneNumber)
        .filter(VerifiedPhoneNumber.phone_number == "+31617436969")
        .one()
    )
    assert row.verified is True
    assert row.verification_status == "verified"
    assert isinstance(row.verification_completed_at, datetime)


def test_service_check_increments_attempts_on_bad_code(db_session: Session) -> None:
    fake = _FakeSmsChannel(approve=True)  # only "111111" approves
    with _registered(fake):
        verify_service.start(
            db_session,
            org_id="org_test",
            user_id="user_test",
            phone_number="+31617436969",
            channel="sms",
        )
        with pytest.raises(ChannelError) as ei:
            verify_service.check(
                db_session,
                org_id="org_test",
                user_id="user_test",
                phone_number="+31617436969",
                code="000000",
            )
        assert ei.value.code == "invalid_code"

    row = (
        db_session.query(VerifiedPhoneNumber)
        .filter(VerifiedPhoneNumber.phone_number == "+31617436969")
        .one()
    )
    assert row.verification_attempts == 1
    assert row.verification_status == "pending"


def test_service_rate_limits_per_number(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify_service, "MAX_STARTS_PER_NUMBER_HOUR", 2)
    fake = _FakeSmsChannel()
    with _registered(fake):
        for _ in range(2):
            verify_service.start(
                db_session,
                org_id="org_test",
                user_id=None,
                phone_number="+31617436969",
                channel="sms",
            )
        with pytest.raises(verify_service.RateLimited) as ei:
            verify_service.start(
                db_session,
                org_id="org_test",
                user_id=None,
                phone_number="+31617436969",
                channel="sms",
            )
        assert ei.value.code == "too_many_starts_for_number"
        assert ei.value.retry_after == 3600


def test_service_rejects_already_verified(db_session: Session) -> None:
    fake = _FakeSmsChannel(approve=True)
    with _registered(fake):
        verify_service.start(
            db_session,
            org_id="org_test",
            user_id="u",
            phone_number="+31617436969",
            channel="sms",
        )
        verify_service.check(
            db_session,
            org_id="org_test",
            user_id="u",
            phone_number="+31617436969",
            code="111111",
        )
        with pytest.raises(verify_service.VerificationAlreadyApproved):
            verify_service.start(
                db_session,
                org_id="org_test",
                user_id="u",
                phone_number="+31617436969",
                channel="sms",
            )


# ---------------------------------------------------------------------------
# Legacy shim still works
# ---------------------------------------------------------------------------


def test_legacy_verify_client_delegates_to_registry() -> None:
    from app.voice import verify_client

    fake = _FakeSmsChannel(approve=True)
    with _registered(fake):
        r = verify_client.start_verification("+31617436969")
        assert r.sid.startswith("VE")
        assert r.channel == "sms"

        c = verify_client.check_verification("+31617436969", "111111")
        assert c.valid is True
        assert c.status == "approved"


def test_legacy_exceptions_subclass_channel_errors() -> None:
    from app.voice.verify_client import VerifyConfigurationError, VerifyServiceError

    assert issubclass(VerifyConfigurationError, ChannelConfigError)
    assert issubclass(VerifyServiceError, ChannelError)
