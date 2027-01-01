"""Real PostgreSQL contention proof for communication-effect arming."""

from __future__ import annotations

import os
import queue
import threading
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from app.admin.safety_controls import audit_kinds
from app.admin.safety_controls import mfa_recovery as recovery
from app.auth.mfa_models import UserMfaTotp, UserRecoveryCode
from app.db.database import SessionLocal, engine
from app.db.email_models import EmailLog
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch
from app.db.mfa_recovery_models import (
    MFA_NOTIFICATION_FAILED,
    RECOVERY_STATUS_APPROVED,
    RECOVERY_STATUS_EXECUTED,
    MfaRecoveryNotificationOutbox,
    MfaRecoveryRequest,
)
from app.db.user_models import AuthAuditLog, User, UserSession
from app.email import service as legacy_email
from app.security import communication_provider_mutations as mutations
from app.security.effect_kill_switch import (
    EffectKillSwitchRefused,
    require_communication_effect_enabled,
)
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.getenv("CI", "").lower() != "true",
    reason="real PostgreSQL contention proof runs in backend CI",
)


@pytest.fixture(scope="module", autouse=True)
def _prove_bootstrap_installed_the_unarmed_kill_switch():
    """Refuse to hide a create_all bootstrap that omitted migration data."""
    db = SessionLocal()
    try:
        row = db.get(PlatformKillSwitch, KILL_SWITCH_ROW_ID)
        assert row is not None, "bootstrap omitted migration 0040's required singleton"
        assert row.armed is False, "contention proofs require the bootstrapped unarmed state"
    finally:
        db.close()
    yield


def test_shared_provider_lock_blocks_arm_until_handoff_finishes() -> None:
    provider_locked = threading.Event()
    provider_finish = threading.Event()
    errors: queue.Queue[BaseException] = queue.Queue()

    def provider() -> None:
        db = SessionLocal()
        try:
            require_communication_effect_enabled(db)
            provider_locked.set()
            if not provider_finish.wait(timeout=5):
                raise TimeoutError("provider test did not receive finish signal")
            db.rollback()
        except BaseException as exc:
            errors.put(exc)
        finally:
            db.close()

    provider_thread = threading.Thread(target=provider)
    provider_thread.start()
    try:
        assert provider_locked.wait(timeout=5)

        arming_db = SessionLocal()
        try:
            arming_db.execute(text("SET LOCAL lock_timeout = '500ms'"))
            with pytest.raises(DBAPIError) as blocked:
                (
                    arming_db.query(PlatformKillSwitch)
                    .filter(PlatformKillSwitch.id == KILL_SWITCH_ROW_ID)
                    .with_for_update()
                    .one()
                )
            assert getattr(blocked.value.orig, "pgcode", None) == "55P03"
            arming_db.rollback()
        finally:
            arming_db.close()
    finally:
        provider_finish.set()
        provider_thread.join(timeout=5)
    assert not provider_thread.is_alive()
    if not errors.empty():
        raise errors.get()

    # Once the provider handoff transaction releases FOR SHARE, the exact
    # exclusive lock used by the arm path must become obtainable.
    arming_db = SessionLocal()
    try:
        (
            arming_db.query(PlatformKillSwitch)
            .filter(PlatformKillSwitch.id == KILL_SWITCH_ROW_ID)
            .with_for_update()
            .one()
        )
        arming_db.rollback()
    finally:
        arming_db.close()


def test_locked_authority_refreshes_a_stale_identity_map_value() -> None:
    stale_db = SessionLocal()
    arming_db = SessionLocal()
    original: tuple[bool, object, object, int] | None = None
    try:
        stale = stale_db.get(PlatformKillSwitch, KILL_SWITCH_ROW_ID)
        assert stale is not None
        stale_db.commit()
        assert stale.armed is False

        armed = (
            arming_db.query(PlatformKillSwitch)
            .filter(PlatformKillSwitch.id == KILL_SWITCH_ROW_ID)
            .with_for_update()
            .one()
        )
        original = (bool(armed.armed), armed.armed_at, armed.armed_by, int(armed.version))
        armed.armed = True
        armed.armed_at = datetime.now(UTC)
        armed.armed_by = "postgres-contention-test"
        armed.version = int(armed.version) + 1
        arming_db.commit()

        # Keep the deliberately stale object alive in the identity map.  The
        # authority query must refresh it from the row it locks, not trust the
        # earlier in-memory ``False`` value.
        stale.__dict__["armed"] = False
        with pytest.raises(EffectKillSwitchRefused, match="kill_switch_active"):
            require_communication_effect_enabled(stale_db)
    finally:
        stale_db.rollback()
        arming_db.rollback()
        if original is not None:
            restored = (
                arming_db.query(PlatformKillSwitch)
                .filter(PlatformKillSwitch.id == KILL_SWITCH_ROW_ID)
                .with_for_update()
                .one()
            )
            restored.armed, restored.armed_at, restored.armed_by, restored.version = original
            arming_db.commit()
        stale_db.close()
        arming_db.close()


def test_legacy_smtp_acceptance_uses_one_pool_connection_and_persists_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    EmailLog.__table__.create(engine, checkfirst=True)
    small_engine = create_engine(
        engine.url.render_as_string(hide_password=False),
        pool_size=1,
        max_overflow=0,
        pool_timeout=1,
    )
    SmallSession = sessionmaker(bind=small_engine)
    db = SmallSession()
    smtp_calls: list[str] = []

    class AcceptedSmtp:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            del args

        def login(self, *args):
            del args

        def send_message(self, _message):
            smtp_calls.append("accepted")
            return {}

    monkeypatch.setenv("SMTP_HOST", "smtp.test")
    monkeypatch.setenv("SMTP_PASSWORD", "configured")
    monkeypatch.setenv("SMTP_TLS", "false")
    monkeypatch.setattr(mutations, "_smtp_client", AcceptedSmtp)
    monkeypatch.setattr(
        legacy_email,
        "SessionLocal",
        MagicMock(side_effect=AssertionError("second session is forbidden")),
    )

    try:
        result = legacy_email.send_email(
            to="pool-one@example.com",
            subject="pool one",
            html_body="<p>accepted</p>",
            db=db,
        )
        assert result["sent"] is True
        assert result["log_persisted"] is True
        assert smtp_calls == ["accepted"]
        persisted = db.get(EmailLog, result["log_id"])
        assert persisted is not None
        assert persisted.status == "sent"
    finally:
        db.rollback()
        db.query(EmailLog).filter(EmailLog.recipient == "pool-one@example.com").delete()
        db.commit()
        db.close()
        small_engine.dispose()


def test_mfa_transition_and_outbox_commit_before_provider_authority_database_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for table in (
        User.__table__,
        AuthAuditLog.__table__,
        UserSession.__table__,
        UserMfaTotp.__table__,
        UserRecoveryCode.__table__,
        MfaRecoveryRequest.__table__,
        MfaRecoveryNotificationOutbox.__table__,
    ):
        table.create(engine, checkfirst=True)

    suffix = uuid.uuid4().hex
    org_id = f"org-{suffix}"
    target_id = f"target-{suffix}"
    requester_id = f"requester-{suffix}"
    approver_id = f"approver-{suffix}"
    recovery_id = f"recovery-{suffix}"
    session_id = f"session-{suffix}"
    now = datetime.now(UTC)
    db = SessionLocal()
    try:
        db.add_all(
            [
                User(
                    id=target_id,
                    org_id=org_id,
                    username=f"target-{suffix}@example.com",
                    email=f"target-{suffix}@example.com",
                    hashed_password="hash",
                    role="viewer",
                    must_change_password=False,
                ),
                UserMfaTotp(
                    id=f"mfa-{suffix}",
                    user_id=target_id,
                    org_id=org_id,
                    encrypted_secret="encrypted",
                    status="active",
                    account_label="target",
                ),
                UserRecoveryCode(
                    user_id=target_id,
                    org_id=org_id,
                    code_hash="hash",
                    generation_batch_id=f"batch-{suffix}",
                ),
                UserSession(
                    id=session_id,
                    user_id=target_id,
                    org_id=org_id,
                    refresh_token_hash=f"refresh-{suffix}",
                    expires_at=now + timedelta(hours=1),
                    revoked=False,
                ),
                MfaRecoveryRequest(
                    id=recovery_id,
                    org_id=org_id,
                    target_user_id=target_id,
                    requested_by_user_id=requester_id,
                    approved_by_user_id=approver_id,
                    status=RECOVERY_STATUS_APPROVED,
                    justification="Lost authenticator and requested controlled recovery",
                    ticket_id=f"OPS-{suffix[:8]}",
                    requested_at=now,
                    expires_at=now + timedelta(hours=1),
                    approved_at=now,
                ),
            ]
        )
        db.commit()
        row = db.get(MfaRecoveryRequest, recovery_id)
        assert row is not None

        def aborting_sender(*, db, **_kwargs):
            try:
                db.execute(text("SELECT * FROM communication_authority_missing_table"))
            except Exception as exc:
                raise EffectKillSwitchRefused("kill_switch_state_unavailable") from exc

        monkeypatch.setattr(recovery, "smtp_send", aborting_sender)
        with pytest.raises(recovery.EmailDeliveryFailed, match="kill_switch_state_unavailable"):
            recovery._execute_recovery(
                db,
                row=row,
                actor_user_id=approver_id,
                actor_username="Approver",
            )

        proof = SessionLocal()
        try:
            mfa = proof.query(UserMfaTotp).filter_by(user_id=target_id).one()
            code = proof.query(UserRecoveryCode).filter_by(user_id=target_id).one()
            user_session = proof.get(UserSession, session_id)
            user = proof.get(User, target_id)
            durable = proof.get(MfaRecoveryRequest, recovery_id)
            outbox = (
                proof.query(MfaRecoveryNotificationOutbox)
                .filter(MfaRecoveryNotificationOutbox.recovery_request_id == recovery_id)
                .one()
            )
            audit = (
                proof.query(AuthAuditLog)
                .filter(
                    AuthAuditLog.user_id == target_id,
                    AuthAuditLog.kind == audit_kinds.MFA_ADMIN_RECOVERED,
                )
                .one()
            )
            assert mfa.status == "disabled"
            assert mfa.disabled_at is not None
            assert code.consumed_at is not None
            assert user_session is not None and user_session.revoked is True
            assert user is not None and user.must_change_password is True
            assert durable is not None and durable.status == RECOVERY_STATUS_EXECUTED
            assert outbox.status == MFA_NOTIFICATION_FAILED
            assert "kill_switch_state_unavailable" in outbox.last_error
            assert '"email_queued"' in audit.payload
        finally:
            proof.close()
    finally:
        db.rollback()
        db.close()
        cleanup = SessionLocal()
        try:
            cleanup.query(AuthAuditLog).filter(AuthAuditLog.user_id == target_id).delete()
            cleanup.query(MfaRecoveryNotificationOutbox).filter(
                MfaRecoveryNotificationOutbox.recovery_request_id == recovery_id
            ).delete()
            cleanup.query(MfaRecoveryRequest).filter(MfaRecoveryRequest.id == recovery_id).delete()
            cleanup.query(UserRecoveryCode).filter(UserRecoveryCode.user_id == target_id).delete()
            cleanup.query(UserMfaTotp).filter(UserMfaTotp.user_id == target_id).delete()
            cleanup.query(UserSession).filter(UserSession.id == session_id).delete()
            cleanup.query(User).filter(User.id == target_id).delete()
            cleanup.commit()
        finally:
            cleanup.close()


@pytest.mark.parametrize("ack_lost_after_commit", [False, True])
def test_mfa_provider_acceptance_commit_failure_and_retry_are_idempotent_on_postgres(
    ack_lost_after_commit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    MfaRecoveryRequest.__table__.create(engine, checkfirst=True)
    MfaRecoveryNotificationOutbox.__table__.create(engine, checkfirst=True)
    suffix = uuid.uuid4().hex
    outbox_id = f"outbox-{suffix}"
    setup = SessionLocal()
    setup.add(
        MfaRecoveryNotificationOutbox(
            id=outbox_id,
            org_id=f"org-{suffix}",
            target_user_id=f"user-{suffix}",
            idempotency_key=outbox_id,
            recipient=f"person-{suffix}@example.com",
            subject="MFA reset",
            text_body="reset body",
            message_id=f"<{outbox_id}@youtab.io>",
            status=recovery.MFA_NOTIFICATION_PENDING,
        )
    )
    setup.commit()
    setup.close()
    sends: list[str] = []
    monkeypatch.setattr(
        recovery,
        "smtp_send",
        lambda **kwargs: sends.append(kwargs["message_id"])
        or SimpleNamespace(message_id=kwargs["message_id"]),
    )

    class FailingAcknowledgementSession:
        def __init__(self) -> None:
            self.inner = SessionLocal()
            self.commits = 0

        def __getattr__(self, name: str):
            return getattr(self.inner, name)

        def commit(self) -> None:
            self.commits += 1
            if self.commits == 2:
                if ack_lost_after_commit:
                    self.inner.commit()
                raise RuntimeError("injected acknowledgement failure")
            self.inner.commit()

    first = True

    def session_factory():
        nonlocal first
        if first:
            first = False
            return FailingAcknowledgementSession()
        return SessionLocal()

    try:
        if ack_lost_after_commit:
            assert (
                recovery.deliver_mfa_recovery_notification(
                    outbox_id, session_factory=session_factory
                )
                == recovery.MFA_NOTIFICATION_SENT
            )
        else:
            with pytest.raises(recovery.RecoveryNotificationIndeterminate):
                recovery.deliver_mfa_recovery_notification(
                    outbox_id, session_factory=session_factory
                )

        assert (
            recovery.deliver_mfa_recovery_notification(outbox_id, session_factory=SessionLocal)
            == recovery.MFA_NOTIFICATION_SENT
        )
        assert sends == [f"<{outbox_id}@youtab.io>"]
        proof = SessionLocal()
        try:
            assert proof.get(MfaRecoveryNotificationOutbox, outbox_id).status == (
                recovery.MFA_NOTIFICATION_SENT
            )
        finally:
            proof.close()
    finally:
        cleanup = SessionLocal()
        cleanup.query(MfaRecoveryNotificationOutbox).filter_by(id=outbox_id).delete()
        cleanup.commit()
        cleanup.close()


def test_mfa_outbox_database_binds_tenant_and_rejects_tampering_or_regression() -> None:
    suffix = uuid.uuid4().hex
    request_id = f"recovery-guard-{suffix}"
    outbox_id = f"outbox-guard-{suffix}"
    org_id = f"org-guard-{suffix}"
    target_id = f"target-guard-{suffix}"
    now = datetime.now(UTC)
    db = SessionLocal()
    try:
        trigger_count = int(
            db.execute(
                text(
                    "SELECT count(*) FROM pg_trigger "
                    "WHERE tgname = 'trg_mfa_recovery_notification_update' "
                    "AND NOT tgisinternal"
                )
            ).scalar_one()
        )
        assert trigger_count == 1
        db.add(
            MfaRecoveryRequest(
                id=request_id,
                org_id=org_id,
                target_user_id=target_id,
                requested_by_user_id=f"requester-{suffix}",
                approved_by_user_id=f"approver-{suffix}",
                status=RECOVERY_STATUS_EXECUTED,
                justification="Adversarial database guard proof",
                ticket_id=f"OPS-{suffix[:8]}",
                requested_at=now,
                expires_at=now + timedelta(hours=1),
                approved_at=now,
                executed_at=now,
            )
        )
        db.commit()

        for mismatch, mismatched_org, mismatched_target in (
            ("org", f"wrong-{org_id}", target_id),
            ("target", org_id, f"wrong-{target_id}"),
        ):
            db.add(
                MfaRecoveryNotificationOutbox(
                    id=f"mismatched-{mismatch}-{suffix}",
                    recovery_request_id=request_id,
                    org_id=mismatched_org,
                    target_user_id=mismatched_target,
                    idempotency_key=f"mismatched-{mismatch}-{suffix}",
                    recipient=f"person-{suffix}@example.com",
                    subject="MFA reset",
                    text_body="reset body",
                    message_id=f"<mismatched-{mismatch}-{suffix}@youtab.io>",
                    status=recovery.MFA_NOTIFICATION_PENDING,
                )
            )
            with pytest.raises(DBAPIError):
                db.commit()
            db.rollback()

        db.add(
            MfaRecoveryNotificationOutbox(
                id=outbox_id,
                recovery_request_id=request_id,
                org_id=org_id,
                target_user_id=target_id,
                idempotency_key=outbox_id,
                recipient=f"person-{suffix}@example.com",
                subject="MFA reset",
                text_body="reset body",
                message_id=f"<{outbox_id}@youtab.io>",
                status=recovery.MFA_NOTIFICATION_PENDING,
            )
        )
        db.commit()

        refused_updates = (
            "recovery_request_id = NULL",
            "org_id = 'attacker-org'",
            "target_user_id = 'attacker-target'",
            "recipient = 'attacker@example.com'",
            "subject = 'tampered subject'",
            "text_body = 'tampered body'",
            "message_id = '<tampered@youtab.io>'",
            "idempotency_key = 'tampered-idempotency'",
            "status = 'sending'",
            "attempt_count = 1",
        )
        for assignment in refused_updates:
            with pytest.raises(DBAPIError):
                db.execute(
                    text(
                        f"UPDATE mfa_recovery_notification_outbox SET {assignment} "
                        "WHERE id = :id"
                    ),
                    {"id": outbox_id},
                )
                db.commit()
            db.rollback()

        db.execute(
            text(
                "UPDATE mfa_recovery_notification_outbox "
                "SET status = 'sending', attempt_count = attempt_count + 1 "
                "WHERE id = :id"
            ),
            {"id": outbox_id},
        )
        db.commit()
        with pytest.raises(DBAPIError):
            db.execute(
                text(
                    "UPDATE mfa_recovery_notification_outbox "
                    "SET status = 'failed', attempt_count = attempt_count + 1 "
                    "WHERE id = :id"
                ),
                {"id": outbox_id},
            )
            db.commit()
        db.rollback()
        with pytest.raises(DBAPIError):
            db.execute(
                text(
                    "UPDATE mfa_recovery_notification_outbox "
                    "SET status = 'pending', attempt_count = 0 WHERE id = :id"
                ),
                {"id": outbox_id},
            )
            db.commit()
        db.rollback()

        db.execute(
            text(
                "UPDATE mfa_recovery_notification_outbox "
                "SET status = 'accepted_commit_unknown', "
                "provider_message_id = :message_id, accepted_at = :accepted_at "
                "WHERE id = :id"
            ),
            {"id": outbox_id, "message_id": f"<{outbox_id}@youtab.io>", "accepted_at": now},
        )
        db.commit()
        with pytest.raises(DBAPIError):
            db.execute(
                text(
                    "UPDATE mfa_recovery_notification_outbox "
                    "SET provider_message_id = 'tampered' WHERE id = :id"
                ),
                {"id": outbox_id},
            )
            db.commit()
        db.rollback()

        db.execute(
            text(
                "UPDATE mfa_recovery_notification_outbox "
                "SET status = 'sent', sent_at = :sent_at WHERE id = :id"
            ),
            {"id": outbox_id, "sent_at": now},
        )
        db.commit()
        with pytest.raises(DBAPIError):
            db.execute(
                text(
                    "UPDATE mfa_recovery_notification_outbox "
                    "SET status = 'failed' WHERE id = :id"
                ),
                {"id": outbox_id},
            )
            db.commit()
        db.rollback()
    finally:
        db.rollback()
        db.query(MfaRecoveryNotificationOutbox).filter_by(id=outbox_id).delete()
        db.query(MfaRecoveryRequest).filter_by(id=request_id).delete()
        db.commit()
        db.close()
