import hashlib
import logging
import os
import secrets
from contextlib import suppress
from datetime import datetime, timedelta
from email.message import EmailMessage
from uuid import uuid4

from app.db.billing_models import Invoice
from app.db.database import SessionLocal
from app.db.email_models import EmailLog, OTPCode
from app.email.templates import invoice_template, otp_template
from app.security.communication_provider_mutations import (
    CommunicationProviderIndeterminateError,
    smtp_profile_is_configured,
    smtp_send_message,
)
from app.security.effect_kill_switch import (
    EffectKillSwitchRefused,
    communication_effect_permit,
)
from fastapi import HTTPException
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

# The transport boundary owns SMTP destination and credential resolution.
# This module retains only the inert sender address used to build the message.
EMAIL_FROM = os.getenv("EMAIL_FROM") or "direct@youtab.nl"
OTP_TTL_MINUTES = 10
MAX_OTP_ATTEMPTS = 5

# Per-recipient send limits. ``POST /v1/email/otp/request`` is unauthenticated
# by necessity (you cannot hold a session before you have verified an address),
# so without a cap keyed on the RECIPIENT anyone could point it at a victim's
# inbox and flood it — burning our SMTP sender reputation along with it. The
# per-IP limiter is not a substitute: behind the production reverse proxy every
# caller shares one bucket, and an attacker can rotate IPs anyway.
#
# Counting is done against the ``otp_codes`` rows themselves, so the limit is
# shared across gateway replicas instead of living in one process's memory.
OTP_MIN_INTERVAL_SECONDS = 60
OTP_MAX_PER_HOUR = 5


def hash_code(code: str):
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def create_log(
    recipient: str,
    subject: str,
    email_type: str,
    *,
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()
    log = EmailLog(
        id=str(uuid4()),
        recipient=recipient,
        subject=subject,
        email_type=email_type,
        status="queued",
        created_at=datetime.utcnow(),
    )
    session.add(log)
    if owns_session:
        session.commit()
        session.refresh(log)
        session.close()
    else:
        session.flush()
    return log.id


def update_log(
    log_id: str,
    status: str,
    error: str | None = None,
    *,
    db: Session | None = None,
) -> None:
    owns_session = db is None
    session = db or SessionLocal()
    try:
        log = session.query(EmailLog).filter(EmailLog.id == log_id).first()
        if log:
            log.status = status
            log.error = error
            if status == "sent":
                log.sent_at = datetime.utcnow()
        if owns_session:
            session.commit()
    finally:
        if owns_session:
            session.close()


def _persist_log_outcome(
    log_id: str,
    status: str,
    error: str | None,
    *,
    db: Session | None,
) -> bool:
    """Persist and release a caller-owned authority transaction.

    Accepted SMTP delivery is provider truth even if telemetry persistence
    fails.  Returning failure after acceptance invites duplicate mail retries,
    so callers receive success with ``log_persisted=False`` instead.
    """
    try:
        update_log(log_id, status, error, db=db)
        if db is not None:
            db.commit()
        return True
    except Exception as exc:
        log.error(
            "email log outcome persistence failed log_id=%s status=%s: %s",
            log_id,
            status,
            exc.__class__.__name__,
        )
        if db is not None:
            with suppress(Exception):
                db.rollback()
        return False


def send_email(
    to: str,
    subject: str,
    html_body: str,
    email_type: str = "general",
    from_addr: str | None = None,
    attachments: list[tuple[str, bytes, str]] | None = None,
    db: Session | None = None,
):
    """Send one HTML email.

    ``from_addr`` overrides the platform sender for this message only, and
    defaults to it. Billing documents go out as the billing address the invoice
    itself prints, so a customer replying to an invoice reaches the people who
    can answer it — a reply about an invoice landing on the login-code sender
    is a reply nobody reads.
    """
    log_id = create_log(to, subject, email_type, db=db)

    if not smtp_profile_is_configured("legacy"):
        _persist_log_outcome(log_id, "skipped", "smtp_not_configured", db=db)
        return {"sent": False, "status": "smtp_not_configured", "log_id": log_id}

    provider_accepted = False
    try:
        msg = EmailMessage()
        msg["From"] = from_addr or EMAIL_FROM
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content("This email requires an HTML capable client.")
        msg.add_alternative(html_body, subtype="html")

        for filename, content, mimetype in attachments or []:
            maintype, _, subtype = mimetype.partition("/")
            msg.add_attachment(
                content,
                maintype=maintype or "application",
                subtype=subtype or "octet-stream",
                filename=filename,
            )

        log_persisted = True
        with communication_effect_permit(db) as authority:
            smtp_send_message(
                authority,
                msg,
                "legacy",
            )
            provider_accepted = True

            # With a caller-owned session this is the same transaction that
            # holds FOR SHARE. Persisting here releases the lock before any
            # other connection is requested, so a size-one pool cannot wedge.
            if db is not None:
                log_persisted = _persist_log_outcome(log_id, "sent", None, db=db)

        if db is None:
            log_persisted = _persist_log_outcome(log_id, "sent", None, db=None)
        return {"sent": True, "log_id": log_id, "log_persisted": log_persisted}

    except CommunicationProviderIndeterminateError as exc:
        _persist_log_outcome(log_id, "indeterminate", exc.code, db=db)
        raise HTTPException(
            status_code=503,
            detail="email_delivery_indeterminate_do_not_retry",
        ) from exc
    except EffectKillSwitchRefused as exc:
        _persist_log_outcome(log_id, "failed", exc.reason, db=db)
        raise
    except Exception as exc:
        if provider_accepted:
            # SMTP acceptance is irreversible provider truth. A connection
            # teardown or authority-session cleanup error after that point must
            # not invite a duplicate retry.
            log_persisted = _persist_log_outcome(log_id, "sent", None, db=db)
            return {
                "sent": True,
                "log_id": log_id,
                "log_persisted": log_persisted,
                "cleanup_error": exc.__class__.__name__,
            }
        _persist_log_outcome(log_id, "failed", str(exc), db=db)
        raise HTTPException(status_code=500, detail="email_delivery_failed") from exc


def send_voicemail_email(
    to: str,
    subject: str,
    html_body: str,
    pdf_bytes: bytes,
    *,
    db: Session | None = None,
):
    """Send a voicemail transcript email with a PDF attachment."""
    return send_email(
        to=to,
        subject=subject,
        html_body=html_body,
        email_type="voicemail",
        attachments=[("voicemail.pdf", pdf_bytes, "application/pdf")],
        db=db,
    )


def _otp_send_allowed(db, email: str) -> bool:
    """False when this address has already been sent too many codes.

    Two limits, both keyed on the recipient: a minimum gap between codes
    (stops rapid-fire resends) and an hourly ceiling (stops a slow drip).
    """
    now = datetime.utcnow()

    recent = (
        db.query(OTPCode)
        .filter(
            OTPCode.email == email,
            OTPCode.created_at > now - timedelta(seconds=OTP_MIN_INTERVAL_SECONDS),
        )
        .first()
    )
    if recent is not None:
        return False

    sent_last_hour = (
        db.query(OTPCode)
        .filter(
            OTPCode.email == email,
            OTPCode.created_at > now - timedelta(hours=1),
        )
        .count()
    )
    return sent_last_hour < OTP_MAX_PER_HOUR


def request_otp(email: str, purpose: str):
    db = SessionLocal()

    # Over the cap: do not mint a code and do not send. The caller gets the
    # SAME generic body as a successful request — a distinct error here would
    # tell an anonymous prober which addresses are being targeted, and the
    # response already reveals nothing about whether the address exists.
    if not _otp_send_allowed(db, email):
        db.close()
        return {
            "ok": True,
            "message": "verification_code_sent_if_email_is_valid",
        }

    code = str(secrets.randbelow(900000) + 100000)
    otp = OTPCode(
        id=str(uuid4()),
        email=email,
        code_hash=hash_code(code),
        purpose=purpose,
        attempts=0,
        expires_at=datetime.utcnow() + timedelta(minutes=OTP_TTL_MINUTES),
        used=False,
        created_at=datetime.utcnow(),
    )

    db.add(otp)
    db.commit()
    try:
        send_email(
            to=email,
            subject="Your Youtab verification code",
            html_body=otp_template(code, purpose),
            email_type="otp",
            db=db,
        )
    finally:
        db.close()

    return {"ok": True, "message": "verification_code_sent_if_email_is_valid"}


def verify_otp(email: str, code: str, purpose: str):
    db = SessionLocal()

    otp = (
        db.query(OTPCode)
        .filter(OTPCode.email == email, OTPCode.purpose == purpose, OTPCode.used == False)
        .order_by(OTPCode.created_at.desc())
        .first()
    )

    if not otp:
        db.close()
        raise HTTPException(status_code=400, detail="invalid_or_expired_code")

    if datetime.utcnow() > otp.expires_at:
        db.close()
        raise HTTPException(status_code=400, detail="invalid_or_expired_code")

    if otp.attempts >= MAX_OTP_ATTEMPTS:
        db.close()
        raise HTTPException(status_code=429, detail="too_many_attempts")

    otp.attempts += 1

    if otp.code_hash != hash_code(code):
        db.commit()
        db.close()
        raise HTTPException(status_code=400, detail="invalid_or_expired_code")

    otp.used = True
    db.commit()
    db.close()

    return {"verified": True}


def send_invoice_email(to: str, invoice_id: str):
    db = SessionLocal()

    invoice = db.query(Invoice).filter(Invoice.id == invoice_id).first()

    if not invoice:
        db.close()
        raise HTTPException(status_code=404, detail="invoice_not_found")

    html = invoice_template(invoice)
    try:
        return send_email(
            to=to,
            subject=f"Youtab Invoice {invoice_id}",
            html_body=html,
            email_type="invoice",
            db=db,
        )
    finally:
        db.close()


def list_email_logs():
    db = SessionLocal()

    logs = db.query(EmailLog).order_by(EmailLog.created_at.desc()).all()

    result = [
        {
            "id": x.id,
            "recipient": x.recipient,
            "subject": x.subject,
            "email_type": x.email_type,
            "status": x.status,
            "error": x.error,
            "created_at": x.created_at.isoformat() if x.created_at else None,
            "sent_at": x.sent_at.isoformat() if x.sent_at else None,
        }
        for x in logs
    ]

    db.close()
    return result
