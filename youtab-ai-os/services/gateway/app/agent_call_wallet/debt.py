"""Debt notices — what happens when a call outruns its credit.

A call cannot be cut off mid-sentence the moment credit runs out, so a
long conversation can spend money the tenant had not paid for. That
money is already gone to the carrier. This module turns the overrun
into something the owner can act on: a durable record carrying
everything an invoice needs, captured at the moment it happened.

Why snapshots instead of joins
------------------------------
The user's email and the call's row can both change after the fact. An
invoice has to state who the customer was and what the call was **when
the debt was incurred**. So the notice stores JSON copies rather than
foreign keys, and stays correct even if the user is renamed, the email
changed, or the call row amended months later.

Why the email is behind a flag
------------------------------
``AGENT_CALL_DEBT_INVOICE_EMAIL`` gates actual sending, default off.
The notice is always written; the email is a side effect that reaches a
real customer's inbox from a code path that has never run in
production. That switch should be flipped deliberately, once, by a
human who has read one of these notices and agrees with its contents.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import UTC, datetime
from typing import Any

from app.db.agent_call_wallet_models import AgentCallDebtNotice
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


def _email_enabled() -> bool:
    return (os.getenv("AGENT_CALL_DEBT_INVOICE_EMAIL") or "").lower() in {
        "1",
        "true",
        "yes",
    }


def _user_snapshot(db: Session, user_id: str | None, org_id: str) -> dict[str, Any]:
    """Everything an invoice needs about the customer, as of now."""
    snap: dict[str, Any] = {"org_id": org_id, "user_id": user_id}
    if not user_id:
        return snap
    try:
        from app.db.user_models import User

        user = db.get(User, user_id)
        if user is not None:
            snap.update(
                {
                    "username": user.username,
                    "full_name": user.full_name,
                    "email": user.email,
                    "role": user.role,
                    "active": user.active,
                }
            )
    except Exception as exc:
        log.warning("user snapshot failed for %s: %s", user_id, exc)
    return snap


def _call_snapshot(db: Session, call_id: str | None) -> dict[str, Any]:
    """The call as billed: numbers, duration, and when it ran."""
    snap: dict[str, Any] = {"call_id": call_id}
    if not call_id:
        return snap
    try:
        from app.db.voice_models import VoiceCall

        call = db.get(VoiceCall, call_id)
        if call is not None:
            snap.update(
                {
                    "from_number": call.from_number,
                    "to_number": call.to_number,
                    "duration_seconds": call.duration_seconds,
                    "status": call.status,
                    "language": call.language,
                    "provider": call.provider,
                    "external_call_sid": call.external_call_sid,
                    "started_at": call.started_at.isoformat() if call.started_at else None,
                    "answered_at": (call.answered_at.isoformat() if call.answered_at else None),
                    "ended_at": call.ended_at.isoformat() if call.ended_at else None,
                }
            )
    except Exception as exc:
        log.warning("call snapshot failed for %s: %s", call_id, exc)
    return snap


def raise_debt_notice(
    db: Session,
    *,
    org_id: str,
    user_id: str | None,
    call_id: str,
    charged_cents: int,
    balance_after_cents: int,
) -> AgentCallDebtNotice | None:
    """Record an overrun for the owner. Idempotent per ``call_id``.

    Called from inside :func:`charge_for_call` after the charge has
    committed, so a failure here can never roll back a settled charge.
    """
    existing = db.query(AgentCallDebtNotice).filter(AgentCallDebtNotice.call_id == call_id).first()
    if existing is not None:
        return None

    notice = AgentCallDebtNotice(
        id=f"acd_{uuid.uuid4().hex}",
        org_id=org_id,
        user_id=user_id,
        call_id=call_id,
        user_snapshot=_user_snapshot(db, user_id, org_id),
        call_snapshot=_call_snapshot(db, call_id),
        debt_cents=-balance_after_cents if balance_after_cents < 0 else 0,
        balance_after_cents=balance_after_cents,
        charged_cents=charged_cents,
    )
    db.add(notice)
    try:
        db.commit()
    except IntegrityError:
        # Concurrent duplicate; the other writer's notice stands.
        db.rollback()
        return None

    log.warning(
        "AGENT CALL DEBT: org=%s user=%s call=%s charged=%d balance=%d",
        org_id,
        user_id,
        call_id,
        charged_cents,
        balance_after_cents,
    )
    if notice.debt_cents > 0 and _email_enabled():
        send_invoice_for(db, notice_id=notice.id)
    return notice


def _invoice_html(notice: AgentCallDebtNotice) -> str:
    """Plain, factual invoice body. No marketing, no blame."""
    user = notice.user_snapshot or {}
    call = notice.call_snapshot or {}
    name = user.get("full_name") or user.get("username") or "there"
    minutes = round((call.get("duration_seconds") or 0) / 60, 1)
    owed = f"{notice.debt_cents / 100:.2f}"
    return (
        f"<p>Hi {name},</p>"
        f"<p>Your recent Agent Call ran longer than the calling time on your "
        f"account, so the balance is now negative.</p>"
        f"<table cellpadding='6' style='border-collapse:collapse;font-size:14px'>"
        f"<tr><td><b>Called</b></td><td>{call.get('to_number') or '—'}</td></tr>"
        f"<tr><td><b>Duration</b></td><td>{minutes} minutes</td></tr>"
        f"<tr><td><b>When</b></td><td>{call.get('started_at') or '—'}</td></tr>"
        f"<tr><td><b>Amount due</b></td><td>EUR {owed}</td></tr>"
        f"</table>"
        f"<p>Please top up your Agent Call balance to settle this and to make "
        f"further calls.</p>"
        f"<p>— Youtab</p>"
    )


def send_invoice_for(db: Session, *, notice_id: str) -> bool:
    """Email the customer their outstanding amount. Idempotent.

    Returns True when an email was sent. Never raises: a failed send
    must leave the notice standing so the owner can retry or chase it
    manually.
    """
    notice = db.get(AgentCallDebtNotice, notice_id)
    if notice is None or notice.invoice_email_sent:
        return False

    email = (notice.user_snapshot or {}).get("email")
    if not email:
        notice.invoice_email_error = "no email on the user snapshot"
        db.commit()
        log.warning("debt notice %s has no email address", notice_id)
        return False

    try:
        from app.email.service import send_email

        send_email(
            to=email,
            subject="Your Youtab Agent Call balance is negative",
            html_body=_invoice_html(notice),
            email_type="agent_call_debt_invoice",
        )
    except Exception as exc:
        notice.invoice_email_error = f"{type(exc).__name__}: {exc}"[:500]
        db.commit()
        log.error("debt invoice email failed for %s: %s", notice_id, exc)
        return False

    notice.invoice_email_sent = True
    notice.invoice_email_sent_at = datetime.now(UTC)
    notice.invoice_email_error = None
    db.commit()
    return True


def list_notices(
    db: Session, *, unresolved_only: bool = True, limit: int = 100
) -> list[dict[str, Any]]:
    """The owner's queue of unpaid overruns."""
    limit = max(1, min(int(limit), 500))
    q = db.query(AgentCallDebtNotice)
    if unresolved_only:
        q = q.filter(AgentCallDebtNotice.resolved.is_(False))
    rows = q.order_by(AgentCallDebtNotice.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "org_id": r.org_id,
            "user_id": r.user_id,
            "call_id": r.call_id,
            "user": r.user_snapshot,
            "call": r.call_snapshot,
            "debt_cents": r.debt_cents,
            "charged_cents": r.charged_cents,
            "balance_after_cents": r.balance_after_cents,
            "currency": r.currency,
            "invoice_email_sent": r.invoice_email_sent,
            "invoice_email_sent_at": (
                r.invoice_email_sent_at.isoformat() if r.invoice_email_sent_at else None
            ),
            "invoice_email_error": r.invoice_email_error,
            "resolved": r.resolved,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
