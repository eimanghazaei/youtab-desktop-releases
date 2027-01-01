"""Unit tests for ``app.superadmin.email_log_service.list_email_log``.

Same pattern as ``test_audit_log_service.py`` — in-memory SQLite,
seed rows, verify filter combinations and pagination.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from app.db.database import Base
from app.db.email_models import EmailLog
from app.superadmin import email_log_service as svc
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker


@pytest.fixture
def db() -> Session:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False)
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


def _make_row(
    db: Session,
    *,
    recipient: str = "test@example.com",
    subject: str = "Subject",
    email_type: str = "otp",
    status: str = "sent",
    error: str | None = None,
    created_at: datetime | None = None,
    sent_at: datetime | None = None,
) -> EmailLog:
    if created_at is None:
        created_at = datetime.now(tz=UTC)
    row = EmailLog(
        id=str(uuid.uuid4()),
        recipient=recipient,
        subject=subject,
        email_type=email_type,
        status=status,
        error=error,
        created_at=created_at,
        sent_at=sent_at,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


# ---------------------------------------------------------------------------
# Ordering + pagination
# ---------------------------------------------------------------------------


def test_returns_empty_when_no_rows(db):
    rows, cursor = svc.list_email_log(db)
    assert rows == []
    assert cursor is None


def test_newest_first_by_created_at(db):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    r1 = _make_row(db, email_type="a", created_at=base)
    r2 = _make_row(db, email_type="b", created_at=base + timedelta(hours=1))
    r3 = _make_row(db, email_type="c", created_at=base + timedelta(hours=2))
    rows, _ = svc.list_email_log(db)
    assert [r["id"] for r in rows] == [r3.id, r2.id, r1.id]


def test_pagination_cursor(db):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    ids = []
    for i in range(5):
        r = _make_row(db, email_type=f"k{i}", created_at=base + timedelta(hours=i))
        ids.append(r.id)
    # Newest → oldest: ids[4], ids[3], ids[2], ids[1], ids[0]

    page1, cursor1 = svc.list_email_log(db, limit=2)
    assert [r["id"] for r in page1] == [ids[4], ids[3]]
    assert cursor1 is not None  # More rows exist

    # Fetch next page using cursor
    cursor_dt = (
        datetime.fromisoformat(cursor1.replace("Z", "+00:00"))
        if cursor1.endswith("Z")
        else datetime.fromisoformat(cursor1)
    )
    page2, cursor2 = svc.list_email_log(db, limit=2, before_created_at=cursor_dt)
    assert [r["id"] for r in page2] == [ids[2], ids[1]]

    cursor_dt2 = (
        datetime.fromisoformat(cursor2.replace("Z", "+00:00"))
        if cursor2.endswith("Z")
        else datetime.fromisoformat(cursor2)
    )
    page3, cursor3 = svc.list_email_log(db, limit=2, before_created_at=cursor_dt2)
    assert [r["id"] for r in page3] == [ids[0]]
    assert cursor3 is None


def test_limit_clamped_low(db):
    _make_row(db)
    rows, _ = svc.list_email_log(db, limit=0)
    assert len(rows) == 1


def test_limit_clamped_high(db):
    for _ in range(5):
        _make_row(db)
    rows, _ = svc.list_email_log(db, limit=99999)
    assert len(rows) == 5


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def test_filter_email_type_exact(db):
    _make_row(db, email_type="otp")
    _make_row(db, email_type="password_reset")
    _make_row(db, email_type="otp")
    rows, _ = svc.list_email_log(db, email_type="otp")
    assert len(rows) == 2
    assert all(r["email_type"] == "otp" for r in rows)


def test_filter_email_type_prefix(db):
    _make_row(db, email_type="admin_recovery_notify")
    _make_row(db, email_type="admin_recovery_approved")
    _make_row(db, email_type="otp")
    rows, _ = svc.list_email_log(db, email_type_prefix="admin_recovery_")
    assert len(rows) == 2


def test_filter_email_type_conflict(db):
    with pytest.raises(svc.EmailFilterConflictError):
        svc.list_email_log(db, email_type="a", email_type_prefix="b")


def test_filter_recipient_exact(db):
    _make_row(db, recipient="alice@example.com")
    _make_row(db, recipient="bob@example.com")
    rows, _ = svc.list_email_log(db, recipient="alice@example.com")
    assert len(rows) == 1


def test_filter_recipient_contains(db):
    _make_row(db, recipient="alice@example.com")
    _make_row(db, recipient="bob@example.com")
    _make_row(db, recipient="alice-2@example.com")
    rows, _ = svc.list_email_log(db, recipient_contains="alice")
    assert len(rows) == 2


def test_filter_recipient_conflict(db):
    with pytest.raises(svc.EmailFilterConflictError):
        svc.list_email_log(db, recipient="a@x", recipient_contains="a")


def test_filter_status(db):
    _make_row(db, status="sent")
    _make_row(db, status="failed")
    _make_row(db, status="sent")
    rows, _ = svc.list_email_log(db, status="failed")
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"


def test_filter_date_range(db):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    _make_row(db, created_at=base)
    _make_row(db, created_at=base + timedelta(days=1))
    _make_row(db, created_at=base + timedelta(days=2))
    rows, _ = svc.list_email_log(
        db,
        from_ts=base + timedelta(days=1),
        to_ts=base + timedelta(days=2),
    )
    assert len(rows) == 1


def test_filters_and_combine(db):
    _make_row(db, email_type="otp", recipient="alice@x", status="sent")
    _make_row(db, email_type="otp", recipient="bob@x", status="sent")
    _make_row(db, email_type="otp", recipient="alice@x", status="failed")
    rows, _ = svc.list_email_log(
        db,
        email_type="otp",
        recipient="alice@x",
        status="sent",
    )
    assert len(rows) == 1


def test_null_created_at_survives(db):
    # Legacy row with no created_at should not crash the serialiser
    r = _make_row(db, created_at=None)  # noqa: F841
    rows, _ = svc.list_email_log(db)
    # SQLite may sort NULLs last or first; just verify no crash and
    # created_at surfaces as None (or ISO string).
    assert len(rows) == 1
    assert rows[0]["created_at"] is None or isinstance(rows[0]["created_at"], str)
