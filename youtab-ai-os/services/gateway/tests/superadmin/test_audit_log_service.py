"""Unit tests for ``app.superadmin.audit_log_service.list_audit_log``.

The service is a thin query builder over ``auth_audit_log``. These
tests seed rows into an in-memory SQLite database and verify:

* Newest-first ordering (``id DESC``).
* Cursor pagination with ``before_id``.
* Filter combinations (kind, kind_prefix, actor_user_id, user_id,
  org_id, from_ts, to_ts).
* Limit clamping ([1, 200]).
* Malformed JSON payload → ``{"_raw": "..."}`` not a 500.
* Filter conflict → ``FilterConflictError``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from app.db.database import Base
from app.db.user_models import AuthAuditLog, User  # noqa: F401 — register FKs
from app.superadmin import audit_log_service as svc
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db() -> Session:
    """Fresh SQLite in-memory DB per test — every filter combination
    runs against a scratch schema, no cross-test pollution."""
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
    kind: str,
    org_id: str = "org_1",
    user_id: str | None = None,
    actor_user_id: str | None = None,
    payload: dict | str | None = None,
    ip_address: str | None = None,
    occurred_at: datetime | None = None,
) -> AuthAuditLog:
    """Seed one audit row. Returns the row so callers can inspect the id."""
    if occurred_at is None:
        occurred_at = datetime.now(tz=UTC)
    payload_txt: str | None
    if payload is None:
        payload_txt = None
    elif isinstance(payload, str):
        # Allow callers to inject deliberately malformed JSON.
        payload_txt = payload
    else:
        payload_txt = json.dumps(payload)
    row = AuthAuditLog(
        org_id=org_id,
        user_id=user_id,
        kind=kind,
        payload=payload_txt,
        ip_address=ip_address,
        actor_user_id=actor_user_id,
        occurred_at=occurred_at,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


# ---------------------------------------------------------------------------
# Ordering + pagination
# ---------------------------------------------------------------------------


def test_returns_empty_when_no_rows(db):
    rows, cursor = svc.list_audit_log(db)
    assert rows == []
    assert cursor is None


def test_newest_first_ordering(db):
    r1 = _make_row(db, kind="a")
    r2 = _make_row(db, kind="b")
    r3 = _make_row(db, kind="c")

    rows, cursor = svc.list_audit_log(db)
    # id ordering — most recent (highest id) first
    assert [r["id"] for r in rows] == [r3.id, r2.id, r1.id]
    # No cursor since the page didn't fill limit=50.
    assert cursor is None


def test_pagination_cursor(db):
    ids = [_make_row(db, kind=f"k{i}").id for i in range(5)]

    # limit=2 → first page is the 2 newest
    page1, cursor1 = svc.list_audit_log(db, limit=2)
    assert [r["id"] for r in page1] == [ids[4], ids[3]]
    assert cursor1 == ids[3]  # cursor is the LAST id in page

    # Fetch next page with before_id=cursor1
    page2, cursor2 = svc.list_audit_log(db, limit=2, before_id=cursor1)
    assert [r["id"] for r in page2] == [ids[2], ids[1]]
    assert cursor2 == ids[1]

    # Final page — returns 1 row (the tail), no next cursor
    page3, cursor3 = svc.list_audit_log(db, limit=2, before_id=cursor2)
    assert [r["id"] for r in page3] == [ids[0]]
    assert cursor3 is None


def test_limit_clamped_low(db):
    _make_row(db, kind="a")
    rows, _ = svc.list_audit_log(db, limit=0)
    # limit=0 clamped to 1
    assert len(rows) == 1


def test_limit_clamped_high(db):
    for i in range(5):
        _make_row(db, kind=f"k{i}")
    rows, _ = svc.list_audit_log(db, limit=99999)
    # Would-be huge limit clamped to MAX_LIMIT — we only seeded 5, so
    # we still get 5 back, but no error.
    assert len(rows) == 5


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def test_filter_kind_exact(db):
    _make_row(db, kind="pricing_updated")
    _make_row(db, kind="login_success")
    _make_row(db, kind="pricing_updated")
    rows, _ = svc.list_audit_log(db, kind="pricing_updated")
    assert len(rows) == 2
    assert all(r["kind"] == "pricing_updated" for r in rows)


def test_filter_kind_prefix(db):
    _make_row(db, kind="ip_allowlist_added")
    _make_row(db, kind="ip_allowlist_disabled")
    _make_row(db, kind="pricing_updated")
    rows, _ = svc.list_audit_log(db, kind_prefix="ip_allowlist_")
    assert len(rows) == 2
    assert all(r["kind"].startswith("ip_allowlist_") for r in rows)


def test_filter_kind_and_kind_prefix_conflict(db):
    with pytest.raises(svc.FilterConflictError):
        svc.list_audit_log(db, kind="a", kind_prefix="b")


def test_filter_actor_user_id(db):
    _make_row(db, kind="a", actor_user_id="alice")
    _make_row(db, kind="a", actor_user_id="bob")
    _make_row(db, kind="a", actor_user_id="alice")
    rows, _ = svc.list_audit_log(db, actor_user_id="alice")
    assert len(rows) == 2
    assert all(r["actor_user_id"] == "alice" for r in rows)


def test_filter_user_id(db):
    _make_row(db, kind="a", user_id="target1")
    _make_row(db, kind="a", user_id="target2")
    rows, _ = svc.list_audit_log(db, user_id="target1")
    assert len(rows) == 1
    assert rows[0]["user_id"] == "target1"


def test_filter_org_id(db):
    _make_row(db, kind="a", org_id="org_a")
    _make_row(db, kind="a", org_id="org_b")
    rows, _ = svc.list_audit_log(db, org_id="org_a")
    assert len(rows) == 1
    assert rows[0]["org_id"] == "org_a"


def test_filter_date_range(db):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    _make_row(db, kind="a", occurred_at=base)
    _make_row(db, kind="a", occurred_at=base + timedelta(days=1))
    _make_row(db, kind="a", occurred_at=base + timedelta(days=2))

    # Half-open range [base+1, base+2) → only the middle row
    rows, _ = svc.list_audit_log(
        db,
        from_ts=base + timedelta(days=1),
        to_ts=base + timedelta(days=2),
    )
    assert len(rows) == 1


def test_filters_and_combine(db):
    _make_row(db, kind="pricing_updated", actor_user_id="alice", org_id="org_a")
    _make_row(db, kind="pricing_updated", actor_user_id="bob", org_id="org_a")
    _make_row(db, kind="login_success", actor_user_id="alice", org_id="org_a")

    rows, _ = svc.list_audit_log(
        db,
        kind="pricing_updated",
        actor_user_id="alice",
        org_id="org_a",
    )
    assert len(rows) == 1


# ---------------------------------------------------------------------------
# Payload deserialisation
# ---------------------------------------------------------------------------


def test_payload_valid_json_decoded(db):
    _make_row(db, kind="a", payload={"who": "alice", "n": 3})
    rows, _ = svc.list_audit_log(db)
    assert rows[0]["payload"] == {"who": "alice", "n": 3}


def test_payload_null_returns_none(db):
    _make_row(db, kind="a", payload=None)
    rows, _ = svc.list_audit_log(db)
    assert rows[0]["payload"] is None


def test_payload_malformed_json_wrapped(db):
    _make_row(db, kind="a", payload="not{json,at,all")  # deliberately broken
    rows, _ = svc.list_audit_log(db)
    # Instead of crashing, we surface {"_raw": "..."} so the operator
    # can still see the row and diagnose.
    assert rows[0]["payload"] == {"_raw": "not{json,at,all"}


def test_payload_non_dict_json_wrapped(db):
    # A caller wrote a JSON list instead of a dict — surface it under _raw
    # rather than passing a non-dict to the Pydantic schema (which expects
    # dict|None) and 500ing.
    _make_row(db, kind="a", payload="[1, 2, 3]")
    rows, _ = svc.list_audit_log(db)
    assert rows[0]["payload"] == {"_raw": [1, 2, 3]}
