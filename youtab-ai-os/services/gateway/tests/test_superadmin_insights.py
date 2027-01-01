from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.db.billing_models import Invoice
from app.db.database import Base
from app.db.subscription_models import Subscription
from app.db.user_models import AuthAuditLog, User, UserSession
from app.superadmin import insights_routes
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def session_factory(monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(
        engine,
        tables=[
            User.__table__,
            UserSession.__table__,
            AuthAuditLog.__table__,
            Invoice.__table__,
            Subscription.__table__,
        ],
    )
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(insights_routes, "SessionLocal", factory)
    try:
        yield factory
    finally:
        engine.dispose()


def _user(user_id: str, created: datetime, last_login: datetime | None) -> User:
    return User(
        id=user_id,
        org_id="platform",
        username=user_id,
        hashed_password="x",
        role="viewer",
        active=True,
        locked=False,
        failed_login_count=0,
        mfa_enabled=user_id == "u1",
        webauthn_policy="webauthn_optional",
        created_at=created,
        updated_at=created,
        password_changed_at=created,
        email_verified=True,
        last_login_at=last_login,
    )


@pytest.mark.asyncio
async def test_analytics_and_cohorts_derive_from_verified_user_events(session_factory):
    now = datetime.now(UTC)
    with session_factory() as db:
        db.add_all(
            [
                _user("u1", now - timedelta(days=40), now - timedelta(days=1)),
                _user("u2", now - timedelta(days=3), None),
                AuthAuditLog(
                    org_id="platform", user_id="u1", kind="login_success", occurred_at=now
                ),
            ]
        )
        db.commit()
    analytics = await insights_routes.analytics(days=60, _actor={})
    assert analytics["total_users"] == 2
    assert analytics["active_users_30d"] == 1
    assert sum(row["logins"] for row in analytics["series"]) == 1
    cohorts = await insights_routes.cohorts(months=3, _actor={})
    assert sum(row["size"] for row in cohorts["cohorts"]) == 2
    assert sum(row["retained_d30"] for row in cohorts["cohorts"]) == 1


@pytest.mark.asyncio
async def test_commerce_uses_only_paid_invoices_and_verified_subscriptions(session_factory):
    now = datetime.now(UTC)
    with session_factory() as db:
        db.add_all(
            [
                Invoice(
                    id="paid",
                    org_id="o",
                    product_id="p",
                    plan_id="x",
                    status="paid",
                    total=1200,
                    paid_at=now,
                ),
                Invoice(
                    id="draft", org_id="o", product_id="p", plan_id="x", status="draft", total=9900
                ),
                Subscription(
                    id="verified",
                    org_id="o",
                    product_id="p",
                    plan_id="x",
                    active=True,
                    payment_verified_at=now,
                    current_period_end=now + timedelta(days=5),
                    cancel_at_period_end=False,
                    billing_interval="monthly",
                    currency="EUR",
                ),
                Subscription(
                    id="unpaid",
                    org_id="o2",
                    product_id="p",
                    plan_id="x",
                    active=True,
                    payment_verified_at=None,
                    cancel_at_period_end=False,
                    billing_interval="monthly",
                    currency="EUR",
                ),
            ]
        )
        db.commit()
    report = await insights_routes.commerce(_actor={})
    assert report["paid_invoice_revenue_cents"] == 1200
    assert report["paid_invoices"] == 1
    assert report["verified_active_subscriptions"] == 1


@pytest.mark.asyncio
async def test_security_counts_active_not_expired_sessions(session_factory):
    now = datetime.now(UTC)
    with session_factory() as db:
        db.add(_user("u1", now, now))
        db.add_all(
            [
                UserSession(
                    id="active",
                    user_id="u1",
                    org_id="platform",
                    refresh_token_hash="a",
                    issued_at=now,
                    expires_at=now + timedelta(days=1),
                    revoked=False,
                ),
                UserSession(
                    id="expired",
                    user_id="u1",
                    org_id="platform",
                    refresh_token_hash="b",
                    issued_at=now,
                    expires_at=now - timedelta(days=1),
                    revoked=False,
                ),
            ]
        )
        db.commit()
    report = await insights_routes.security(_actor={})
    assert report["users"] == 1
    assert report["mfa_enabled_users"] == 1
    assert report["active_sessions"] == 1


@pytest.mark.asyncio
async def test_cognitive_telemetry_cannot_open_a_fleet_wide_session(monkeypatch):
    """The public request module must have no maintenance-session escape hatch."""

    assert not hasattr(insights_routes, "MemoryMaintenanceSessionLocal")
    monkeypatch.setattr(
        insights_routes,
        "SessionLocal",
        lambda: pytest.fail("cognitive telemetry must not query through the HTTP process"),
    )

    with pytest.raises(HTTPException) as exc_info:
        await insights_routes.cognitive(_actor={})

    assert exc_info.value.status_code == 503
    assert "maintenance control plane" in str(exc_info.value.detail)
