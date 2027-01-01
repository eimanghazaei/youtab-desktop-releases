"""Database and runtime-backed Owner analytics; no sample or inferred provider data."""

from __future__ import annotations

import asyncio
import os
import sys
import shutil
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import unquote, urlparse

from app.auth.dependencies import require_super_admin
from app.core.settings import get_settings
from app.db.billing_models import Invoice
from app.db.database import SessionLocal
from app.db.subscription_models import Subscription
from app.db.user_models import AuthAuditLog, User, UserSession
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import Integer, func, select, text

router = APIRouter(prefix="/v1/superadmin/insights", tags=["superadmin"])


def _redis_command(*parts: str) -> bytes:
    encoded = [part.encode("utf-8") for part in parts]
    return b"*" + str(len(encoded)).encode() + b"\r\n" + b"".join(
        b"$" + str(len(part)).encode() + b"\r\n" + part + b"\r\n" for part in encoded
    )


async def _redis_ping(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname:
        raise ValueError("unsupported redis URL")
    reader, writer = await asyncio.open_connection(
        parsed.hostname,
        parsed.port or 6379,
        ssl=parsed.scheme == "rediss",
    )
    try:
        if parsed.password:
            auth = ("AUTH", unquote(parsed.username), unquote(parsed.password)) if parsed.username else ("AUTH", unquote(parsed.password))
            writer.write(_redis_command(*auth))
            await writer.drain()
            if not (await reader.readline()).startswith(b"+OK"):
                raise ConnectionError("redis authentication failed")
        writer.write(_redis_command("PING"))
        await writer.drain()
        if not (await reader.readline()).startswith(b"+PONG"):
            raise ConnectionError("redis ping failed")
    finally:
        writer.close()
        await writer.wait_closed()


@router.get("/analytics")
async def analytics(days: int = Query(default=30, ge=1, le=365), _actor=Depends(require_super_admin())):
    db = SessionLocal()
    try:
        now = datetime.now(UTC)
        start = now - timedelta(days=days - 1)
        signups = dict(
            db.execute(
                select(func.date(User.created_at), func.count())
                .where(User.created_at >= start)
                .group_by(func.date(User.created_at))
            ).all()
        )
        logins = dict(
            db.execute(
                select(func.date(AuthAuditLog.occurred_at), func.count())
                .where(AuthAuditLog.occurred_at >= start, AuthAuditLog.kind == "login_success")
                .group_by(func.date(AuthAuditLog.occurred_at))
            ).all()
        )
        series = []
        for offset in range(days):
            day = (start + timedelta(days=offset)).date().isoformat()
            series.append({"date": day, "signups": int(signups.get(day, 0)), "logins": int(logins.get(day, 0))})
        active_30d = db.scalar(
            select(func.count()).select_from(User).where(User.last_login_at >= now - timedelta(days=30))
        )
        total = db.scalar(select(func.count()).select_from(User))
        return {
            "generated_at": now,
            "days": days,
            "total_users": int(total or 0),
            "active_users_30d": int(active_30d or 0),
            "series": series,
            "sources": ["users.created_at", "users.last_login_at", "auth_audit_log.login_success"],
        }
    finally:
        db.close()


@router.get("/cohorts")
async def cohorts(months: int = Query(default=12, ge=1, le=24), _actor=Depends(require_super_admin())):
    db = SessionLocal()
    try:
        now = datetime.now(UTC)
        start = (now - timedelta(days=months * 31)).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        users = db.execute(select(User.created_at, User.last_login_at).where(User.created_at >= start)).all()
        buckets: dict[str, dict[str, int]] = {}
        for created_at, last_login_at in users:
            key = created_at.strftime("%Y-%m")
            row = buckets.setdefault(key, {"size": 0, "d7": 0, "d30": 0, "d90": 0})
            row["size"] += 1
            if last_login_at:
                age = (last_login_at - created_at).total_seconds() / 86400
                for threshold in (7, 30, 90):
                    if age >= threshold:
                        row[f"d{threshold}"] += 1
        return {
            "generated_at": now,
            "cohorts": [
                {
                    "cohort": key,
                    "size": row["size"],
                    "retained_d7": row["d7"],
                    "retained_d30": row["d30"],
                    "retained_d90": row["d90"],
                }
                for key, row in sorted(buckets.items(), reverse=True)
            ],
            "definition": "retained means a verified successful last login at least N days after signup",
        }
    finally:
        db.close()


@router.get("/commerce")
async def commerce(_actor=Depends(require_super_admin())):
    db = SessionLocal()
    try:
        now = datetime.now(UTC)
        paid = db.execute(
            select(func.coalesce(func.sum(Invoice.total), 0), func.count())
            .where(Invoice.status == "paid", Invoice.paid_at.is_not(None))
        ).one()
        active = db.scalar(
            select(func.count()).select_from(Subscription).where(
                Subscription.active.is_(True),
                Subscription.payment_verified_at.is_not(None),
                (Subscription.current_period_end.is_(None) | (Subscription.current_period_end > now)),
            )
        )
        canceling = db.scalar(
            select(func.count()).select_from(Subscription).where(
                Subscription.active.is_(True), Subscription.cancel_at_period_end.is_(True)
            )
        )
        plans = db.execute(
            select(Subscription.package_key, func.count())
            .where(Subscription.active.is_(True), Subscription.payment_verified_at.is_not(None))
            .group_by(Subscription.package_key)
        ).all()
        return {
            "generated_at": now,
            "currency": "EUR",
            "paid_invoice_revenue_cents": int(paid[0]),
            "paid_invoices": int(paid[1]),
            "verified_active_subscriptions": int(active or 0),
            "cancel_at_period_end": int(canceling or 0),
            "subscriptions_by_package": [
                {"package_key": key or "unassigned", "subscriptions": int(count)} for key, count in plans
            ],
            "limitations": ["LTV and ARPU require a customer-attributed recurring revenue history"],
        }
    finally:
        db.close()


@router.get("/security")
async def security(_actor=Depends(require_super_admin())):
    db = SessionLocal()
    try:
        now = datetime.now(UTC)
        totals = db.execute(
            select(
                func.count(),
                func.sum(func.cast(User.locked, Integer)),
                func.sum(func.cast(User.mfa_enabled, Integer)),
            )
        ).one()
        active_sessions = db.scalar(
            select(func.count()).select_from(UserSession).where(
                UserSession.revoked.is_(False), UserSession.expires_at > now
            )
        )
        failures_24h = db.scalar(
            select(func.count()).select_from(AuthAuditLog).where(
                AuthAuditLog.kind == "login_failure", AuthAuditLog.occurred_at >= now - timedelta(days=1)
            )
        )
        policies = db.execute(select(User.webauthn_policy, func.count()).group_by(User.webauthn_policy)).all()
        return {
            "generated_at": now,
            "users": int(totals[0] or 0),
            "locked_users": int(totals[1] or 0),
            "mfa_enabled_users": int(totals[2] or 0),
            "active_sessions": int(active_sessions or 0),
            "login_failures_24h": int(failures_24h or 0),
            "webauthn_policy_counts": {str(policy): int(count) for policy, count in policies},
        }
    finally:
        db.close()


@router.get("/infrastructure")
async def infrastructure(_actor=Depends(require_super_admin())) -> dict[str, Any]:
    db_started = time.perf_counter()
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        database = {"status": "ok", "latency_ms": round((time.perf_counter() - db_started) * 1000, 2)}
    except Exception:
        database = {"status": "error", "latency_ms": None}
    finally:
        db.close()
    redis_started = time.perf_counter()
    redis_status: dict[str, Any]
    try:
        await asyncio.wait_for(_redis_ping(get_settings().redis_url), timeout=1.5)
        redis_status = {"status": "ok", "latency_ms": round((time.perf_counter() - redis_started) * 1000, 2)}
    except Exception:
        redis_status = {"status": "error", "latency_ms": None}
    disk = shutil.disk_usage("/")
    # Windows has no POSIX load average or getrusage. Leave unsupported metrics
    # empty so an optional dashboard measurement cannot disable Brain ingress.
    load = [round(value, 2) for value in os.getloadavg()] if hasattr(os, "getloadavg") else [None] * 3
    peak_kib = None
    if os.name == "posix":
        import resource

        peak_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            peak_kib //= 1024  # Darwin reports bytes, Linux reports KiB.
    return {
        "generated_at": datetime.now(UTC),
        "postgres": database,
        "redis": redis_status,
        "host": {
            "load_1m": load[0],
            "load_5m": load[1],
            "load_15m": load[2],
            "disk_total_bytes": disk.total,
            "disk_used_bytes": disk.used,
            "disk_free_bytes": disk.free,
            "process_max_rss_kib": peak_kib,
        },
    }


@router.get("/cognitive")
async def cognitive(_actor=Depends(require_super_admin())) -> dict[str, Any]:
    # Fleet-wide Memory telemetry requires a separately authenticated control
    # plane. Until that channel exists, fail closed instead of importing the
    # maintenance session into the public request process or returning partial
    # principal-scoped numbers under a fleet-wide label.
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="cognitive telemetry is available only through the maintenance control plane",
    )


__all__ = ["router"]
