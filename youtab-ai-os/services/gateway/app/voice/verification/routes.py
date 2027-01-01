"""Phase 5.C — auto-routing verification routes + matrix read endpoints.

Prefix ``/v1/verification``. Endpoints:

* ``POST /auto/start`` — pick the best channel for a recipient and issue
  an OTP. Body: ``{recipient, country_code?, locale?}``. The router
  consults the matrix + tenant prefs and tries candidates in order
  until one succeeds.
* ``POST /auto/check`` — submit the code; the route looks up the row
  the previous start created (by recipient + verification id) and
  dispatches to the right channel.
* ``GET  /capabilities`` — read the matrix (super_admin only —
  exposes provider economics).
* ``GET  /insights`` — recent health events grouped by provider.
* ``GET  /tenants/{org_id}/preferences`` — read tenant prefs.

The classic per-channel endpoints from 5.A (``/v1/voice/verified-numbers``)
and 5.B (``/v1/email/verified``) stay unchanged for callers that want
explicit channel control. Auto routing is opt-in via the new path.
"""

from __future__ import annotations

import time

from app.auth.dependencies import (
    ROLE_OPERATOR,
    ROLE_SUPER_ADMIN,
    ROLE_TENANT_ADMIN,
    require_any_role,
)
from app.db.database import SessionLocal
from app.db.routing_models import (
    CountryChannelCapability,
    ProviderHealthEvent,
    TenantChannelPreference,
)
from app.security.effect_kill_switch import bind_communication_effect_session
from app.voice.verification import ChannelConfigError, ChannelError
from app.voice.verification import router as routing
from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/verification", tags=["verification-auto"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class AutoStartRequest(BaseModel):
    recipient: str = Field(min_length=4, max_length=320)
    # phone E.164 or email; the router infers recipient_kind from the
    # registered channel's recipient_kind matching.
    country_code: str | None = Field(default=None, max_length=16)
    locale: str | None = Field(default=None, max_length=8)


class AutoCheckRequest(BaseModel):
    recipient: str = Field(min_length=4, max_length=320)
    code: str = Field(min_length=4, max_length=12)
    request_sid: str | None = Field(default=None, max_length=255)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------


def _writer_dep():
    return require_any_role(ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN, ROLE_OPERATOR)


def _super_admin_dep():
    return require_any_role(ROLE_SUPER_ADMIN)


def _tenant_admin_dep():
    return require_any_role(ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _infer_kind(recipient: str) -> str:
    """Quick heuristic — phone if starts with '+', else email."""
    return "phone_e164" if recipient.startswith("+") else "email"


def _infer_country_from_phone(phone: str) -> str | None:
    """Late-bound import to keep route module clean."""
    if not phone or not phone.startswith("+"):
        return None
    try:
        from app.voice.jurisdictions import country_from_e164

        return country_from_e164(phone)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Auto-start / auto-check
# ---------------------------------------------------------------------------


@router.post("/auto/start")
async def auto_start(req: AutoStartRequest, actor=Depends(_writer_dep())) -> dict:
    db: Session = SessionLocal()
    try:
        recipient_kind = _infer_kind(req.recipient)
        country = (
            req.country_code
            or _infer_country_from_phone(req.recipient)
            or routing.DEFAULT_COUNTRY_TOKEN
        )
        candidates = routing.pick_chain(
            db,
            country_code=country,
            recipient_kind=recipient_kind,
            org_id=actor["tenant_id"],
        )
        if not candidates:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "no_channel_available",
                    "message": f"No usable channel for country={country} kind={recipient_kind}",
                },
            )

        last_error = None
        for cand in candidates:
            t0 = time.monotonic()
            try:
                with bind_communication_effect_session(db):
                    result = cand.channel.start(
                        recipient=req.recipient,
                        locale=req.locale,
                        country_code=country if country != routing.DEFAULT_COUNTRY_TOKEN else None,
                    )
            except ChannelConfigError as exc:
                routing.record_outcome(
                    db,
                    provider=cand.provider,
                    channel=cand.channel.name,
                    country_code=country,
                    kind="auth_error",
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    error_code=exc.code,
                    org_id=actor["tenant_id"],
                )
                last_error = ("auth_error", exc.code, exc.message)
                continue
            except ChannelError as exc:
                kind = "rate_limited" if exc.code.startswith("too_many") else "failure"
                routing.record_outcome(
                    db,
                    provider=cand.provider,
                    channel=cand.channel.name,
                    country_code=country,
                    kind=kind,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    error_code=exc.code,
                    org_id=actor["tenant_id"],
                )
                last_error = (kind, exc.code, exc.message)
                continue

            routing.record_outcome(
                db,
                provider=cand.provider,
                channel=cand.channel.name,
                country_code=country,
                kind="success",
                latency_ms=int((time.monotonic() - t0) * 1000),
                org_id=actor["tenant_id"],
            )
            return {
                "request_sid": result.request_sid,
                "recipient": req.recipient,
                "country_code": country,
                "channel": cand.channel.name,
                "provider": result.provider,
                "status": result.status,
                "expires_in_seconds": result.expires_in_seconds,
                "candidates_tried": [
                    {"channel": c.channel.name, "provider": c.provider, "score": round(c.score, 3)}
                    for c in candidates[: candidates.index(cand) + 1]
                ],
            }

        # No candidate succeeded.
        code, ec, msg = last_error or ("failure", "all_candidates_failed", "")
        raise HTTPException(
            status_code=502,
            detail={
                "code": "all_candidates_failed",
                "last_error_code": ec,
                "last_error_message": msg,
                "candidates_tried": [
                    {"channel": c.channel.name, "provider": c.provider, "score": round(c.score, 3)}
                    for c in candidates
                ],
            },
        )
    finally:
        db.close()


@router.post("/auto/check")
async def auto_check(
    req: AutoCheckRequest,
    actor=Depends(_writer_dep()),  # noqa: ARG001 — RBAC only
) -> dict:
    """Submit a code. The route fans out across registered channels of
    the matching ``recipient_kind`` and lets the first non-failing
    channel decide. Channels that don't know the recipient simply
    return ``valid=False``; we surface the first ``valid=True`` or
    a 400 if none matched.
    """
    db: Session = SessionLocal()
    try:
        kind = _infer_kind(req.recipient)
        # Walk all registered channels matching the kind.
        from app.voice.verification import list_channels

        any_match = False
        for ch in list_channels():
            if getattr(ch, "recipient_kind", None) != kind:
                continue
            any_match = True
            try:
                with bind_communication_effect_session(db):
                    result = ch.check(
                        recipient=req.recipient,
                        code=req.code,
                        request_sid=req.request_sid,
                    )
            except ChannelError:
                continue
            if result.valid:
                return {
                    "recipient": req.recipient,
                    "channel": ch.name,
                    "provider": result.provider,
                    "status": result.status,
                    "valid": True,
                }

        if not any_match:
            raise HTTPException(
                status_code=400,
                detail={"code": "no_channel_for_kind", "kind": kind},
            )
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_code", "message": "No channel approved the code."},
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Admin reads (super_admin only — these surface provider economics)
# ---------------------------------------------------------------------------


@router.get("/capabilities")
async def list_capabilities(
    country_code: str | None = Query(default=None, max_length=16),
    actor=Depends(_super_admin_dep()),  # noqa: ARG001
) -> list[dict]:
    db: Session = SessionLocal()
    try:
        q = db.query(CountryChannelCapability)
        if country_code:
            q = q.filter(CountryChannelCapability.country_code == country_code.upper())
        rows = q.order_by(
            CountryChannelCapability.country_code,
            CountryChannelCapability.channel,
        ).all()
        return [
            {
                "country_code": r.country_code,
                "channel": r.channel,
                "provider": r.provider,
                "delivery_reliability": r.delivery_reliability,
                "avg_latency_seconds": r.avg_latency_seconds,
                "cost_micros_usd": r.cost_micros_usd,
                "carrier_filtering": r.carrier_filtering,
                "whatsapp_adoption_score": r.whatsapp_adoption_score,
                "provider_health_score": r.provider_health_score,
                "is_self_managed": r.is_self_managed,
                "enabled": r.enabled,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in rows
        ]
    finally:
        db.close()


@router.get("/insights")
async def insights(
    minutes: int = Query(default=60, ge=1, le=10080),
    actor=Depends(_super_admin_dep()),  # noqa: ARG001
) -> dict:
    """Summarise health events in the last ``minutes`` (default 1h)."""
    from datetime import datetime, timedelta, timezone

    db: Session = SessionLocal()
    try:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        rows = db.query(ProviderHealthEvent).filter(ProviderHealthEvent.occurred_at >= cutoff).all()
        by_provider: dict[str, dict] = {}
        for ev in rows:
            key = f"{ev.channel}/{ev.provider}"
            bucket = by_provider.setdefault(
                key,
                {
                    "channel": ev.channel,
                    "provider": ev.provider,
                    "success": 0,
                    "failure": 0,
                    "timeout": 0,
                    "auth_error": 0,
                    "rate_limited": 0,
                    "latency_ms_sum": 0,
                    "latency_n": 0,
                },
            )
            bucket[ev.kind] = bucket.get(ev.kind, 0) + 1
            if ev.latency_ms is not None:
                bucket["latency_ms_sum"] += ev.latency_ms
                bucket["latency_n"] += 1
        out = []
        for key, b in by_provider.items():
            total = b["success"] + b["failure"] + b["timeout"] + b["auth_error"] + b["rate_limited"]
            avg_latency = (b["latency_ms_sum"] / b["latency_n"]) if b["latency_n"] else None
            out.append(
                {
                    "channel": b["channel"],
                    "provider": b["provider"],
                    "events_total": total,
                    "success": b["success"],
                    "failure": b["failure"],
                    "timeout": b["timeout"],
                    "auth_error": b["auth_error"],
                    "rate_limited": b["rate_limited"],
                    "success_rate": (b["success"] / total) if total else None,
                    "avg_latency_ms": avg_latency,
                }
            )
        out.sort(key=lambda r: -r["events_total"])
        return {"window_minutes": minutes, "providers": out}
    finally:
        db.close()


@router.get("/tenants/{org_id}/preferences")
async def get_tenant_prefs(
    org_id: str = Path(...),
    actor=Depends(_tenant_admin_dep()),
) -> list[dict]:
    # Tenant admins can only see their own; super admin sees any.
    if actor["role"] != ROLE_SUPER_ADMIN and actor["tenant_id"] != org_id:
        raise HTTPException(status_code=403, detail="forbidden")
    db: Session = SessionLocal()
    try:
        rows = (
            db.query(TenantChannelPreference).filter(TenantChannelPreference.org_id == org_id).all()
        )
        return [
            {
                "country_code": r.country_code,
                "recipient_kind": r.recipient_kind,
                "channel_chain": r.channel_chain,
                "forbidden_channels": r.forbidden_channels,
                "forbidden_providers": r.forbidden_providers,
                "notes": r.notes,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in rows
        ]
    finally:
        db.close()
