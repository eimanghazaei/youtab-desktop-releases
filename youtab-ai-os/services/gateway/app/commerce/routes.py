"""Superadmin routes for the commercial catalogue (package publish).

Endpoints
---------
``GET  /v1/superadmin/commerce/inventory``
    List every package key with its status and whether a version is published.
    Read-only; ``super_admin`` only.

``POST /v1/superadmin/commerce/publish``
    The "add a package" button: build + publish the entitlement and the
    commercial version from one ``PackagePublishRequest``. Requires
    ``super_admin`` + a fresh step-up grant with scope ``pricing`` (OTP-only).

``GET  /v1/superadmin/commerce/packages/{package_key}/history``
    Every version ever published for a package, newest first. Read-only.

Every publish writes an ``AuthAuditLog`` row (kind ``package_published``) plus
a file-based ``write_audit_log`` entry as a second-line log.

OWASP mapping
-------------
* A01 Broken Access Control — RBAC (``super_admin``) + step-up double-gate.
* A05 Security Misconfiguration — validation at the Pydantic schema edge.
* A09 Logging Failures — every publish is dual-logged.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from app.auth import audit
from app.auth.dependencies import require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_PRICING
from app.core.settings import get_settings
from app.db.commerce_tax_models import CommerceTaxPolicyVersion
from app.db.database import CommerceAdminSessionLocal, SessionLocal
from app.db.user_models import PLATFORM_TENANT_ID
from app.logging.audit import write_audit_log
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import admin_service, catalogue
from .schemas import InventoryItemOut, PackagePublishRequest, PublishResultOut
from .tax_policy import SIMORGH_API_TAX_PRODUCT_ID, TaxPolicyError
from .tax_policy import publish_policy as publish_tax_policy

router = APIRouter(prefix="/v1/superadmin/commerce", tags=["superadmin"])

log = logging.getLogger(__name__)

AUDIT_KIND_PACKAGE_PUBLISHED = "package_published"


class TaxPolicyPublishRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vat_basis_points: int = Field(ge=0, le=10_000)
    reason: str = Field(min_length=3, max_length=255)
    step_up_token: str | None = Field(default=None, exclude=True)


def _tax_out(row: CommerceTaxPolicyVersion) -> dict[str, Any]:
    return {
        "id": row.id,
        "version": row.version,
        "vat_basis_points": row.vat_basis_points,
        "effective_from": row.effective_from,
        "effective_until": row.effective_until,
        "status": row.status,
        "provenance_ref": row.provenance_ref,
    }


def _require_commerce_writer_configured() -> None:
    settings = get_settings()
    if not settings.is_production:
        return
    if not settings.commerce_admin_database_url or not settings.db_commerce_admin_role:
        raise HTTPException(status_code=503, detail="commerce publication is not configured")
    if make_url(settings.commerce_admin_database_url).username != settings.db_commerce_admin_role:
        raise HTTPException(status_code=503, detail="commerce writer identity is misconfigured")


@router.get("/tax-policy")
async def tax_policy_history(_actor=Depends(require_super_admin())) -> list[dict[str, Any]]:
    return _tax_policy_history(admin_service.PRODUCT_ID)


@router.get("/simorgh-tax-policy")
async def simorgh_tax_policy_history(_actor=Depends(require_super_admin())) -> list[dict[str, Any]]:
    return _tax_policy_history(SIMORGH_API_TAX_PRODUCT_ID)


def _tax_policy_history(product_id: str) -> list[dict[str, Any]]:
    db: Session = SessionLocal()
    try:
        rows = db.execute(
            select(CommerceTaxPolicyVersion)
            .where(CommerceTaxPolicyVersion.product_id == product_id)
            .order_by(CommerceTaxPolicyVersion.version.desc())
        ).scalars()
        return [_tax_out(row) for row in rows]
    finally:
        db.close()


@router.post("/tax-policy/publish", dependencies=[Depends(require_step_up(SCOPE_PRICING))])
async def publish_commerce_tax_policy(
    body: TaxPolicyPublishRequest,
    request: Request,
    actor=Depends(require_super_admin()),
) -> dict[str, Any]:
    return _publish_tax_policy(body, request, actor, admin_service.PRODUCT_ID)


@router.post("/simorgh-tax-policy/publish", dependencies=[Depends(require_step_up(SCOPE_PRICING))])
async def publish_simorgh_tax_policy(
    body: TaxPolicyPublishRequest,
    request: Request,
    actor=Depends(require_super_admin()),
) -> dict[str, Any]:
    return _publish_tax_policy(body, request, actor, SIMORGH_API_TAX_PRODUCT_ID)


def _publish_tax_policy(
    body: TaxPolicyPublishRequest, request: Request, actor: dict, product_id: str
) -> dict[str, Any]:
    _require_commerce_writer_configured()
    db: Session = CommerceAdminSessionLocal()
    try:
        try:
            row = publish_tax_policy(
                db,
                product_id=product_id,
                vat_basis_points=body.vat_basis_points,
                actor_user_id=actor["user_id"],
                reason=body.reason,
            )
            ctx = _request_ctx(request)
            audit.record(
                db,
                kind="simorgh_tax_policy_published" if product_id == SIMORGH_API_TAX_PRODUCT_ID else "commerce_tax_policy_published",
                org_id=actor.get("tenant_id") or PLATFORM_TENANT_ID,
                user_id=actor["user_id"],
                actor_user_id=actor["user_id"],
                payload={
                    "version": row.version,
                    "vat_basis_points": row.vat_basis_points,
                    "product_id": product_id,
                    "reason": body.reason,
                },
                ip_address=ctx.get("ip"),
                user_agent=ctx.get("ua"),
                request_id=ctx.get("request_id"),
                commit=False,
                strict=True,
            )
            db.commit()
            db.refresh(row)
            return _tax_out(row)
        except TaxPolicyError as error:
            db.rollback()
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Exception:
            db.rollback()
            raise
    finally:
        db.close()


def _request_ctx(request: Request) -> dict[str, Any]:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


def _now() -> datetime:
    return datetime.now(UTC)


@router.get("/inventory", response_model=list[InventoryItemOut])
async def list_inventory(_actor=Depends(require_super_admin())) -> list[InventoryItemOut]:
    """Every package key this product sells, published or not."""
    db: Session = SessionLocal()
    try:
        now = _now()
        items: list[InventoryItemOut] = []
        for row in catalogue.inventory(db, product_id=admin_service.PRODUCT_ID):
            live = catalogue.published(
                db, product_id=admin_service.PRODUCT_ID, package_key=row.package_key, now=now
            )
            items.append(
                InventoryItemOut(
                    package_key=row.package_key,
                    status=row.status,
                    seat_based=row.seat_based == "true",
                    has_published_version=live is not None,
                    provenance_ref=row.provenance_ref,
                )
            )
        return items
    finally:
        db.close()


@router.get(
    "/packages/{package_key}/history",
    response_model=list[dict[str, Any]],
)
async def package_history(
    package_key: str, _actor=Depends(require_super_admin())
) -> list[dict[str, Any]]:
    """Every version ever published for this package, newest first."""
    db: Session = SessionLocal()
    try:
        # 404 if the key is not in the inventory at all.
        try:
            catalogue.package(db, product_id=admin_service.PRODUCT_ID, package_key=package_key)
        except catalogue.CommerceRefused as error:
            raise HTTPException(
                status_code=404,
                detail={"code": error.code, "message": error.detail},
            ) from error
        return [
            {
                "version": int(row.version),
                "price_version": row.price_version,
                "entitlement_version_id": row.entitlement_version_id,
                "effective_from": (row.effective_from.isoformat() if row.effective_from else None),
                "effective_until": (
                    row.effective_until.isoformat() if row.effective_until else None
                ),
                "published_by": row.published_by,
                "publish_reason": row.publish_reason,
                "config_digest": row.config_digest,
            }
            for row in catalogue.history(
                db, product_id=admin_service.PRODUCT_ID, package_key=package_key
            )
        ]
    finally:
        db.close()


@router.post(
    "/publish",
    response_model=PublishResultOut,
    dependencies=[Depends(require_step_up(SCOPE_PRICING))],
)
async def publish_package(
    body: PackagePublishRequest,
    request: Request,
    actor=Depends(require_super_admin()),
) -> PublishResultOut:
    """Build + publish the entitlement and commercial version for a package.

    Creates the inventory key if missing, then publishes the entitlement the
    config derives and the commercial version that sells it, in one
    transaction. Refusals (bad ratio, "was" price at/below current, offering
    unchanged) surface as ``CommerceRefused`` -> 422.
    """
    ctx = _request_ctx(request)
    # The publish writes the entitlement ledger, which the runtime role cannot
    # INSERT into. The commerce-admin session inherits the runtime role's grants
    # through membership and adds exactly that INSERT (see app/ops/db_acl_policy.py).
    # In production the privileged DSN is REQUIRED — falling back to DATABASE_URL
    # would let a misconfigured deployment publish as whatever identity that DSN
    # names (possibly the superuser), which is fail-open, not fail-closed.
    settings = get_settings()
    if settings.is_production:
        if not settings.commerce_admin_database_url or not settings.db_commerce_admin_role:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "publish_unconfigured",
                    "message": "package publish is not configured on this deployment: "
                    "COMMERCE_ADMIN_DATABASE_URL and DB_COMMERCE_ADMIN_ROLE must both be set",
                },
            )
        # The privileged DSN must connect as exactly the declared role. A DSN
        # naming the superuser (or any other identity) would silently bypass the
        # least-privilege boundary the role exists to enforce.
        if (
            make_url(settings.commerce_admin_database_url).username
            != settings.db_commerce_admin_role
        ):
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "publish_misconfigured",
                    "message": "COMMERCE_ADMIN_DATABASE_URL must connect as the "
                    "DB_COMMERCE_ADMIN_ROLE identity (least-privilege)",
                },
            )
    db: Session = CommerceAdminSessionLocal()
    try:
        try:
            result = admin_service.publish_package(
                db,
                config=body.to_config(),
                product_id=admin_service.PRODUCT_ID,
                actor_user_id=actor["user_id"],
                reason=body.reason,
            )
        except (catalogue.CommerceRefused, ValueError) as error:
            code = getattr(error, "code", "invalid_request")
            detail = getattr(error, "detail", str(error))
            # Audit the refused attempt. Roll back first so the refusal row is
            # the only thing written; both audit writes are best-effort.
            db.rollback()
            try:
                audit.record(
                    db,
                    kind="package_publish_refused",
                    org_id=actor.get("tenant_id") or PLATFORM_TENANT_ID,
                    user_id=actor["user_id"],
                    actor_user_id=actor["user_id"],
                    payload={
                        "package_key": body.package_key,
                        "refusal_code": code,
                        "reason": body.reason,
                    },
                    ip_address=ctx.get("ip"),
                    user_agent=ctx.get("ua"),
                    request_id=ctx.get("request_id"),
                    commit=True,
                )
            except Exception:
                db.rollback()
            try:
                write_audit_log(
                    "package_publish_refused",
                    actor["user_id"],
                    {"package_key": body.package_key, "refusal_code": code},
                )
            except Exception:
                log.exception("commerce file audit write failed for refusal")
            raise HTTPException(
                status_code=422,
                detail={"code": code, "message": detail},
            ) from error
        except IntegrityError as error:
            # A concurrent publish won the version/price allocation for this
            # package. Report a stable conflict rather than a 500.
            db.rollback()
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "publish_conflict",
                    "message": "another publish for this package is in progress; retry",
                },
            ) from error

        actor_username = None
        from app.db.user_models import User

        u = db.query(User).filter(User.id == actor["user_id"]).one_or_none()
        if u is not None:
            actor_username = u.username

        audit.record(
            db,
            kind=AUDIT_KIND_PACKAGE_PUBLISHED,
            org_id=actor.get("tenant_id") or PLATFORM_TENANT_ID,
            user_id=actor["user_id"],
            actor_user_id=actor["user_id"],
            payload={
                "package_key": result.package_key,
                "version": result.version,
                "price_version": result.price_version,
                "entitlement_version_id": result.entitlement_version_id,
                "reason": body.reason,
                "actor_username": actor_username,
            },
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("ua"),
            request_id=ctx.get("request_id"),
            commit=False,
            strict=True,
        )
        db.commit()

        # File audit is a second-line log, best-effort: a failure here must not
        # fail a publish that already committed, or the operator would see a 500
        # for a change that actually landed.
        try:
            write_audit_log(
                AUDIT_KIND_PACKAGE_PUBLISHED,
                actor["user_id"],
                {
                    "package_key": result.package_key,
                    "version": result.version,
                    "price_version": result.price_version,
                    "reason": body.reason,
                    "actor_username": actor_username,
                },
            )
        except Exception:
            log.exception("commerce file audit write failed for package publish")

        return PublishResultOut(
            package_key=result.package_key,
            commercial_version_id=result.version_id,
            version=result.version,
            price_version=result.price_version,
            entitlement_version_id=result.entitlement_version_id,
            effective_from=result.effective_from.isoformat(),
        )
    finally:
        db.close()


__all__ = ["router"]
