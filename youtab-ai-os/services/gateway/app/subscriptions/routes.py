"""Subscription purchase routes — checkout (auth) + Mollie webhook (public).

The checkout is authenticated and derives the amount server-side; the webhook
is unauthenticated by necessity (Mollie carries no token) and safe because it
treats its body as a hint, re-fetching the payment state from Mollie's API
before any money moves.
"""

from __future__ import annotations

import logging
import os

from app.agent_call_wallet import mollie_client
from app.agent_call_wallet.routes import unreachable_webhook_reason
from app.auth.dependencies import get_current_user
from app.commerce import catalogue
from app.db.database import SessionLocal
from app.security.effect_kill_switch import EffectKillSwitchRefused
from app.voice.service import _public_base_url
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from . import service
from .schemas import CheckoutRequest, CheckoutResponse

router = APIRouter(prefix="/v1/subscriptions", tags=["subscriptions"])

log = logging.getLogger(__name__)

WEBHOOK_PATH = "/v1/subscriptions/webhook/mollie"

# Webhook outcomes that should make Mollie retry rather than give up: the row
# may simply not be visible yet (a redelivery of a just-committed payment).
_RETRYABLE = {"subscription_not_found"}


def _redirect_url() -> str:
    """Where the customer returns after paying. Operator config, never request data."""
    configured = os.getenv("SUBSCRIPTION_REDIRECT_URL", "").strip()
    if configured:
        if unreachable_webhook_reason(configured) is None:
            return configured
        log.error("ignoring unsafe SUBSCRIPTION_REDIRECT_URL=%r", configured)
    return f"{_public_base_url()}/web-os/"


@router.post("/checkout", response_model=CheckoutResponse)
async def checkout(
    req: CheckoutRequest,
    user: dict = Depends(get_current_user),
) -> CheckoutResponse:
    """Start a purchase. No money moves here — only the webhook grants."""
    if not mollie_client.is_configured():
        raise HTTPException(
            status_code=503,
            detail={
                "code": "psp_unconfigured",
                "message": "Payments are not enabled on this deployment.",
            },
        )

    base = _public_base_url()
    webhook_url = f"{base}{WEBHOOK_PATH}"
    reason = unreachable_webhook_reason(webhook_url)
    if reason is not None:
        log.error("refusing subscription checkout: %s (PUBLIC_BASE_URL=%r)", reason, base)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "psp_unconfigured",
                "message": "Payments are not enabled on this deployment.",
            },
        )

    db: Session = SessionLocal()
    try:
        try:
            subscription, payment = await service.start_checkout(
                db,
                product_id=service.PRODUCT_ID,
                package_key=req.package_key,
                quote_digest=req.quote_digest,
                billing_interval=req.billing_interval,
                currency=req.currency,
                channel=req.channel,
                org_id=user["tenant_id"],
                user_id=user["user_id"],
                customer_name=user["username"] or user["user_id"],
                redirect_url=_redirect_url(),
                webhook_url=webhook_url,
            )
        except service.CheckoutRefused as error:
            raise HTTPException(
                status_code=422,
                detail={"code": error.code, "message": error.detail},
            ) from error
        except catalogue.CommerceRefused as error:
            raise HTTPException(
                status_code=404,
                detail={"code": error.code, "message": error.detail},
            ) from error
        except EffectKillSwitchRefused as error:
            log.warning("subscription checkout blocked by payment effect gate: %s", error.reason)
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "payment_effect_disabled",
                    "message": "Payments are temporarily unavailable.",
                },
            ) from error
        except mollie_client.MollieError as error:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "psp_error",
                    "message": "the payment provider could not start this purchase.",
                },
            ) from error

        if not payment.checkout_url:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "psp_error",
                    "message": "the payment provider returned no checkout URL.",
                },
            )
        return CheckoutResponse(
            subscription_id=subscription.id,
            checkout_url=payment.checkout_url,
        )
    finally:
        db.close()


@router.post("/cancel")
async def cancel(user: dict = Depends(get_current_user)) -> dict:
    """Cancel without refund: the package stays until ``current_period_end``."""
    db: Session = SessionLocal()
    try:
        row = service.cancel_subscription(
            db, org_id=user["tenant_id"], product_id=service.PRODUCT_ID
        )
        if row is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "no_active_subscription",
                    "message": "no active paid subscription to cancel.",
                },
            )
        return {
            "canceled": True,
            "current_period_end": row.current_period_end.isoformat()
            if row.current_period_end
            else None,
        }
    finally:
        db.close()


@router.post("/webhook/mollie")
async def mollie_webhook(request: Request) -> Response:
    """Mollie notification. Body is a hint; the API is the truth."""
    try:
        form = await request.form()
    except Exception:
        log.exception("subscription mollie webhook body could not be parsed")
        return Response(status_code=503)

    payment_id = str(form.get("id") or "").strip()
    if not payment_id:
        return Response(status_code=400)

    db: Session = SessionLocal()
    try:
        try:
            outcome = await service.handle_webhook(db, payment_id=payment_id)
        except mollie_client.MollieConfigurationError:
            log.error("subscription webhook received but MOLLIE_API_KEY is unset")
            return Response(status_code=503)
        except mollie_client.MollieError as exc:
            log.warning("subscription webhook verification failed: %s", exc)
            return Response(status_code=503)

        if outcome in _RETRYABLE:
            return Response(status_code=503)
        if outcome not in {"granted", "already_verified", "not_paid"}:
            log.warning("subscription webhook outcome=%s payment=%s", outcome, payment_id[:8])
        return Response(status_code=200)
    finally:
        db.close()


__all__ = ["router"]
