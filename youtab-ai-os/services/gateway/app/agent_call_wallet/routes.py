"""Agent Call wallet endpoints.

Two audiences, two vocabularies, deliberately separated at the route
layer rather than by a flag on one endpoint:

* ``/v1/agent-call/wallet/*`` — the customer. Speaks **minutes**. The
  only place money appears is the top-up dialog, and there it is a
  quoted conversion ("€10 buys N minutes"), never a balance.
* ``/v1/superadmin/agent-call/*`` — the owner. Speaks money, sets the
  tariff, and sees who is in debt.

Keeping them apart means a customer endpoint cannot accidentally grow a
cents field, and the split is visible in the URL during review.

The Mollie webhook is unauthenticated by necessity — Mollie carries no
token — and safe because it treats its body as a hint: it takes the
payment id, asks Mollie's API what that payment's real status is over an
authenticated connection, and only then moves money.
"""

from __future__ import annotations

import ipaddress
import logging
import os
from typing import Any

from app.agent_call_wallet import debt, invoices, mollie_client, service
from app.agent_call_wallet.tariff import (
    TariffNotConfigured,
    active_tariff,
    cents_to_minutes,
    stage_tariff,
)
from app.auth import audit
from app.auth.dependencies import get_current_user, require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_PRICING
from app.db.database import SessionLocal
from app.db.user_models import PLATFORM_TENANT_ID
from app.logging.audit import write_audit_log
from app.security.effect_kill_switch import EffectKillSwitchRefused
from app.security.payment_effect_gate import payment_effect_permit
from app.voice.service import _public_base_url
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


def _issue_document(sender, transaction_id: str, what: str) -> None:
    """Send a billing document, and never let it break the payment.

    Every caller is the Mollie webhook. A non-2xx there makes Mollie redeliver
    the whole notification, and the money movement that just committed is worth
    more than the document: an invoice nobody received is recoverable from the
    ledger by hand, a top-up credited twice or not at all is not. So this
    swallows, logs, and returns — the same bargain `charge_for_call` strikes in
    the Twilio callback, for the same reason.

    A separate session, because the webhook's own session has just committed
    money and must not be rolled back by a template error.
    """
    database: Session = SessionLocal()
    try:
        sender(database, transaction_id=transaction_id)
    except Exception as exc:
        log.error("%s failed for transaction %s: %s", what, transaction_id, exc)
    finally:
        database.close()


router = APIRouter(prefix="/v1/agent-call/wallet", tags=["agent-call-wallet"])
owner_router = APIRouter(prefix="/v1/superadmin/agent-call", tags=["superadmin", "agent-call"])


def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def unreachable_webhook_reason(url: str) -> str | None:
    """Why Mollie could never POST to ``url``, or None if it could.

    ``PUBLIC_BASE_URL`` defaults to ``http://localhost:8000`` for local
    development (:func:`app.voice.service._public_base_url`), and a
    deployment that never set it produces a webhook URL pointing at the
    container's own loopback. Mollie rejects that at ``create_payment``
    with a 422 whose body we deliberately do not surface, so the
    customer sees "the payment provider could not start this top-up"
    and the operator has nothing to go on.

    Checked before the money call rather than after, because the failure
    is in our configuration and is the same for every customer.
    """
    lowered = url.lower()
    if lowered.startswith("http://"):
        return "the webhook URL is not HTTPS"
    if not lowered.startswith("https://"):
        return "the webhook URL has no scheme"
    authority = lowered.removeprefix("https://").split("/", 1)[0]
    # `[::1]:8000` — the port is split off after the bracket, or an IPv6
    # literal loses everything past its first colon and reads as "[".
    if authority.startswith("["):
        host = authority.partition("]")[0].removeprefix("[")
    else:
        host = authority.split(":", 1)[0]
    if host in {"localhost", "127.0.0.1", "::1", ""} or host.endswith(".local"):
        return f"the webhook URL points at {host!r}, which Mollie cannot reach"
    # Reject private / loopback / link-local / reserved / multicast IP literals
    # too: a misconfigured PUBLIC_BASE_URL must not make Mollie call into a
    # private network (A10 SSRF). Hostnames pass through — only IPs are checked.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
        return f"the webhook URL points at {host!r}, a non-public address"
    return None


#: Hosts a paying customer may be returned to. Closed set, not a suffix match
#: on "youtab": `youtab.io.evil.com` ends with neither of these and
#: `notyoutab.io` matches a naive `endswith("youtab.io")`.
ALLOWED_REDIRECT_HOSTS = frozenset({"youtab.io", "www.youtab.io", "api.youtab.io"})

#: Where a customer goes after paying when the operator set nothing. The
#: Web-OS Agent Call panel — the same value `.env.example` documents.
DEFAULT_TOPUP_REDIRECT_URL = "https://youtab.io/web-os/?app=call"


class UnsafeRedirect(ValueError):  # noqa: N818 - a refused redirect, not a fault type
    """The configured return URL is not somewhere we may send a customer."""


def validated_redirect_url(raw: str) -> str:
    """Check the post-payment return URL, or refuse it.

    This value is operator config, but it is written into a Mollie payload
    and Mollie sends the customer's browser there, so it is an
    attacker-reachable redirect target the moment anyone can influence the
    environment — a leaked deploy variable, a bad merge, a copied stanza.
    Treated as untrusted input rather than as settings.

    Refusals, and the attack each one closes:

    ``http://``        the customer's session cookie would ride a cleartext
                       hop after a payment.
    ``//evil.com``     scheme-relative; a browser reads it as a full URL on
                       the current scheme, so it leaves our origin entirely
                       while looking like a path.
    ``user@host``      a userinfo component. `https://youtab.io@evil.com/`
                       reads as our domain to a human and resolves to
                       `evil.com`; this is the classic open-redirect
                       phishing shape, and it is why the host is compared
                       after the `@`, not before.
    ``\\`` in the      some parsers treat a backslash as a separator, so
    authority          `https://youtab.io\\@evil.com` splits differently in
                       the browser than in a naive check here.
    unknown host       anything outside :data:`ALLOWED_REDIRECT_HOSTS`.

    Returns the URL unchanged when it passes; raises otherwise. Never
    "sanitises" — a redirect target that needed rewriting to be safe is one
    nobody reviewed.
    """
    url = (raw or "").strip()
    if not url:
        raise UnsafeRedirect("the redirect URL is empty")
    if url.startswith("//"):
        raise UnsafeRedirect("scheme-relative URLs leave our origin; use a full https:// URL")
    if not url.lower().startswith("https://"):
        raise UnsafeRedirect("the redirect URL must be https://")

    authority = url[len("https://") :].split("/", 1)[0]
    # Split the fragment/query off the authority too: `https://a.com?x=@b.com`
    # has no path separator before the `@`.
    authority = authority.split("?", 1)[0].split("#", 1)[0]
    # Backslash first: it is checked BEFORE anything interprets the authority,
    # because a backslash is what makes "where the authority ends" disagree
    # between a browser and this function. Deciding that after splitting would
    # mean reasoning about a string we have already parsed wrongly.
    if "\\" in authority:
        raise UnsafeRedirect("the redirect URL authority contains a backslash")
    if "@" in authority:
        raise UnsafeRedirect(
            "the redirect URL carries a userinfo component; "
            "https://youtab.io@evil.com resolves to evil.com"
        )

    host = authority.split(":", 1)[0].lower().rstrip(".")
    if host not in ALLOWED_REDIRECT_HOSTS:
        raise UnsafeRedirect(
            f"{host!r} is not one of our own hosts {sorted(ALLOWED_REDIRECT_HOSTS)}"
        )
    return url


def topup_redirect_url() -> str:
    """Where Mollie returns the customer, validated.

    The fallback used to be ``f"{base}/v1/agent-call/wallet"`` — an
    authenticated API route. A customer who had just paid was redirected
    to a JSON auth error, which is the worst possible moment to show one:
    the money is gone and the page says nothing about credit. The fallback
    is now the Web-OS panel.

    A configured value that fails validation raises rather than silently
    falling back, because silently ignoring the operator's redirect and
    sending customers somewhere else is its own surprise.
    """
    configured = (os.getenv("AGENT_CALL_TOPUP_REDIRECT_URL") or "").strip()
    return validated_redirect_url(configured or DEFAULT_TOPUP_REDIRECT_URL)


# ---------------------------------------------------------------------------
# Customer — minutes only
# ---------------------------------------------------------------------------


class TopupRequest(BaseModel):
    amount_cents: int = Field(
        ..., description="Top-up amount in cents; bounded by the owner's tariff."
    )


@router.get("")
@router.get("/")
async def my_minutes(user=Depends(get_current_user), database: Session = Depends(db)) -> dict:
    payload = service.wallet_view(database, user["tenant_id"], user["user_id"])
    payload["topup_available"] = mollie_client.is_configured()
    return payload


@router.get("/history")
async def my_history(
    limit: int = 25,
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict:
    return {
        "items": service.list_transactions(
            database,
            user["tenant_id"],
            user_id=user["user_id"],
            limit=limit,
            money=False,
        )
    }


@router.post("/topup")
async def topup(
    req: TopupRequest,
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict:
    """Start a top-up. No money moves here — only the Mollie webhook credits."""
    if not mollie_client.is_configured():
        raise HTTPException(
            status_code=503,
            detail={
                "detail": "Payments are not enabled on this deployment.",
                "type_slug": "agent-call/wallet/psp-unconfigured",
            },
        )

    t = active_tariff(database)
    if req.amount_cents < t.min_topup_cents or req.amount_cents > t.max_topup_cents:
        raise HTTPException(
            status_code=400,
            detail={
                "detail": "That amount is outside the allowed range.",
                "type_slug": "agent-call/wallet/amount-out-of-range",
                "min_topup_cents": t.min_topup_cents,
                "max_topup_cents": t.max_topup_cents,
            },
        )

    # Before Mollie is asked for anything, and before a ledger row exists.
    #
    # Per customer, because that is the identity this route actually has. The
    # global limiter keys on the peer address, which behind the production
    # proxy is the proxy, so every caller shares one bucket — an abusive
    # account is not isolated by it and spends the same allowance paying
    # customers draw on.
    #
    # 429 with Retry-After, not 400: nothing about the request was wrong, and
    # the customer needs to know it will work later.
    starts = service.recent_topup_starts(
        database, org_id=user["tenant_id"], user_id=user["user_id"]
    )
    if starts >= service.MAX_TOPUP_STARTS_PER_HOUR:
        log.warning(
            "top-up refused: %s in %s has started %d top-ups in the last hour",
            user["user_id"],
            user["tenant_id"],
            starts,
        )
        raise HTTPException(
            status_code=429,
            detail={
                "detail": "Too many top-ups started. Please try again later.",
                "type_slug": "agent-call/wallet/too-many-topups",
            },
            headers={"Retry-After": str(int(service.TOPUP_START_WINDOW.total_seconds()))},
        )

    # Before the pending row, not after: a top-up that cannot possibly be
    # confirmed should leave no ledger trace at all.
    base = _public_base_url()
    webhook_url = f"{base}/v1/agent-call/wallet/webhook/mollie"
    reason = unreachable_webhook_reason(webhook_url)
    if reason is not None:
        log.error(
            "refusing top-up: %s (PUBLIC_BASE_URL=%r). Mollie would take the "
            "customer's money and have nowhere to confirm it.",
            reason,
            base,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "detail": "Payments are not enabled on this deployment.",
                "type_slug": "agent-call/wallet/psp-unconfigured",
            },
        )

    # Resolved before the ledger row for the same reason the webhook URL is:
    # a top-up whose customer cannot be returned anywhere should leave no
    # trace, and this must fail before Mollie is asked for money rather than
    # after the customer has paid.
    try:
        redirect_url = topup_redirect_url()
    except UnsafeRedirect as exc:
        log.error(
            "refusing top-up: AGENT_CALL_TOPUP_REDIRECT_URL is not a safe return " "target (%s)",
            exc,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "detail": "Payments are not enabled on this deployment.",
                "type_slug": "agent-call/wallet/psp-unconfigured",
            },
        ) from exc

    tenant_id = user["tenant_id"]
    # Refuse armed, missing or unreadable authority before minting a ledger
    # row. This is only a resource preflight; the permit immediately around
    # Mollie below rechecks authority and closes the check/use race.
    try:
        with payment_effect_permit(database):
            pass
    except EffectKillSwitchRefused as exc:
        log.warning("topup preflight blocked by payment effect gate for org %s", tenant_id)
        raise HTTPException(
            status_code=503,
            detail={
                "detail": "Payments are temporarily unavailable.",
                "type_slug": "agent-call/wallet/effect-disabled",
            },
        ) from exc

    tx = service.create_pending_topup(
        database,
        org_id=tenant_id,
        # Subscripted, not `.get`. Money paid in has to name who paid it —
        # an unattributed top-up is credit sitting in a wallet nobody owns,
        # which is the shared balance this change removed. The two reads
        # above this line already subscript the same key, so a session that
        # could reach here without one never reached the balance either.
        user_id=user["user_id"],
        gross_cents=req.amount_cents,
    )
    minutes = cents_to_minutes(tx.amount_cents, t)

    provider_started = False
    try:
        # The pending row is already durable. The authoritative permit—not the
        # cached HTTP shield—holds a shared authority lock across exactly this
        # bounded provider mutation, so Owner arm cannot race externalization.
        with payment_effect_permit(database) as authority:
            provider_started = True
            payment = await mollie_client.create_payment(
                amount_cents=req.amount_cents,
                # No minute count. This string outlives the payment — it lands on
                # the customer's bank statement and in Mollie's records — while the
                # tariff it was derived from does not: the Owner can change the
                # per-minute price at any time, and `AgentCallPricing` keeps the
                # history precisely because that happens. A statement line reading
                # "7 minutes" against a balance that now buys five is a promise the
                # product never made, printed somewhere neither of us can correct.
                #
                # The minute figure is still shown to the customer at checkout and
                # still recorded on the ledger row, where it is dated and can be
                # re-derived. It just does not travel to the bank.
                description="Youtab Agent Call Charge",
                redirect_url=redirect_url,
                webhook_url=webhook_url,
                metadata={"transaction_id": tx.id, "org_id": tenant_id},
                idempotency_key=tx.id,
                authority=authority,
            )
            # Persist the provider identity before releasing authority. If
            # permit cleanup then fails, reconciliation still has the exact
            # payment id and the row remains honestly pending.
            service.attach_payment_id(
                database,
                transaction_id=tx.id,
                provider_payment_id=payment.payment_id,
                commit=False,
            )
    except EffectKillSwitchRefused as exc:
        if not provider_started:
            # Admission refusal is known-not-applied. Terminalize it so the
            # customer's pending/rate quota cannot be exhausted. A cleanup
            # failure after the call stays pending for reconciliation.
            service.mark_topup_failed(database, transaction_id=tx.id, status="failed")
        log.warning("topup blocked by payment effect gate for org %s: %s", tenant_id, exc.reason)
        raise HTTPException(
            status_code=503,
            detail={
                "detail": "Payments are temporarily unavailable.",
                "type_slug": "agent-call/wallet/effect-disabled",
            },
        ) from exc
    except mollie_client.MollieError as exc:
        service.mark_topup_failed(database, transaction_id=tx.id, status="failed")
        log.warning("topup creation failed for org %s: %s", tenant_id, exc)
        raise HTTPException(
            status_code=502,
            detail={
                "detail": "The payment provider could not start this top-up.",
                "type_slug": "agent-call/wallet/psp-error",
            },
        ) from exc

    # Quoting minutes, not credit — the customer never sees the net cents.
    return {
        "transaction_id": tx.id,
        "checkout_url": payment.checkout_url,
        "minutes_purchased": minutes,
    }


@router.post("/webhook/mollie")
async def mollie_webhook(request: Request) -> Response:
    """Mollie payment notification. Body is a hint; the API is the truth."""
    try:
        form = await request.form()
    except Exception:
        # 503, not 400, and never silent. The two ways this raises are
        # not equally likely and not equally harmless: a body Mollie
        # never sends, or something wrong on our side — a missing
        # `python-multipart`, an exhausted worker. Starlette raises for
        # the second case too, and the second case is the whole payment
        # volume, not one request.
        #
        # 400 tells Mollie the notification was handled and it stops
        # retrying, so the customer's money is taken and their wallet is
        # never credited, with nothing in the log to say why. 503 costs
        # a retry when the body really was junk, and saves the payment
        # when it was us.
        log.exception("mollie webhook body could not be parsed")
        return Response(status_code=503)

    payment_id = str(form.get("id") or "").strip()
    if not payment_id:
        # This one really is the caller: Mollie always posts an `id`.
        return Response(status_code=400)

    try:
        payment = await mollie_client.get_payment(payment_id)
    except mollie_client.MollieConfigurationError:
        log.error("mollie webhook received but MOLLIE_API_KEY is unset")
        return Response(status_code=503)
    except mollie_client.MollieError as exc:
        # 503 so Mollie retries — a transport failure is worth retrying,
        # an unpaid payment is not.
        log.warning("mollie webhook verification failed: %s", exc)
        return Response(status_code=503)

    database: Session = SessionLocal()
    try:
        transaction_id = str(payment.metadata.get("transaction_id") or "") or None
        if payment.is_paid:
            credited = service.credit_topup(
                database,
                provider_payment_id=payment.payment_id,
                # What Mollie says it collected, not what we asked for. The
                # difference is nil in test mode and real in live mode.
                paid_cents=payment.amount_cents,
                paid_currency=payment.currency,
                transaction_id=transaction_id,
            )
            # The invoice is issued from the row that was actually credited,
            # never from `transaction_id` off the wire: a redelivery returns
            # None here, and issuing on the request rather than on the credit
            # would spend a second invoice number on the same payment.
            if credited is not None:
                _issue_document(invoices.send_topup_invoice, credited.id, "invoice")
        elif payment.is_terminal_unpaid and transaction_id:
            service.mark_topup_failed(
                database, transaction_id=transaction_id, status=payment.status
            )
            _issue_document(
                invoices.send_topup_failed_notice, transaction_id, "payment-failed notice"
            )
        return Response(status_code=200)
    finally:
        database.close()


# ---------------------------------------------------------------------------
# Owner — money, tariff, debt
# ---------------------------------------------------------------------------


class TariffRequest(BaseModel):
    """Every field is required.

    A default here is a number the Owner never chose that lands in the
    pricing table as though he had. `commission_percent` defaulted to 30
    and `vat_percent` to 21 — and the panel never sent VAT at all, so the
    tax rate on every invoice came from this line rather than from him.
    """

    price_cents_per_minute: int = Field(..., ge=1, le=100_000)
    commission_percent: int = Field(..., ge=0, le=100)
    min_topup_cents: int = Field(..., ge=1)
    max_topup_cents: int = Field(..., ge=1)
    #: Hard floor to start a call, independent of the per-minute price.
    min_call_balance_cents: int = Field(..., ge=1)
    #: Charged once, at top-up, and shown on the invoice. NL standard is 21.
    vat_percent: int = Field(..., ge=0, le=100)
    note: str | None = Field(None, max_length=255)


AGENT_CALL_PRICING_UPDATED = "agent_call_pricing_updated"


def _request_ctx(request: Request) -> dict[str, Any]:
    return {
        "ip": request.client.host if request.client else None,
        "ua": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


def _tariff_snapshot(t) -> dict[str, Any]:
    return {
        "price_cents_per_minute": t.price_cents_per_minute,
        "commission_percent": t.commission_percent,
        "min_topup_cents": t.min_topup_cents,
        "max_topup_cents": t.max_topup_cents,
        "min_call_balance_cents": t.min_call_balance_cents,
        "vat_percent": t.vat_percent,
        "currency": t.currency,
    }


@owner_router.get("/pricing")
async def get_pricing(user=Depends(require_super_admin()), database: Session = Depends(db)) -> dict:
    t = active_tariff(database)
    return {
        "price_cents_per_minute": t.price_cents_per_minute,
        "commission_percent": t.commission_percent,
        "min_topup_cents": t.min_topup_cents,
        "max_topup_cents": t.max_topup_cents,
        "min_call_balance_cents": t.min_call_balance_cents,
        "call_floor_cents": t.call_floor_cents,
        "vat_percent": t.vat_percent,
        "currency": t.currency,
        # The worked example the owner is really setting: what the
        # minimum top-up buys under this tariff.
        "preview": _preview(t, t.min_topup_cents),
    }


def _preview(t, paid_cents: int) -> dict:
    """What one payment becomes, in the order it happens.

    The four figures sum to the payment, so the panel shows the same
    breakdown the ledger writes and the invoice prints. Nothing here is
    computed a second way.
    """
    vat, commission, credit = t.split_topup(paid_cents)
    return {
        "gross_cents": paid_cents,
        "vat_cents": vat,
        "vat_percent": t.vat_percent,
        "commission_cents": commission,
        "credit_cents": credit,
        "minutes": cents_to_minutes(credit, t),
    }


@owner_router.put(
    "/pricing",
    dependencies=[Depends(require_step_up(SCOPE_PRICING))],
)
async def put_pricing(
    req: TariffRequest,
    request: Request,
    user=Depends(require_super_admin()),
    database: Session = Depends(db),
) -> dict:
    """Append a new active tariff with Owner step-up and atomic audit.

    The tariff row and its A09 audit record commit together. A failed audit
    therefore cannot leave an unaccounted-for price change behind.
    """
    try:
        before = _tariff_snapshot(active_tariff(database))
    except TariffNotConfigured:
        # The first Owner-set tariff is the recovery path for an empty or
        # unusable table. Reading the old value must not make that recovery
        # impossible; the audit records the absence explicitly.
        before = None
    ctx = _request_ctx(request)
    actor_id = user["user_id"]
    try:
        row = stage_tariff(
            database,
            price_cents_per_minute=req.price_cents_per_minute,
            commission_percent=req.commission_percent,
            min_topup_cents=req.min_topup_cents,
            max_topup_cents=req.max_topup_cents,
            min_call_balance_cents=req.min_call_balance_cents,
            vat_percent=req.vat_percent,
            created_by=actor_id,
            note=req.note,
        )
        # Snapshot the row we just flushed. Re-reading the active tariff inside
        # this broad transaction guard would put the fail-closed
        # TariffNotConfigured signal under a blanket exception path.
        after = _tariff_snapshot(row)
        audit.record(
            database,
            kind=AGENT_CALL_PRICING_UPDATED,
            org_id=user.get("tenant_id") or PLATFORM_TENANT_ID,
            user_id=actor_id,
            actor_user_id=actor_id,
            payload={"tariff_id": row.id, "before": before, "after": after},
            ip_address=ctx["ip"],
            user_agent=ctx["ua"],
            request_id=ctx["request_id"],
            commit=False,
            strict=True,
        )
        database.commit()
    except ValueError as exc:
        database.rollback()
        raise HTTPException(
            status_code=400,
            detail={"detail": str(exc), "type_slug": "agent-call/pricing/invalid"},
        ) from exc
    except Exception:
        database.rollback()
        raise

    write_audit_log(
        AGENT_CALL_PRICING_UPDATED,
        actor_id,
        {"tariff_id": row.id, "before": before, "after": after, "ip": ctx["ip"]},
    )
    return await get_pricing(user=user, database=database)


@owner_router.get("/wallets/{org_id}/{wallet_user_id}")
async def owner_wallet(
    org_id: str,
    wallet_user_id: str,
    user=Depends(require_super_admin()),
    database: Session = Depends(db),
) -> dict:
    """One customer's wallet, with money, for the Owner.

    Addressed by (tenant, customer) because a balance now belongs to a
    customer. Addressing it by tenant alone was only ever coherent while one
    tenant held one balance, and on this deployment that meant every
    self-registered account shared it.
    """
    payload = service.owner_view(database, org_id, wallet_user_id)
    payload["user_id"] = wallet_user_id
    payload["history"] = service.list_transactions(
        database, org_id, user_id=wallet_user_id, money=True
    )
    return payload


@owner_router.get("/debt-notices")
async def owner_debt_notices(
    unresolved_only: bool = True,
    limit: int = 100,
    user=Depends(require_super_admin()),
    database: Session = Depends(db),
) -> dict:
    """Calls that outran their credit, with everything an invoice needs.

    Each row carries the customer's details and the call as they were at
    the moment of the overrun, so the owner can bill without joining to
    records that may since have changed.
    """
    return {"notices": debt.list_notices(database, unresolved_only=unresolved_only, limit=limit)}


@owner_router.post("/debt-notices/{notice_id}/send-invoice")
async def owner_send_invoice(
    notice_id: str,
    user=Depends(require_super_admin()),
    database: Session = Depends(db),
) -> dict:
    """Send (or re-send) the payment invoice for one overrun.

    Automatic sending is gated by ``AGENT_CALL_DEBT_INVOICE_EMAIL``;
    this endpoint always sends, because a human explicitly asked for it.
    """
    if not debt.send_invoice_for(database, notice_id=notice_id):
        raise HTTPException(
            status_code=400,
            detail={
                "detail": "Invoice was not sent — already sent, or no email on file.",
                "type_slug": "agent-call/debt/invoice-not-sent",
            },
        )
    return {"sent": True, "notice_id": notice_id}


class ExemptRequest(BaseModel):
    billing_exempt: bool
    note: str | None = Field(None, max_length=255)


@owner_router.put("/wallets/{org_id}/{wallet_user_id}/billing-exempt")
async def owner_set_billing_exempt(
    org_id: str,
    wallet_user_id: str,
    req: ExemptRequest,
    user=Depends(require_super_admin()),
    database: Session = Depends(db),
) -> dict:
    """Grant or revoke free calling for one account.

    Superadmin-only, and granted per account rather than inferred from a
    role — see the 0053 migration for why. Exempt accounts still have
    every call metered at the real tariff, so the giveaway is visible.
    """
    wallet = service.get_or_create_wallet(database, org_id, wallet_user_id)
    wallet.billing_exempt = req.billing_exempt
    database.commit()
    log.warning(
        "billing_exempt=%s set for org %s user %s by %s",
        req.billing_exempt,
        org_id,
        wallet_user_id,
        getattr(user, "id", None) or getattr(user, "email", None),
    )
    return service.owner_view(database, org_id, wallet_user_id)
