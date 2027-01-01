"""Mollie Payments API client — top-up checkout and payment verification.

Talks to Mollie's REST API over ``httpx`` rather than pulling in the
official SDK, matching the choice already made for Deepgram in
``app.voice.streaming.deepgram_stt``: two endpoints on a stable,
versioned wire protocol do not justify a dependency in the gateway
image.

The security-critical rule of this module
-----------------------------------------
**A Mollie webhook body is not evidence of payment.** Mollie posts only
``id=tr_xxxxx`` to the webhook URL, and that URL is public by necessity.
If the handler believed the body, anyone who learned or guessed a
payment id could credit a wallet with a single POST. So the handler
takes the id, calls :func:`get_payment` over an authenticated TLS
connection, and believes only what the API returns. This is Mollie's own
documented integration pattern and it is why no shared webhook secret is
needed.

OWASP notes
-----------
* **A02 / A09** — the API key is read per call from env, never logged,
  never echoed into an exception, never returned to a client. Errors
  carry the HTTP status and Mollie's ``title`` field only; the response
  body is deliberately not attached because it can contain customer
  data.
* **A10 SSRF** — the base URL is a module constant, never caller input.
  ``webhookUrl`` and ``redirectUrl`` derive from ``PUBLIC_BASE_URL``,
  which is operator config, never request data.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar

import httpx
from app.security.payment_effect_gate import (
    PaymentEffectAuthority,
    require_payment_effect_authority,
)

log = logging.getLogger(__name__)

MOLLIE_API_BASE = "https://api.mollie.com/v2"

# The payment id is interpolated into a URL *path*, and it arrives from the
# body of an unauthenticated public webhook. A `startswith("tr_")` check is
# not enough: `tr_a/../../v2/customers` satisfies it, and httpx resolves the
# dot segments before sending, so the request leaves the payments route
# entirely and hits another Mollie endpoint carrying our API key. Match the
# whole id or refuse it.
_PAYMENT_ID = re.compile(r"\Atr_[A-Za-z0-9]{1,64}\Z")
_IDEMPOTENCY_KEY = re.compile(r"\A[A-Za-z0-9._:-]{8,128}\Z")

PAID_STATES = frozenset({"paid"})
TERMINAL_UNPAID_STATES = frozenset({"canceled", "expired", "failed"})

_TIMEOUT = httpx.Timeout(15.0, connect=5.0)

P = ParamSpec("P")
R = TypeVar("R")
MOLLIE_MUTATIONS: dict[str, Callable[..., Awaitable[Any]]] = {}


def mollie_mutation(function: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    """Register a primitive whose own body enforces runtime authority."""

    MOLLIE_MUTATIONS[function.__name__] = function
    return function


class MollieConfigurationError(RuntimeError):
    """``MOLLIE_API_KEY`` is missing — the top-up path cannot run."""


class MollieError(RuntimeError):
    """Mollie rejected a request or was unreachable."""


@dataclass(slots=True)
class MolliePayment:
    payment_id: str
    status: str
    amount_cents: int
    currency: str
    checkout_url: str | None
    metadata: dict[str, Any]
    #: Present after a ``sequenceType="first"`` payment has been paid — the
    #: customer + mandate the merchant uses for ``sequenceType="recurring"``.
    customer_id: str | None = None
    mandate_id: str | None = None
    refunded_cents: int = 0
    charged_back_cents: int = 0

    @property
    def is_paid(self) -> bool:
        return self.status in PAID_STATES

    @property
    def is_terminal_unpaid(self) -> bool:
        return self.status in TERMINAL_UNPAID_STATES


def is_configured() -> bool:
    """True when top-ups can be attempted. Never raises."""
    return bool((os.getenv("MOLLIE_API_KEY") or "").strip())


def _headers() -> dict[str, str]:
    key = (os.getenv("MOLLIE_API_KEY") or "").strip()
    if not key:
        raise MollieConfigurationError(
            "MOLLIE_API_KEY is not set; Agent Call top-ups are unavailable."
        )
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def _mutation_headers(idempotency_key: str) -> dict[str, str]:
    """Bind every provider POST to a bounded durable retry identity."""

    if not _IDEMPOTENCY_KEY.fullmatch(idempotency_key):
        raise MollieConfigurationError("a bounded idempotency key is required")
    return {**_headers(), "Idempotency-Key": idempotency_key}


def cents_to_value(cents: int) -> str:
    """Mollie wants a decimal *string* with exactly two places."""
    whole, part = divmod(int(cents), 100)
    return f"{whole}.{part:02d}"


def value_to_cents(value: str) -> int:
    """Parse exact EUR cents; malformed precision can never authorize credit."""
    if not isinstance(value, str) or not re.fullmatch(r"\d+(?:\.\d{1,2})?", value):
        return 0
    whole, _, part = value.partition(".")
    return int(whole) * 100 + int(part.ljust(2, "0") or "0")


def _parse(payload: dict[str, Any]) -> MolliePayment:
    amount = payload.get("amount") or {}
    links = payload.get("_links") or {}

    def reversal_cents(field: str) -> int:
        raw = payload.get(field)
        if raw is None:
            return 0
        if (not isinstance(raw, dict) or raw.get("currency") != amount.get("currency")
                or not isinstance(raw.get("value"), str)
                or not re.fullmatch(r"\d+(?:\.\d{1,2})?", raw["value"])):
            raise MollieError("mollie reversal amount is invalid")
        return value_to_cents(raw["value"])

    return MolliePayment(
        payment_id=str(payload.get("id") or ""),
        status=str(payload.get("status") or "").lower(),
        amount_cents=value_to_cents(amount.get("value", "0")),
        currency=str(amount.get("currency") or ""),
        checkout_url=(links.get("checkout") or {}).get("href"),
        metadata=payload.get("metadata") or {},
        customer_id=str(payload.get("customerId") or ""),
        mandate_id=str(payload.get("mandateId") or ""),
        refunded_cents=reversal_cents("amountRefunded"),
        charged_back_cents=reversal_cents("amountChargedBack"),
    )


def _raise_for_status(response: httpx.Response, action: str) -> None:
    if response.status_code < 400:
        return
    try:
        title = str((response.json() or {}).get("title") or "")
    except Exception:
        title = ""
    raise MollieError(f"mollie {action} failed with HTTP {response.status_code} {title}".strip())


@mollie_mutation
async def create_payment(
    *,
    amount_cents: int,
    description: str,
    redirect_url: str,
    webhook_url: str,
    metadata: dict[str, Any],
    sequence_type: str | None = None,
    customer_id: str | None = None,
    mandate_id: str | None = None,
    idempotency_key: str,
    authority: PaymentEffectAuthority,
) -> MolliePayment:
    """Create a payment and return it, including the checkout URL.

    The caller redirects the customer to ``checkout_url``. Money is
    credited later, when the webhook fires and the status is verified.

    ``sequence_type`` is ``"first"`` for the initial charge (which creates a
    customer + mandate once paid) and ``"recurring"`` for later charges, which
    must also pass the ``customer_id`` + ``mandate_id`` the first payment
    produced.
    """
    require_payment_effect_authority(authority)
    body = {
        "amount": {"currency": "EUR", "value": cents_to_value(amount_cents)},
        "description": description[:255],
        "redirectUrl": redirect_url,
        "webhookUrl": webhook_url,
        "metadata": metadata,
    }
    if sequence_type:
        body["sequenceType"] = sequence_type
    if customer_id:
        body["customerId"] = customer_id
    if mandate_id:
        body["mandateId"] = mandate_id
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            response = await client.post(
                f"{MOLLIE_API_BASE}/payments",
                json=body,
                headers=_mutation_headers(idempotency_key),
            )
    except httpx.HTTPError as exc:
        raise MollieError(f"mollie create_payment transport error: {type(exc).__name__}") from exc

    _raise_for_status(response, "create_payment")
    return _parse(response.json())


@mollie_mutation
async def create_customer(
    *,
    name: str,
    idempotency_key: str,
    authority: PaymentEffectAuthority,
    email: str | None = None,
) -> str:
    """Create a Mollie customer for recurring billing. Returns the customer id.

    A recurring payment must belong to a Customer; the first payment's mandate
    is linked to that customer once paid.
    """
    require_payment_effect_authority(authority)
    body: dict[str, Any] = {"name": name[:255]}
    if email:
        body["email"] = email[:255]
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            response = await client.post(
                f"{MOLLIE_API_BASE}/customers",
                json=body,
                headers=_mutation_headers(idempotency_key),
            )
    except httpx.HTTPError as exc:
        raise MollieError(f"mollie create_customer transport error: {type(exc).__name__}") from exc

    _raise_for_status(response, "create_customer")
    return str((response.json() or {}).get("id") or "")


async def get_payment(payment_id: str) -> MolliePayment:
    """Fetch a payment's authoritative state — the only source of truth."""
    # Use only the canonical payment token, never a webhook-supplied path.
    token = _PAYMENT_ID.fullmatch(payment_id or "")
    if not token:
        raise MollieError("malformed payment id")
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            base = httpx.URL(MOLLIE_API_BASE)
            target = base.copy_with(path=f"{base.path}/payments/{token.group()}")
            response = await client.get(target, headers=_headers())
    except httpx.HTTPError as exc:
        raise MollieError(f"mollie get_payment transport error: {type(exc).__name__}") from exc

    _raise_for_status(response, "get_payment")
    return _parse(response.json())
