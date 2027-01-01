"""Request/response models for the subscription checkout."""

from __future__ import annotations

from app.commerce.contracts import BillingInterval, Channel
from pydantic import BaseModel, Field


class CheckoutRequest(BaseModel):
    """Start a subscription purchase.

    The client names four identities (package, interval, currency, channel)
    plus the ``quote_digest`` it was shown. It never sends an amount — the
    server re-derives the price and compares the digest.
    """

    package_key: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]*$")
    quote_digest: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    billing_interval: BillingInterval = BillingInterval.MONTHLY
    currency: str = Field(default="EUR", min_length=3, max_length=3)
    channel: Channel = Channel.WEB


class CheckoutResponse(BaseModel):
    subscription_id: str
    checkout_url: str


__all__ = ["CheckoutRequest", "CheckoutResponse"]
