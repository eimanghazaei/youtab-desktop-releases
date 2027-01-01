"""Pydantic response models for the public storefront (no auth).

These serialize the ``StorefrontOffering`` and ``PurchaseQuote`` the catalogue
service already computes. Nothing here derives a price — a client never sends
an amount; it only names a package, interval, currency and channel, and the
server returns the price it published.
"""

from __future__ import annotations

from pydantic import BaseModel


class StorefrontQuoteOut(BaseModel):
    billing_interval: str
    currency: str
    original_price_minor: int
    final_price_minor: int
    discount_amount_minor: int
    discount_active: bool
    discount_kind: str | None
    discount_value: int | None
    tax_treatment: str


class StorefrontPackageOut(BaseModel):
    package_key: str
    display_name: str
    description: str
    features: list[str]
    storefront_order: int
    purchasable: bool
    seat_based: bool
    tax_treatment: str
    tax_notice: str | None
    quote_on_request: bool
    quotes: list[StorefrontQuoteOut]


class QuoteOut(BaseModel):
    """A checkout quote, bound to an opaque digest (no version identifiers)."""

    package_key: str
    billing_interval: str
    currency: str
    channel: str
    original_price_minor: int
    final_price_minor: int
    discount_amount_minor: int
    discount_active: bool
    tax_treatment: str
    quote_digest: str


__all__ = ["QuoteOut", "StorefrontPackageOut", "StorefrontQuoteOut"]
