"""Pydantic schemas for the Owner-tier pricing routes."""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, Field


class PlanOut(BaseModel):
    """Public shape of a plan row on the pricing surface.

    Includes both the pricing-only fields (added in migration 0041)
    and the public /price page display fields (added in migration
    0042). Nullable fields signal "use a frontend default" — for
    example, when ``display_name`` is null the UI falls back to
    ``name``.
    """

    id: str
    product_id: str
    name: str
    price_monthly: Decimal | None = None
    price_annual: Decimal | None = None
    active: bool
    active_subscriptions: int
    last_price_change_at: str | None = None  # ISO-8601 UTC
    last_price_change_by: str | None = None  # user_id

    # Migration 0042 — public /price page display fields.
    original_price_monthly: Decimal | None = None
    original_price_annual: Decimal | None = None
    display_name: str | None = None
    features: list[str] | None = None
    cta_label: str | None = None
    cta_link: str | None = None
    period_label: str | None = None
    display_order: int | None = None
    highlighted: bool = False


class PatchPricingRequest(BaseModel):
    """PATCH body for /v1/superadmin/pricing/{plan_id}.

    Every field is optional. Only fields explicitly supplied by the
    caller are applied — an omitted field means "leave this column
    untouched". Even a single supplied field triggers an audit row
    with the full before / after snapshot.
    """

    price_monthly: Decimal | None = Field(default=None, ge=0, max_digits=10, decimal_places=2)
    price_annual: Decimal | None = Field(default=None, ge=0, max_digits=10, decimal_places=2)

    # Migration 0042 — public display fields.
    original_price_monthly: Decimal | None = Field(
        default=None, ge=0, max_digits=10, decimal_places=2
    )
    original_price_annual: Decimal | None = Field(
        default=None, ge=0, max_digits=10, decimal_places=2
    )
    display_name: str | None = Field(default=None, max_length=64)
    features: list[str] | None = Field(default=None, max_length=32)
    cta_label: str | None = Field(default=None, max_length=64)
    cta_link: str | None = Field(default=None, max_length=255)
    period_label: str | None = Field(default=None, max_length=32)
    display_order: int | None = Field(default=None, ge=0, le=10000)
    highlighted: bool | None = None
    active: bool | None = None

class PublicPlanOut(BaseModel):
    """Public shape returned by ``GET /v1/plans/public`` — no auth.

    Marketing-only fields. Deliberately omits every internal or
    audit column (``active_subscriptions``, ``last_price_change_*``,
    ``max_*`` limits, feature flags) — the /price page must never
    reveal internal usage counts or capacity levers.
    """

    id: str
    name: str
    display_name: str | None = None
    price_monthly: Decimal | None = None
    price_annual: Decimal | None = None
    original_price_monthly: Decimal | None = None
    original_price_annual: Decimal | None = None
    period_label: str | None = None
    features: list[str] | None = None
    cta_label: str | None = None
    cta_link: str | None = None
    display_order: int | None = None
    highlighted: bool = False


__all__ = ["PlanOut", "PatchPricingRequest", "PublicPlanOut"]
