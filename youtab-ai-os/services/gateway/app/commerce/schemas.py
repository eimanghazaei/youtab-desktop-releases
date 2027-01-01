"""Pydantic request/response models for the Superadmin package-publish API.

Validation lives at this edge so a bad ratio or a negative price is refused
before it reaches the builder (OWASP A05). The request maps 1:1 onto
``PackageConfig``; ``to_config`` is the only place the two meet.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, StrictBool, model_validator

from .builder import PackageConfig
from .contracts import BillingInterval, Channel, SimorghUsageTariff


class PackagePublishRequest(BaseModel):
    """Everything the Superadmin panel collects for one package publish."""

    package_key: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_]*$")
    public_name: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=2000)
    features: list[str] = Field(default_factory=list, max_length=32)
    #: Why this price is being published. Recorded on the version + audit log.
    reason: str = Field(min_length=1, max_length=255)

    # Commercial pricing (EUR cents).
    base_price_eur_cents: int = Field(ge=0)
    original_price_eur_cents: int | None = Field(default=None, ge=0)
    billing_interval: BillingInterval = BillingInterval.MONTHLY
    channels: list[Channel] = Field(
        default_factory=lambda: [Channel.WEB, Channel.DESKTOP], min_length=1
    )

    # Entitlement derivation.
    usage_ceiling_bps: int = Field(default=7500, gt=0, le=10000)
    price_per_1m_tokens_eur_cents: int = Field(gt=0)
    simorgh_usage_tariff: SimorghUsageTariff | None = None
    simorgh_code_first_enabled: StrictBool = False

    # Workloads + budgets.
    grant_agent: bool = True
    max_active_requests: int = Field(default=2, ge=1)
    daily_compute_units: int = Field(default=100, ge=1)
    active_context_tokens: int = Field(default=32_768, gt=0)

    @model_validator(mode="after")
    def _was_price_is_above_current(self) -> PackagePublishRequest:
        if self.simorgh_code_first_enabled and self.simorgh_usage_tariff is None:
            raise ValueError("Code-First retail profile requires a published API tariff")
        if (
            self.original_price_eur_cents is not None
            and self.original_price_eur_cents <= self.base_price_eur_cents
        ):
            raise ValueError("original_price_eur_cents must be greater than base_price_eur_cents")
        return self

    def to_config(self) -> PackageConfig:
        return PackageConfig(
            package_key=self.package_key,
            public_name=self.public_name,
            display_name=self.display_name,
            description=self.description,
            features=tuple(self.features),
            base_price_eur_cents=self.base_price_eur_cents,
            original_price_eur_cents=self.original_price_eur_cents,
            billing_interval=self.billing_interval,
            channels=tuple(self.channels),
            usage_ceiling_bps=self.usage_ceiling_bps,
            price_per_1m_tokens_eur_cents=self.price_per_1m_tokens_eur_cents,
            simorgh_usage_tariff=self.simorgh_usage_tariff,
            simorgh_code_first_enabled=self.simorgh_code_first_enabled,
            grant_agent=self.grant_agent,
            max_active_requests=self.max_active_requests,
            daily_compute_units=self.daily_compute_units,
            active_context_tokens=self.active_context_tokens,
        )


class InventoryItemOut(BaseModel):
    """One inventory key as the panel lists it."""

    package_key: str
    status: str
    seat_based: bool
    has_published_version: bool
    provenance_ref: str


class PublishResultOut(BaseModel):
    """The result of a publish: the new commercial version's identifiers."""

    package_key: str
    commercial_version_id: str
    version: int
    price_version: str
    entitlement_version_id: str
    effective_from: str


__all__ = [
    "InventoryItemOut",
    "PackagePublishRequest",
    "PublishResultOut",
]
