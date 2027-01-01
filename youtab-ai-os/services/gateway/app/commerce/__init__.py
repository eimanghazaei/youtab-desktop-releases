"""The commercial package system — what customers are offered and what they pay.

Strictly separate from ``app.usage.pricing``, which prices supplier consumption
in micro-EUR and never reaches a customer. This subsystem publishes product
prices, discounts, currencies, billing intervals and channel availability, and
names the entitlement version a purchase grants. The two meet only there.

Nothing in this package serves HTTP. These are domain services for the Admin,
Storefront and checkout APIs that come after, so that all three read one
authority instead of three re-deriving a price.
"""

from .canonical import (
    AWAITING_OWNER_PRICE,
    BUSINESS,
    CANONICAL_INVENTORY,
    ENTERPRISE,
    FREE,
    PRO,
    PRODUCT_ID,
    TEAM,
    TRIAL,
)
from .catalogue import (
    CommerceRefused,
    PublishedOffering,
    PurchaseQuote,
    StorefrontOffering,
    history,
    inventory,
    legacy_plan_divergence,
    preview,
    publish,
    published,
    quote_purchase,
    retail_for_entitlement,
    revalidate_quote,
    storefront,
    validate_draft,
    withdraw_from_sale,
)
from .contracts import (
    BillingInterval,
    Channel,
    CommerceContractError,
    CommercialOfferingDocument,
    DiscountKind,
    DiscountRule,
    LocalizedText,
    PriceOffer,
    PriceQuote,
    TaxTreatment,
    Visibility,
    offering_digest,
    parse_offering,
    quote_offer,
)

__all__ = [
    "AWAITING_OWNER_PRICE",
    "BUSINESS",
    "CANONICAL_INVENTORY",
    "ENTERPRISE",
    "FREE",
    "PRO",
    "PRODUCT_ID",
    "TEAM",
    "TRIAL",
    "BillingInterval",
    "Channel",
    "CommerceContractError",
    "CommerceRefused",
    "CommercialOfferingDocument",
    "DiscountKind",
    "DiscountRule",
    "LocalizedText",
    "PriceOffer",
    "PriceQuote",
    "PublishedOffering",
    "PurchaseQuote",
    "StorefrontOffering",
    "TaxTreatment",
    "Visibility",
    "history",
    "inventory",
    "legacy_plan_divergence",
    "offering_digest",
    "parse_offering",
    "preview",
    "publish",
    "published",
    "quote_offer",
    "quote_purchase",
    "retail_for_entitlement",
    "revalidate_quote",
    "storefront",
    "validate_draft",
    "withdraw_from_sale",
]
