"""The canonical commercial inventory: Free, Pro, Team, Business, Enterprise.

What is seeded, and what is deliberately NOT
--------------------------------------------
The INVENTORY is seeded in full. All five package keys exist from the first
migration, plus the pre-existing 30-day trial, because a package key is an
identity that historical purchases and subscriptions reference — and because
"Team exists" must not depend on somebody having priced it yet.

Exactly ONE published version is seeded: **Free**. Zero is not an invented
price — it is the definition of the package — and Free v2 is a published,
Owner-approved entitlement version for it to grant.

**Pro, Team, Business, Enterprise and the trial are inventory only, with no
published version.** Not an omission, and not a decision this module makes: a
commercial version must name the entitlement version a purchase grants, and no
entitlement version is published for any of them. Publishing a price would
mean also publishing limits nobody approved, which is the failure the whole
cross-authority check exists to prevent — so the seed hits that check on its
very first use and stops.

The legacy ``plans`` rows keep serving the existing public price page unchanged
in the meantime, so nothing regresses while the Owner publishes the real
entitlement and commercial versions through the Superadmin path. The storefront
honestly omits an unpriced package rather than showing a number this code chose.

The legacy rows are not edited
------------------------------
``plans`` keeps every row, column and value. It is referenced by
``legacy_plan_id`` as provenance, never joined to on a read path and never
migrated away here. ``legacy_plan_divergence()`` reports where the two
disagree, so the transitional period in which the old price page and the new
catalogue are both read is observable rather than silent.

Currency and channels
---------------------
EUR, matching the currency the existing invoicing path defaults to. Channels
are web and desktop only: an App Store or Play purchase needs a store product
identifier, none exists yet, and offering a channel that cannot complete a
purchase is worse than not offering it. Adding iOS and Android is a published
version carrying those identifiers — which is exactly the shape their PRs need.
"""

from __future__ import annotations

from typing import Final

from .contracts import (
    BillingInterval,
    Channel,
    CommercialOfferingDocument,
    LocalizedText,
    PriceOffer,
    PurchaseEligibility,
    TaxTreatment,
    Visibility,
)

#: The entitlement product namespace. ``plans`` rows live under
#: "youtab_ai_os"; entitlement and pricing versions live under "youtab". The
#: commercial catalogue joins the entitlement side, because a commercial
#: version names an entitlement version id — so it uses "youtab" and reaches
#: the legacy rows only through ``legacy_plan_id``.
PRODUCT_ID: Final[str] = "youtab"

FREE: Final[str] = "free"
PRO: Final[str] = "pro"
TEAM: Final[str] = "team"
BUSINESS: Final[str] = "business"
ENTERPRISE: Final[str] = "enterprise"
#: Pre-existing in ``plans`` as ``trial_ai_os`` / ``free_trial_30_days``.
#: Preserved as its own inventory key: it is a distinct offering from Free and
#: folding it into one would silently rename a package somebody may hold.
TRIAL: Final[str] = "free_trial_30_days"


class InventoryEntry:
    """One package key, with the legacy row it corresponds to."""

    __slots__ = ("legacy_plan_id", "package_key", "provenance_ref", "seat_based")

    def __init__(
        self,
        package_key: str,
        *,
        legacy_plan_id: str | None = None,
        seat_based: bool = False,
        provenance_ref: str,
    ) -> None:
        self.package_key = package_key
        self.legacy_plan_id = legacy_plan_id
        self.seat_based = seat_based
        self.provenance_ref = provenance_ref


CANONICAL_INVENTORY: Final[tuple[InventoryEntry, ...]] = (
    InventoryEntry(FREE, provenance_ref="owner/free-plan-policy-v2-2026-08-02"),
    InventoryEntry(
        PRO,
        legacy_plan_id="pro_ai_os",
        provenance_ref="legacy/plans:pro_ai_os",
    ),
    InventoryEntry(
        TEAM,
        seat_based=True,
        provenance_ref="owner/commercial-package-system-2026-08-02",
    ),
    InventoryEntry(
        BUSINESS,
        provenance_ref="owner/commercial-package-system-2026-08-02",
    ),
    InventoryEntry(
        ENTERPRISE,
        legacy_plan_id="enterprise_ai_os",
        provenance_ref="legacy/plans:enterprise_ai_os",
    ),
    InventoryEntry(
        TRIAL,
        legacy_plan_id="trial_ai_os",
        provenance_ref="legacy/plans:trial_ai_os",
    ),
)

#: Packages whose price and limits are not this system's to decide. Named as
#: data so a test can assert they are in the inventory AND have no published
#: version — the two halves of "exists but is not priced" that a comment could
#: not enforce. Each leaves this list by an Owner publishing an entitlement
#: version and a commercial version for it, in that order.
AWAITING_OWNER_PRICE: Final[tuple[str, ...]] = (PRO, TEAM, BUSINESS, ENTERPRISE, TRIAL)

_WEB_AND_DESKTOP: Final[tuple[Channel, ...]] = (Channel.WEB, Channel.DESKTOP)


def free_offering(entitlement_version_id: str) -> CommercialOfferingDocument:
    """Free: listed, zero, and not something anybody buys."""
    return CommercialOfferingDocument(
        package_key=FREE,
        price_version="free-2026-08.v1",
        entitlement_version_id=entitlement_version_id,
        display_name=LocalizedText(default_en="Free"),
        description=LocalizedText(
            default_en="Everyday assistance with a daily allowance. No card required."
        ),
        features=(
            LocalizedText(default_en="Eco tier with no per-tier request limit"),
            LocalizedText(default_en="Amour, Alpha and the vision tiers within daily limits"),
            LocalizedText(default_en="Two requests in flight at a time"),
        ),
        visibility=Visibility.PUBLIC,
        # Free is the floor every account already stands on. There is nothing
        # to check out, so it is listed and not purchasable rather than priced
        # at zero and buyable.
        purchasable=False,
        storefront_order=10,
        tax_treatment=TaxTreatment.NOT_APPLICABLE,
        offers=(
            PriceOffer(
                billing_interval=BillingInterval.MONTHLY,
                currency="EUR",
                base_price_minor=0,
                channels=_WEB_AND_DESKTOP,
                purchasable=False,
            ),
        ),
        eligibility=PurchaseEligibility(one_active_purchase_per_account=True),
        provenance_ref="owner/free-plan-policy-v2-2026-08-02",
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
    "InventoryEntry",
    "free_offering",
]
