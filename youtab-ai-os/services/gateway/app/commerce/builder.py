"""Build the entitlement + commercial documents a Superadmin "add package"
flow publishes, from the small set of inputs the panel collects.

This is the single place that turns owner inputs into the two immutable,
digest-checked documents the existing domains already publish:

* ``app.entitlements`` — what usage a package grants (workloads, ceilings).
* ``app.commerce`` — what a customer pays (price, discount, channel, tax).

The hidden 75% ceiling
----------------------
The owner sets a commercial price (e.g. EUR 20.00) and a usage-ceiling ratio
(e.g. 75%). The entitlement's cost ceiling is ``price x ratio`` — the customer
pays EUR 20 but may consume at most EUR 15 of usage, the 25% being Youtab's
margin. That ratio is INTERNAL: the user never sees it, only the resulting
0-100% usage bar, and the owner can raise or lower it from the panel.

Money is integer minor units (EUR cents) and rates are integer basis points,
so nothing here touches a float. The ceiling is computed directly in
micro-units so a fractional cent is never truncated away.

Currency — EUR, re-denominated in place
---------------------------------------
The whole cost path is EUR (owner's "everything EUR" directive, 2026-08-16):
engine rates, ceilings and cost are all micro-EUR, re-denominated in place with
the same numbers and no conversion rate. The serialized field names
``target_micro_usd`` / ``hard_ceiling_micro_usd`` / ``compute_unit_micro_usd``
are LEGACY labels that mean micro-EUR — renaming them would change the
published entitlement digests, so they are kept and documented.

Combined chat+agent ceiling — a KNOWN, deferred decision
--------------------------------------------------------
The owner wants chat and agent to share ONE 75% ceiling. The governance today
enforces a SEPARATE cost window per workload. This builder therefore SPLITS the
ceiling evenly across the granted workloads so the sum never exceeds the
advertised 75% — safe, but a chat-only user is capped below the full ceiling
until an account-level (cross-workload) ceiling lands in the governance.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.commerce.contracts import (
    BillingInterval,
    Channel,
    CommercialOfferingDocument,
    DiscountKind,
    DiscountRule,
    LocalizedText,
    PriceOffer,
    PurchaseEligibility,
    SimorghUsageTariff,
    TaxTreatment,
    Visibility,
)
from app.entitlements.contracts import (
    THIRTY_DAYS_SECONDS,
    TWENTY_FOUR_HOURS_SECONDS,
    ComputeUnitAllowance,
    ConcurrencyAllowance,
    EntitlementDocument,
    ProviderCostCeiling,
    WorkloadAllowance,
)
from app.usage.contracts import CODE_FIRST_ROUTE_ID

#: The profiles every paid package grants, identical to Free v3 so an upgrade
#: widens limits rather than changing which tiers are reachable.
DEFAULT_PROFILE_IDS: tuple[str, ...] = (
    "eco.v01",
    "amour.v03",
    "alpha.v01",
    "pirouz.v20",
    "homa.v01",
)


@dataclass(frozen=True)
class PackageConfig:
    """The Superadmin panel's inputs for one package publish."""

    package_key: str
    public_name: str
    display_name: str
    description: str
    base_price_eur_cents: int
    price_per_1m_tokens_eur_cents: int
    simorgh_usage_tariff: SimorghUsageTariff | None = None
    simorgh_code_first_enabled: bool = False
    features: tuple[str, ...] = ()

    # Commercial pricing (EUR cents).
    original_price_eur_cents: int | None = None  # the "was" strikethrough price
    #: VAT is applied at checkout by the tax engine, not stored on the
    #: published offering (the commerce contract carries only tax_treatment,
    #: never a rate). See Phase E (purchase/checkout).
    billing_interval: BillingInterval = BillingInterval.MONTHLY
    channels: tuple[Channel, ...] = (Channel.WEB, Channel.DESKTOP)

    # Entitlement derivation.
    usage_ceiling_bps: int = 7500  # 75.00% hidden ceiling

    # Workloads + budgets.
    grant_agent: bool = True
    max_active_requests: int = 2
    daily_compute_units: int = 100
    active_context_tokens: int = 32_768
    upgrade_available: bool = True


@dataclass(frozen=True)
class DerivedUsage:
    """The numbers the entitlement document is built from."""

    cost_ceiling_micro_eur: int
    #: The "100%" the user sees, expressed in tokens — for the panel preview.
    token_allowance: int


def derive_usage(
    *,
    base_price_eur_cents: int,
    usage_ceiling_bps: int,
    price_per_1m_tokens_eur_cents: int,
) -> DerivedUsage:
    """Price x ceiling ratio -> the hidden cost ceiling + its token allowance.

    Computed directly in micro-units (``cents x basis points`` IS micro-units)
    so a fractional cent is preserved, never truncated to zero.

    ``token_allowance`` is a display aid for the Superadmin panel ("this
    package grants ~7.5M tokens/month"); the governance enforces the cost
    ceiling, not a token count.
    """
    if base_price_eur_cents < 0:
        raise ValueError("base_price_eur_cents must be >= 0")
    if not (0 < usage_ceiling_bps <= 10000):
        raise ValueError("usage_ceiling_bps must be in (0, 10000]")
    if price_per_1m_tokens_eur_cents <= 0:
        raise ValueError("price_per_1m_tokens_eur_cents must be > 0")

    # cents x basis points == micro-units (1/100 x 1/10000 == 1/1,000,000).
    cost_ceiling_micro_eur = base_price_eur_cents * usage_ceiling_bps
    # micro-EUR -> tokens: micro x 100 (cents per micro) / cents-per-1M tokens.
    token_allowance = cost_ceiling_micro_eur * 100 // price_per_1m_tokens_eur_cents
    return DerivedUsage(
        cost_ceiling_micro_eur=cost_ceiling_micro_eur,
        token_allowance=token_allowance,
    )


def _workload_allowance(
    config: PackageConfig, *, workload: str, ceiling_micro_eur: int, compute_unit_micro_eur: int
) -> WorkloadAllowance:
    """One workload (chat or agent) with its share of the derived budget."""
    return WorkloadAllowance(
        allowed_profile_ids=DEFAULT_PROFILE_IDS + (
            (CODE_FIRST_ROUTE_ID,) if config.simorgh_code_first_enabled and workload == "chat" else ()
        ),
        unlisted_profile_policy="deny",
        compute_units=ComputeUnitAllowance(
            window_seconds=TWENTY_FOUR_HOURS_SECONDS,
            max_units=config.daily_compute_units,
            carry_over=False,
        ),
        concurrency=ConcurrencyAllowance(max_active_requests=config.max_active_requests),
        provider_cost=ProviderCostCeiling(
            window_seconds=THIRTY_DAYS_SECONDS,
            target_micro_usd=ceiling_micro_eur * 3 // 4,
            hard_ceiling_micro_usd=ceiling_micro_eur,
            compute_unit_micro_usd=compute_unit_micro_eur,
        ),
    )


def build_entitlement_document(
    config: PackageConfig,
    *,
    pricing_policy_version: str,
    compute_unit_micro_eur: int,
) -> EntitlementDocument:
    """The entitlement a Pro-style package publishes (schema 1.2, chat + agent)."""
    if config.simorgh_code_first_enabled and config.simorgh_usage_tariff is None:
        raise ValueError("Code-First retail profile requires a published API tariff")
    usage = derive_usage(
        base_price_eur_cents=config.base_price_eur_cents,
        usage_ceiling_bps=config.usage_ceiling_bps,
        price_per_1m_tokens_eur_cents=config.price_per_1m_tokens_eur_cents,
    )
    workload_keys = ["chat"] + (["agent"] if config.grant_agent else [])
    # Split the ceiling across workloads so the sum never exceeds the 75% the
    # owner advertised (see the module docstring for the deferred combined
    # account-level ceiling).
    share = usage.cost_ceiling_micro_eur // len(workload_keys)

    workloads = {
        key: _workload_allowance(
            config,
            workload=key,
            ceiling_micro_eur=share,
            compute_unit_micro_eur=compute_unit_micro_eur,
        )
        for key in workload_keys
    }

    return EntitlementDocument(
        schema_version="1.2",
        package_key=config.package_key,
        public_name=config.public_name,
        allowed_profile_ids=DEFAULT_PROFILE_IDS + (
            (CODE_FIRST_ROUTE_ID,) if config.simorgh_code_first_enabled else ()
        ),
        unlisted_profile_policy="deny",
        compute_units=ComputeUnitAllowance(
            window_seconds=TWENTY_FOUR_HOURS_SECONDS,
            max_units=config.daily_compute_units,
            carry_over=False,
        ),
        concurrency=ConcurrencyAllowance(max_active_requests=config.max_active_requests),
        provider_cost=ProviderCostCeiling(
            window_seconds=THIRTY_DAYS_SECONDS,
            target_micro_usd=usage.cost_ceiling_micro_eur * 3 // 4,
            hard_ceiling_micro_usd=usage.cost_ceiling_micro_eur,
            compute_unit_micro_usd=compute_unit_micro_eur,
        ),
        active_context_tokens=config.active_context_tokens,
        pricing_policy_version=pricing_policy_version,
        workloads=workloads,
        upgrade_available=config.upgrade_available,
    )


def build_commercial_offering(
    config: PackageConfig, *, entitlement_version_id: str, price_version: str
) -> CommercialOfferingDocument:
    """The commercial version that sells ``config`` and grants the entitlement.

    ``base_price_minor`` is the UNDISCOUNTED ("was") price; the current payable
    price is that minus a fixed-amount discount. A "was" price at or below the
    current price is a configuration error, not a silent no-discount.
    """
    base = config.base_price_eur_cents
    original = config.original_price_eur_cents

    if original is None:
        base_minor = base
        discount = None
    elif original <= base:
        raise ValueError("original_price_eur_cents must be greater than base_price_eur_cents")
    else:
        base_minor = original
        discount = DiscountRule(
            kind=DiscountKind.FIXED_AMOUNT,
            value=original - base,
            currency="EUR",
            channels=config.channels,
            provenance_ref=f"superadmin/{config.package_key}",
        )

    return CommercialOfferingDocument(
        package_key=config.package_key,
        price_version=price_version,
        entitlement_version_id=entitlement_version_id,
        display_name=LocalizedText(default_en=config.display_name),
        description=LocalizedText(default_en=config.description),
        features=tuple(LocalizedText(default_en=f) for f in config.features),
        visibility=Visibility.PUBLIC,
        purchasable=base > 0,
        tax_treatment=TaxTreatment.EXCLUSIVE,
        offers=(
            PriceOffer(
                billing_interval=config.billing_interval,
                currency="EUR",
                base_price_minor=base_minor,
                discount=discount,
                channels=config.channels,
                purchasable=base > 0,
            ),
        ),
        eligibility=PurchaseEligibility(one_active_purchase_per_account=True),
        simorgh_usage_tariff=config.simorgh_usage_tariff,
        provenance_ref=f"superadmin/{config.package_key}",
    )


__all__ = [
    "DEFAULT_PROFILE_IDS",
    "DerivedUsage",
    "PackageConfig",
    "build_commercial_offering",
    "build_entitlement_document",
    "derive_usage",
]
