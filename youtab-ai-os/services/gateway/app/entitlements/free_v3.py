"""The canonical Free package, version 3 — Owner-approved 2026-08-15.

Free v2 is not edited. It stays published, digest-intact and resolvable, so a
reservation settled under it is still explained by the document that was in
force. v3 is a new immutable version; publishing it closes v2 in one
transaction.

What changed from v2
--------------------
The monthly provider-cost ceiling moves from EUR 2.00 target / EUR 3.00 hard to
**EUR 0.75 target / EUR 1.00 hard**. A Free account may therefore spend at most
EUR 1.00 of paid-provider cost in any rolling 30 days; automatic routing may
start preferring cheaper eligible tiers at EUR 0.75.

Everything else is unchanged from v2: the per-profile rolling request limits
(Amour 12/6h, Alpha 3/6h + 12/24h, Vision 1/12h + 2/24h), the 100-CU daily
budget, the account-wide concurrency of 2, Eco's commercial exemption, and the
deny policy for unlisted profiles.
"""

from __future__ import annotations

from typing import Final

from app.usage.pricing import PRICING_POLICY_V1, PRICING_POLICY_V1_VERSION

from .contracts import (
    SIX_HOURS_SECONDS,
    THIRTY_DAYS_SECONDS,
    TWELVE_HOURS_SECONDS,
    TWENTY_FOUR_HOURS_SECONDS,
    ComputeUnitAllowance,
    ConcurrencyAllowance,
    EntitlementDocument,
    ProfileMetering,
    ProviderCostCeiling,
    RollingRequestLimit,
    document_digest,
)
from .free_v1 import FREE_PACKAGE_KEY, FREE_PACKAGE_PUBLIC_NAME, PROFILE_ALPHA, PROFILE_AMOUR
from .free_v2 import PROFILE_ECO, PROFILE_HOMA, PROFILE_PIROUZ_V20

FREE_V3_ENTITLEMENT_VERSION: Final[int] = 3

#: The approved Vision policy, identical to Free v2: the 12-hour limit shapes
#: bursts and the 24-hour limit caps the day.
_VISION_LIMITS: Final[tuple[RollingRequestLimit, ...]] = (
    RollingRequestLimit(window_seconds=TWELVE_HOURS_SECONDS, max_requests=1),
    RollingRequestLimit(window_seconds=TWENTY_FOUR_HOURS_SECONDS, max_requests=2),
)

#: The Owner-approved monthly Free ceiling, 2026-08-15. One euro.
FREE_V3_TARGET_MICRO_EUR: Final[int] = 750_000  # EUR 0.75
FREE_V3_HARD_CEILING_MICRO_EUR: Final[int] = 1_000_000  # EUR 1.00


FREE_V3_DOCUMENT: Final[EntitlementDocument] = EntitlementDocument(
    schema_version="1.1",
    package_key=FREE_PACKAGE_KEY,
    public_name=FREE_PACKAGE_PUBLIC_NAME,
    allowed_profile_ids=(
        PROFILE_ECO,
        PROFILE_AMOUR,
        PROFILE_ALPHA,
        PROFILE_PIROUZ_V20,
        PROFILE_HOMA,
    ),
    unlisted_profile_policy="deny",
    profile_request_limits={
        PROFILE_ECO: (),
        PROFILE_AMOUR: (RollingRequestLimit(window_seconds=SIX_HOURS_SECONDS, max_requests=12),),
        PROFILE_ALPHA: (
            RollingRequestLimit(window_seconds=SIX_HOURS_SECONDS, max_requests=3),
            RollingRequestLimit(window_seconds=TWENTY_FOUR_HOURS_SECONDS, max_requests=12),
        ),
        PROFILE_PIROUZ_V20: _VISION_LIMITS,
        PROFILE_HOMA: _VISION_LIMITS,
    },
    profile_metering={PROFILE_ECO: ProfileMetering.EXEMPT},
    compute_units=ComputeUnitAllowance(
        window_seconds=TWENTY_FOUR_HOURS_SECONDS, max_units=100, carry_over=False
    ),
    concurrency=ConcurrencyAllowance(max_active_requests=2),
    provider_cost=ProviderCostCeiling(
        window_seconds=THIRTY_DAYS_SECONDS,
        target_micro_usd=FREE_V3_TARGET_MICRO_EUR,
        hard_ceiling_micro_usd=FREE_V3_HARD_CEILING_MICRO_EUR,
        compute_unit_micro_usd=PRICING_POLICY_V1.compute_unit_micro_usd,
    ),
    active_context_tokens=32_768,
    pricing_policy_version=PRICING_POLICY_V1_VERSION,
    file_storage_bytes=None,
    indexed_project_tokens=None,
    agent_limits=None,
    vision_limits=None,
    upgrade_available=True,
)

FREE_V3_DIGEST: Final[str] = document_digest(FREE_V3_DOCUMENT)


__all__ = [
    "FREE_V3_DIGEST",
    "FREE_V3_DOCUMENT",
    "FREE_V3_ENTITLEMENT_VERSION",
    "FREE_V3_HARD_CEILING_MICRO_EUR",
    "FREE_V3_TARGET_MICRO_EUR",
]
