"""The canonical Free package, version 2 — Owner-approved 2026-08-02.

Free v1 is not edited. It stays published, digest-intact and resolvable, so a
reservation settled under it can still be explained by the document that was in
force when it was created. v2 is a new immutable version, and publishing it
closes v1 in the same transaction — never two effective versions, never a
destructive replacement.

What changed from v1, and why
-----------------------------
v1 set ``unlisted_profile_policy = "allow"`` because the Owner had approved
numbers for two tiers only, and denying the rest would have removed working
tiers from every Free account on the day it deployed. Those decisions are now
made, so v2 carries the complete inventory and flips the policy to ``deny``.
That is the intended end state: a profile that nobody has decided about is not
free by accident, and a newly admitted engine cannot become free merely by
appearing in the catalogue.

The inactive profiles are absent rather than listed-with-zero. Absent means the
package has never granted them; a zero limit would mean the package grants them
and the allowance happens to be empty. Only the first survives a future
catalogue activation without becoming a silent grant.

Eco is exempt commercially, not exempt from control
---------------------------------------------------
``metering="exempt"`` removes Eco from the Compute Unit and provider-cost
windows — it runs on the local runtime and there is no supplier invoice behind
it. It removes nothing else. Eco still takes one of the two account-wide
concurrency slots, still writes ledger evidence, still resolves through the
same authenticated, tenant-scoped path, and still has no per-profile request
limit only because none was approved. Zero-cost is an accounting fact;
uncapped-by-tier is a commercial decision. Neither is permission to skip
authentication, isolation, capacity limits or abuse controls.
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

FREE_V2_ENTITLEMENT_VERSION: Final[int] = 2

#: Read from the authoritative catalogue, never guessed. The module-level test
#: asserts each of these resolves to an ENABLED profile in
#: ``profiles.v1.json`` — so a renamed or retired id fails the suite instead of
#: silently entitling nothing.
PROFILE_ECO: Final[str] = "eco.v01"
PROFILE_PIROUZ_V20: Final[str] = "pirouz.v20"
PROFILE_HOMA: Final[str] = "homa"

#: Present in the catalogue, state=inactive. Deliberately NOT entitled, and
#: named here only so a test can assert their absence — inferring entitlement
#: from a shared name or a higher version number is exactly the mistake the
#: deny policy exists to prevent.
PROFILE_PIROUZ_V30_INACTIVE: Final[str] = "pirouz.v30"
PROFILE_HOMA_V09_INACTIVE: Final[str] = "homa.v09"

#: The approved Vision policy, applied identically to both admitted vision
#: tiers. Both windows bind simultaneously: the 12-hour limit shapes bursts and
#: the 24-hour limit caps the day, and one without the other permits twice the
#: intended volume depending only on when the first request lands.
_VISION_LIMITS: Final[tuple[RollingRequestLimit, ...]] = (
    RollingRequestLimit(window_seconds=TWELVE_HOURS_SECONDS, max_requests=1),
    RollingRequestLimit(window_seconds=TWENTY_FOUR_HOURS_SECONDS, max_requests=2),
)


FREE_V2_DOCUMENT: Final[EntitlementDocument] = EntitlementDocument(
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
    # The end state v1 deferred. Anything not listed above is refused.
    unlisted_profile_policy="deny",
    profile_request_limits={
        # Eco: no approved per-tier limit. Empty tuple, not absent — under the
        # deny policy an unlisted profile is refused entirely, so the profile
        # must be listed and simply carry no request window.
        PROFILE_ECO: (),
        PROFILE_AMOUR: (RollingRequestLimit(window_seconds=SIX_HOURS_SECONDS, max_requests=12),),
        PROFILE_ALPHA: (
            RollingRequestLimit(window_seconds=SIX_HOURS_SECONDS, max_requests=3),
            RollingRequestLimit(window_seconds=TWENTY_FOUR_HOURS_SECONDS, max_requests=12),
        ),
        PROFILE_PIROUZ_V20: _VISION_LIMITS,
        PROFILE_HOMA: _VISION_LIMITS,
    },
    # Commercial metering, per profile. Absent = metered.
    profile_metering={PROFILE_ECO: ProfileMetering.EXEMPT},
    compute_units=ComputeUnitAllowance(
        window_seconds=TWENTY_FOUR_HOURS_SECONDS, max_units=100, carry_over=False
    ),
    # Account-wide, and Eco occupies one too. Tabs and devices are not separate
    # budgets; a limit a second browser tab resets is not a limit.
    concurrency=ConcurrencyAllowance(max_active_requests=2),
    provider_cost=ProviderCostCeiling(
        window_seconds=THIRTY_DAYS_SECONDS,
        target_micro_usd=2_000_000,  # EUR 2.00
        hard_ceiling_micro_usd=3_000_000,  # EUR 3.00
        compute_unit_micro_usd=PRICING_POLICY_V1.compute_unit_micro_usd,
    ),
    active_context_tokens=32_768,
    #: The exact pricing policy this document's cost arithmetic assumes.
    pricing_policy_version=PRICING_POLICY_V1_VERSION,
    file_storage_bytes=None,
    indexed_project_tokens=None,
    agent_limits=None,
    vision_limits=None,
    upgrade_available=True,
)

FREE_V2_DIGEST: Final[str] = document_digest(FREE_V2_DOCUMENT)

#: Every enabled catalogue profile must be either entitled or deliberately
#: excluded here. Asserted by a test, so adding a profile to the catalogue
#: fails the suite rather than quietly landing outside anybody's decision.
DELIBERATELY_NOT_ENTITLED: Final[tuple[str, ...]] = (
    PROFILE_PIROUZ_V30_INACTIVE,
    PROFILE_HOMA_V09_INACTIVE,
)


__all__ = [
    "DELIBERATELY_NOT_ENTITLED",
    "FREE_V2_DIGEST",
    "FREE_V2_DOCUMENT",
    "FREE_V2_ENTITLEMENT_VERSION",
    "PROFILE_ECO",
    "PROFILE_HOMA",
    "PROFILE_HOMA_V09_INACTIVE",
    "PROFILE_PIROUZ_V20",
    "PROFILE_PIROUZ_V30_INACTIVE",
]
