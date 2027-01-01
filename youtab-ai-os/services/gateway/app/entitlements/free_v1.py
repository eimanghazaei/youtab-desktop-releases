"""The canonical Free package, version 1 — Owner-approved 2026-08-02.

Free is a *policy*, not a subscription. There is deliberately no Free row per
account: an account with no verified paid package resolves to this document,
which means Free works for every existing account the moment the migration
lands and cannot be broken by a missing, stale or half-written subscription row.
Requiring a Free subscription per account would make "the row is missing" a
state with no defined behaviour — and the two behaviours anyone reaches for
there, 403 and unlimited, are the two worst possible answers.

Every number below comes from
``docs/policy/YOUTAB_USAGE_CONTEXT_STORAGE_AND_PLAN_POLICY_v1.md`` §4 and
``docs/policy/YOUTAB_CONTEXT_BUDGET_PROMPT_CACHE_COST_CONTROL_v1.md`` §3.

Naming
------
The policy documents were written when these tiers were called ``Aria v0.3``
and ``Ario v0.6``. The shipped public names are **Amour v0.3** and **Alpha
v0.6**, and the logical profile ids ``amour.v03`` / ``alpha.v06`` already exist
in the profile catalogue. The historical names are recorded in
:data:`SUPERSEDED_PROFILE_NAMES` for audit only — they are not tiers, not
aliases and not resolvable, because a second name for one identity is a second
identity as soon as anything keys on it.

Why this version does not deny unlisted tiers
---------------------------------------------
The Owner has approved Free numbers for exactly two tiers. Free accounts today
can also reach Eco v.01, Homa, Pirouz v2.0 and the other admitted branded
tiers, and no Owner decision has revoked them. A first governed version that
listed two profiles and denied the rest would remove those tiers from every
Free account on the day it deployed — a product change wearing a quota
change's clothes. So ``unlisted_profile_policy`` is ``allow`` here: the two
governed tiers get their approved rolling limits, everything else keeps
today's behaviour and stays bounded by the aggregate Compute Unit allowance,
the concurrency limit and the rolling provider-cost ceiling.

Flipping this to ``deny`` is a one-field change in a Free v2 document, and it
should happen the moment per-tier numbers exist. See
:data:`PENDING_OWNER_DECISIONS`.
"""

from __future__ import annotations

from typing import Final

from .contracts import (
    SIX_HOURS_SECONDS,
    THIRTY_DAYS_SECONDS,
    TWENTY_FOUR_HOURS_SECONDS,
    ComputeUnitAllowance,
    ConcurrencyAllowance,
    EntitlementDocument,
    ProviderCostCeiling,
    RollingRequestLimit,
    document_digest,
)

FREE_PACKAGE_KEY: Final[str] = "free"
FREE_PACKAGE_PUBLIC_NAME: Final[str] = "Free"
FREE_ENTITLEMENT_VERSION: Final[int] = 1

#: The pricing weights this document's cost arithmetic assumes. Versioned
#: separately from the entitlement so a price change does not silently
#: re-interpret a published allowance.
FREE_PRICING_POLICY_VERSION: Final[str] = "youtab-pricing-2026-08-02.v1"

PROFILE_AMOUR: Final[str] = "amour.v03"
PROFILE_ALPHA: Final[str] = "alpha.v06"

#: Audit-only. Historical policy names for the two governed tiers. Present so a
#: reader of the 2026-07 policy documents can connect them to the shipped
#: identities; deliberately NOT a lookup table, and never exposed publicly.
SUPERSEDED_PROFILE_NAMES: Final[dict[str, str]] = {
    "Aria v0.3": PROFILE_AMOUR,
    "Ario v0.6": PROFILE_ALPHA,
}

#: Decisions this version could not make for itself. Surfaced as data rather
#: than left in a commit message so the gap is greppable and testable.
PENDING_OWNER_DECISIONS: Final[tuple[str, ...]] = (
    "Free per-tier rolling limits for Eco v.01, Homa, Pirouz v2.0 and the other "
    "admitted branded tiers. Until approved, Free v1 leaves them ungoverned by "
    "tier and bounded only by the aggregate CU, concurrency and cost limits.",
    "Pirouz Vision Free limits. The source policy records a genuine conflict "
    "(3 per 12h vs 2 per day) and offers Option A (1 per rolling 12h, 2 per "
    "rolling 24h) or Option B (3 per rolling 12h, 6 per rolling 24h). Neither "
    "is implemented here; implementing one would be choosing for the Owner.",
    "Paid package numbers for Pro, Business and Enterprise. No versioned "
    "entitlement record exists for any of them, and a paid subscription "
    "without one fails closed rather than inventing an allowance.",
)


FREE_V1_DOCUMENT: Final[EntitlementDocument] = EntitlementDocument(
    package_key=FREE_PACKAGE_KEY,
    public_name=FREE_PACKAGE_PUBLIC_NAME,
    allowed_profile_ids=(PROFILE_AMOUR, PROFILE_ALPHA),
    # See the module docstring: `allow` preserves every currently reachable
    # tier. It is not a permissive default, it is a deliberate no-revocation
    # guarantee for the one version that introduces tier governance.
    unlisted_profile_policy="allow",
    profile_request_limits={
        # Amour v0.3 — daily, lightweight text work.
        PROFILE_AMOUR: (RollingRequestLimit(window_seconds=SIX_HOURS_SECONDS, max_requests=12),),
        # Alpha v0.6 — coding and harder text work. Two windows, and both bind:
        # the 6-hour limit shapes bursts, the 24-hour limit caps the day. Three
        # per 6h would otherwise permit twelve per day only by coincidence of
        # when the windows are entered.
        PROFILE_ALPHA: (
            RollingRequestLimit(window_seconds=SIX_HOURS_SECONDS, max_requests=3),
            RollingRequestLimit(window_seconds=TWENTY_FOUR_HOURS_SECONDS, max_requests=12),
        ),
    },
    compute_units=ComputeUnitAllowance(
        window_seconds=TWENTY_FOUR_HOURS_SECONDS,
        max_units=100,
        carry_over=False,
    ),
    # Two, and account-wide. Tabs and devices are not separate budgets; a limit
    # that a second browser tab resets is not a limit.
    concurrency=ConcurrencyAllowance(max_active_requests=2),
    provider_cost=ProviderCostCeiling(
        window_seconds=THIRTY_DAYS_SECONDS,
        # EUR 2.00 — where automatic routing may start preferring cheaper
        # eligible tiers. An explicitly chosen tier is still honoured here.
        target_micro_usd=2_000_000,
        # EUR 3.00 — where no paid-provider request may start. Headroom for
        # settlement lag and estimation error, never extra allowance.
        hard_ceiling_micro_usd=3_000_000,
        # EUR 0.0005 per Compute Unit. 100 CU/day x 30 days = EUR 1.50/month,
        # which is what leaves the EUR 2.00 target reachable in normal use.
        compute_unit_micro_usd=500,
    ),
    # 32K is the Free ceiling. The Context Budgeter still sends the smallest
    # context that answers the turn — a greeting must not cost 32K tokens.
    active_context_tokens=32_768,
    # No approved Free numbers yet; None is "no policy", not "zero".
    file_storage_bytes=None,
    indexed_project_tokens=None,
    agent_limits=None,
    vision_limits=None,
    # Honest today: there is a paid checkout flow, so the structured limit
    # response may offer it.
    upgrade_available=True,
)

#: Computed once at import. A migration seeds this alongside the document, and
#: a test asserts the stored row still matches — which is what makes the
#: "historical versions are immutable" claim checkable rather than asserted.
FREE_V1_DIGEST: Final[str] = document_digest(FREE_V1_DOCUMENT)


__all__ = [
    "FREE_ENTITLEMENT_VERSION",
    "FREE_PACKAGE_KEY",
    "FREE_PACKAGE_PUBLIC_NAME",
    "FREE_PRICING_POLICY_VERSION",
    "FREE_V1_DIGEST",
    "FREE_V1_DOCUMENT",
    "PENDING_OWNER_DECISIONS",
    "PROFILE_ALPHA",
    "PROFILE_AMOUR",
    "SUPERSEDED_PROFILE_NAMES",
]
