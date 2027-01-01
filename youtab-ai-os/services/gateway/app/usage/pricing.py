"""Versioned pricing policy — what usage costs, in integer micro-EUR.

Separate authority from entitlements
------------------------------------
An entitlement says how much an account may spend. A pricing policy says what
things cost. They change for different reasons on different schedules: a
provider raises a token price without any package's allowance moving, and a
package's allowance changes without any token price moving. Merging them would
mean republishing every package to record a supplier's price change, and would
make it impossible to answer "what did this cost under the rates in force when
it ran" — which is the question every settlement dispute reduces to.

So a reservation binds BOTH versions at the moment it is created, and
settlement reads them from the reservation rather than resolving them again.
Publishing a new price mid-request cannot retroactively reprice work already
under way.

Internal, not public
--------------------
This document prices engine tokens, so it names engine ids. That is why it is
an internal surface: it is read by settlement and by the Owner-only domain
services, and never serialized into a user-facing response. The public
surfaces — the entitlement document and, later, the pricing page — carry
logical profile identities and product prices, never an engine id or a
supplier rate.

Integers only
-------------
Every rate is micro-EUR per million tokens, and every computed amount is
micro-EUR. There is no float on this path. ``0.1 + 0.2 != 0.3``, and a cost
ceiling compared with ``>=`` against an accumulated float is a ceiling that
drifts in whichever direction the rounding happened to go.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import ProviderUsage

#: Rates are quoted per million tokens so that realistic supplier prices are
#: exact integers rather than fractions rounded into a per-token unit.
MICRO_EUR = int
TOKENS_PER_RATE_UNIT: Final[int] = 1_000_000

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]


class PricingContractError(ValueError):
    """A pricing document is not valid. Carries no account data."""


class _Frozen(BaseModel):
    """Immutable and extra-forbidding — the mass-assignment control.

    A rate table arriving from a database row or an Owner payload cannot
    introduce a field the code does not know about, so a typo'd or injected key
    is a refusal rather than a silently ignored price.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


class EngineRates(_Frozen):
    """What one engine charges, in micro-EUR per million tokens/units.

    Cached and uncached input are separate rates because that is the entire
    point of prompt caching: pricing a hit as a miss overcharges, and pricing a
    miss as a hit understates cost against a hard ceiling that exists to stop
    a runaway bill.
    """

    input_uncached_per_mtok: NonNegativeInt
    input_cached_per_mtok: NonNegativeInt
    output_per_mtok: NonNegativeInt
    reasoning_per_mtok: NonNegativeInt = 0
    image_per_unit: NonNegativeInt = 0
    audio_per_unit: NonNegativeInt = 0
    file_processing_per_unit: NonNegativeInt = 0
    tool_call_per_unit: NonNegativeInt = 0
    agent_step_per_unit: NonNegativeInt = 0

    @model_validator(mode="after")
    def _cached_is_not_dearer_than_uncached(self) -> EngineRates:
        """A cache hit costing more than a miss is a transposed pair.

        Always a data-entry error, and one that silently inverts the incentive
        the cache exists to create — so it is refused rather than published.
        """
        if self.input_cached_per_mtok > self.input_uncached_per_mtok:
            raise PricingContractError(
                "input_cached_per_mtok must not exceed input_uncached_per_mtok"
            )
        return self


class PricingPolicyDocument(_Frozen):
    """One immutable published set of rates."""

    schema_version: Literal["1.0"] = "1.0"

    policy_version: str = Field(min_length=1, max_length=64)

    #: Rates keyed by engine_id. Internal surface — see the module docstring.
    engine_rates: dict[str, EngineRates] = Field(default_factory=dict)

    #: Charged when an operation names an engine this policy has no rate for.
    #: Refusing outright would fail a request for an accounting gap, and
    #: charging zero would make an unpriced engine free — so the default is a
    #: deliberately pessimistic rate that shows up immediately in cost reports.
    fallback_rates: EngineRates

    #: THE conversion between the product's usage language and money. The
    #: entitlement document repeats it for readability; a test asserts the two
    #: agree, so they cannot drift into pricing an account two ways.
    compute_unit_micro_usd: PositiveInt

    #: Multiplier applied to an estimate when reserving, in percent. A
    #: reservation must be pessimistic: under-reserving lets an account exceed
    #: a hard ceiling between reserve and settle, which is the one thing the
    #: ceiling exists to prevent.
    reservation_safety_margin_percent: NonNegativeInt = 25

    provenance_ref: str = Field(min_length=1, max_length=255)

    def rates_for(self, engine_id: str) -> EngineRates:
        return self.engine_rates.get(engine_id, self.fallback_rates)

    def cost_micro_eur(self, usage: ProviderUsage, *, engine_id: str) -> int:
        """Exact integer cost of ``usage`` under this policy.

        Integer arithmetic throughout, with the division last: multiplying
        first and dividing once keeps the result exact to the micro-EUR and
        avoids compounding a rounding error per component. Floor division is
        deliberate and consistently favours the account by at most one
        micro-EUR per component — a bounded, auditable direction.
        """
        r = self.rates_for(engine_id)
        per_token = (
            usage.uncached_input_tokens * r.input_uncached_per_mtok
            + usage.cached_input_tokens * r.input_cached_per_mtok
            + usage.output_tokens * r.output_per_mtok
            + usage.reasoning_tokens * r.reasoning_per_mtok
        )
        per_unit = (
            usage.image_units * r.image_per_unit
            + usage.audio_units * r.audio_per_unit
            + usage.file_processing_units * r.file_processing_per_unit
            + usage.tool_calls * r.tool_call_per_unit
            + usage.agent_steps * r.agent_step_per_unit
        )
        return per_token // TOKENS_PER_RATE_UNIT + per_unit

    def compute_units(self, usage: ProviderUsage, *, engine_id: str) -> int:
        """Cost expressed in the product's usage language.

        Rounds UP: a request that cost anything at all must consume at least
        one Compute Unit, or a long tail of sub-unit requests would be free
        and the 100-CU allowance would not bound anything.
        """
        cost = self.cost_micro_eur(usage, engine_id=engine_id)
        if cost <= 0:
            return 0
        return -(-cost // self.compute_unit_micro_usd)

    def with_safety_margin(self, amount: int) -> int:
        """Pessimistic reservation amount for ``amount``. Rounds up."""
        if amount <= 0:
            return 0
        return -(-(amount * (100 + self.reservation_safety_margin_percent)) // 100)


def canonical_pricing_bytes(document: PricingPolicyDocument) -> bytes:
    """Deterministic serialization: same document, same bytes, every process."""
    payload = document.model_dump(mode="json")
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def pricing_digest(document: PricingPolicyDocument) -> str:
    return hashlib.sha256(canonical_pricing_bytes(document)).hexdigest()


def parse_pricing_document(raw: dict) -> PricingPolicyDocument:
    """Validate a stored policy, refusing rather than coercing.

    A row that no longer parses must fail closed at the resolver, not be
    repaired here into something plausible — the repaired version would decide
    what somebody is charged.
    """
    try:
        return PricingPolicyDocument.model_validate(raw)
    except Exception as error:
        raise PricingContractError(f"pricing document is not valid: {error}") from error


# ---------------------------------------------------------------------------
# The canonical first policy.
# ---------------------------------------------------------------------------

PRICING_POLICY_V1_VERSION: Final[str] = "youtab-pricing-2026-08-02.v1"

#: Rates are the published list prices for the engines currently admitted, in
#: micro-EUR per million tokens. They are supplier facts, not Youtab prices,
#: and they live here rather than in an adapter so that a supplier price change
#: is one published version rather than a code deploy.
PRICING_POLICY_V1: Final[PricingPolicyDocument] = PricingPolicyDocument(
    policy_version=PRICING_POLICY_V1_VERSION,
    engine_rates={
        # Cheap, high-volume text tier.
        "deepseek.v4_flash": EngineRates(
            input_uncached_per_mtok=280_000,
            input_cached_per_mtok=28_000,
            output_per_mtok=420_000,
            reasoning_per_mtok=420_000,
        ),
        # Reasoning/coding tier.
        "deepseek.v4_pro": EngineRates(
            input_uncached_per_mtok=550_000,
            input_cached_per_mtok=55_000,
            output_per_mtok=2_190_000,
            reasoning_per_mtok=2_190_000,
        ),
        # Local runtime: no supplier invoice. Zero here is a measured fact
        # about cost, NOT an exemption — Eco's commercial exemption is an
        # entitlement decision and lives in the entitlement document.
        "ollama.qwen3_5_9b": EngineRates(
            input_uncached_per_mtok=0, input_cached_per_mtok=0, output_per_mtok=0
        ),
    },
    # Deliberately dearer than any real engine: an unpriced engine must be
    # visible in cost reports immediately, not quietly cheap.
    fallback_rates=EngineRates(
        input_uncached_per_mtok=3_000_000,
        input_cached_per_mtok=3_000_000,
        output_per_mtok=10_000_000,
        reasoning_per_mtok=10_000_000,
        image_per_unit=10_000,
        audio_per_unit=10_000,
        file_processing_per_unit=10_000,
        tool_call_per_unit=1_000,
        agent_step_per_unit=1_000,
    ),
    # EUR 0.0005 — the Owner-approved calibration. Must equal the referenced
    # entitlement's provider_cost.compute_unit_micro_usd; asserted by a test.
    compute_unit_micro_usd=500,
    reservation_safety_margin_percent=25,
    provenance_ref="owner/context-budget-cost-control-policy-v1-2026-08-02",
)

PRICING_POLICY_V1_DIGEST: Final[str] = pricing_digest(PRICING_POLICY_V1)


__all__ = [
    "PRICING_POLICY_V1",
    "PRICING_POLICY_V1_DIGEST",
    "PRICING_POLICY_V1_VERSION",
    "TOKENS_PER_RATE_UNIT",
    "EngineRates",
    "PricingContractError",
    "PricingPolicyDocument",
    "canonical_pricing_bytes",
    "parse_pricing_document",
    "pricing_digest",
]
