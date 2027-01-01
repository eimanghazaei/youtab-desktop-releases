"""The commercial offering document — what a customer pays, and under what terms.

A different authority from the internal usage-pricing policy
------------------------------------------------------------
``app.usage.pricing`` prices *supplier consumption*: micro-EUR per million
tokens, Compute Unit conversion, reservation safety margin. It is internal, it
names engine ids, and it is never serialized to a user.

This module prices *the product*: what Free, Pro, Team, Business and Enterprise
cost, in what currency, on which billing interval, through which sales channel,
with what discount. It is public, it names no engine and no provider, and it
has its own version lifecycle.

Conflating the two is the mistake this separation exists to prevent. A supplier
raising a token price must not move a published customer price; a marketing
discount must not change what a settlement cost. They meet in exactly one
place: a commercial version names the entitlement version a purchase grants,
and that entitlement names the usage-pricing policy its arithmetic assumes.

Money is integer minor units, and the currency travels with it
--------------------------------------------------------------
EUR 49.00 is ``4900`` with ``currency="EUR"``. There is no float on this path
for the same reason there is none on the usage path: ``0.1 + 0.2 != 0.3``, and a
discount computed in binary floating point produces a final price that differs
by a cent depending on the order of operations. An amount without its currency
is not an amount, so the two are never separated — and a fixed-amount discount
in a different currency from the offer it discounts is refused rather than
converted at some rate nobody published.

Immutable, digest-checked, one effective version
------------------------------------------------
Exactly the shape ``package_entitlement_versions`` and
``pricing_policy_versions`` already use, for exactly the same reason: a purchase
made last week was made at the price published last week, and that has to stay
readable after the price changes. Correcting an offering means publishing the
next version, never editing a published one.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CommerceContractError(ValueError):
    """A commercial document is not valid. Carries no account data."""


class _Frozen(BaseModel):
    """Immutable and extra-forbidding — the mass-assignment control.

    A document arriving from a database row or an Admin payload cannot
    introduce a field the code does not know about, so an injected
    ``discount_percent`` or ``final_price`` key is a refusal rather than a
    silently ignored (or silently honoured) instruction.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


class BillingInterval(StrEnum):
    """How often the customer is charged. Not a display string."""

    MONTHLY = "monthly"
    ANNUAL = "annual"
    #: A single charge. Present because seat top-ups and lifetime offerings are
    #: real shapes, and a two-value enum would force the third to be faked.
    ONE_TIME = "one_time"


class Channel(StrEnum):
    """Where a purchase happens. Deliberately NOT interchangeable.

    Each channel verifies payment differently — a webhook, an App Store
    transaction, a Play purchase token — and each has its own product
    identifiers, refund semantics and restoration rules. Treating them as one
    is how a client-reported "purchase succeeded" turns into an entitlement.
    """

    WEB = "web"
    DESKTOP = "desktop"
    IOS = "ios"
    ANDROID = "android"


class Visibility(StrEnum):
    """Whether the offering appears on a storefront listing.

    Distinct from purchasability: an offering can be listed and not buyable
    ("contact sales"), or buyable and unlisted (a direct link for a migration
    cohort). Collapsing them loses one of the two.
    """

    PUBLIC = "public"
    UNLISTED = "unlisted"
    HIDDEN = "hidden"


class DiscountKind(StrEnum):
    PERCENTAGE = "percentage"
    FIXED_AMOUNT = "fixed_amount"


class TaxTreatment(StrEnum):
    """How the published price relates to tax. Metadata, not a tax engine.

    The number a customer sees depends on whether tax is already inside it, and
    that is a property of the published offering rather than something a
    checkout should infer from a country code.
    """

    EXCLUSIVE = "exclusive"
    INCLUSIVE = "inclusive"
    REVERSE_CHARGE = "reverse_charge"
    NOT_APPLICABLE = "not_applicable"


#: Currencies this system will publish a price in, with their minor-unit
#: exponent. An allowlist rather than a lookup: minor units differ (JPY has
#: none, KWD has three) and guessing "two" for an unknown code would misprice
#: by a factor of a hundred. An unlisted currency is refused, not assumed.
SUPPORTED_CURRENCIES: Final[dict[str, int]] = {"EUR": 2, "USD": 2, "GBP": 2}

#: The absolute ceiling on a percentage discount, in basis points. 100% is not
#: a policy preference — beyond it the "discount" exceeds the price and the
#: merchant is paying the customer, which is a bug in every case where it has
#: ever appeared.
MAX_DISCOUNT_BASIS_POINTS: Final[int] = 10_000

#: English is the default everywhere: package names, descriptions, checkout and
#: subscription management. A missing translation falls back HERE, never to an
#: arbitrary other locale and never to provider text.
DEFAULT_LOCALE: Final[str] = "en"

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]


class LocalizedText(_Frozen):
    """English, plus optional translations. The fallback is the whole point.

    ``default_en`` is required and non-empty so there is always something to
    render. A locale with no translation resolves to English rather than to an
    empty string, a key, or whichever other language happens to be present —
    each of which has shipped in some product as a "translation".
    """

    default_en: str = Field(min_length=1, max_length=512)
    #: BCP-47-ish: "fa", "nl", "pt-BR". Constrained so a locale key cannot be
    #: an arbitrary string used as a smuggling channel.
    translations: dict[str, str] = Field(default_factory=dict, max_length=64)

    @model_validator(mode="after")
    def _translations_are_well_formed(self) -> LocalizedText:
        for locale, text in self.translations.items():
            if not _LOCALE_OK(locale):
                raise CommerceContractError(f"{locale!r} is not a valid locale tag")
            if not text or len(text) > 512:
                raise CommerceContractError(f"translation for {locale!r} is empty or too long")
            if locale == DEFAULT_LOCALE:
                # Two English strings, one of which silently wins. Always a
                # mistake, and an invisible one once published.
                raise CommerceContractError("English belongs in default_en, not in translations")
        return self

    def resolve(self, locale: str | None) -> str:
        """The text for ``locale``, falling back to English.

        Tries the exact tag, then the bare language ("pt" for "pt-BR"), then
        English. Never returns an empty string.
        """
        if not locale:
            return self.default_en
        if locale in self.translations:
            return self.translations[locale]
        language = locale.split("-", 1)[0]
        return self.translations.get(language, self.default_en)


def _LOCALE_OK(tag: str) -> bool:  # noqa: N802 - reads as the predicate it is
    if not (2 <= len(tag) <= 5):
        return False
    parts = tag.split("-")
    if len(parts) > 2:
        return False
    if not (parts[0].isalpha() and parts[0].islower() and len(parts[0]) == 2):
        return False
    return not (
        len(parts) == 2 and not (parts[1].isalpha() and parts[1].isupper() and len(parts[1]) == 2)
    )


class DiscountRule(_Frozen):
    """One scheduled reduction, scoped as narrowly as it is configured.

    Scope comes free from where the rule lives: it sits on ONE price offer,
    which is itself one (billing interval, currency) pair on one package. So a
    rule is package-specific, interval-specific and currency-specific by
    construction rather than by three fields that could disagree with each
    other. ``channels`` narrows it further where a promotion applies to web but
    not to an app store.
    """

    kind: DiscountKind
    #: Basis points for PERCENTAGE (2500 = 25.00%); minor units for
    #: FIXED_AMOUNT. Basis points rather than whole percent because 12.5% is an
    #: ordinary promotion and a whole-percent field would force rounding a
    #: published price.
    value: PositiveInt
    #: FIXED_AMOUNT only, and it must equal the offer's currency. A percentage
    #: has no currency; carrying one would invite exactly the mismatch this
    #: refuses.
    currency: str | None = None
    #: The schedule. NULL start means "from publication"; NULL end means "until
    #: superseded". Both are absolute instants, compared against the database
    #: clock — never a calendar day in an unstated timezone.
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    #: Empty means every channel the offer supports.
    channels: tuple[Channel, ...] = ()
    label: LocalizedText | None = None
    provenance_ref: str = Field(min_length=1, max_length=255)

    @model_validator(mode="after")
    def _rule_is_coherent(self) -> DiscountRule:
        if self.kind is DiscountKind.PERCENTAGE:
            if self.currency is not None:
                raise CommerceContractError("a percentage discount must not name a currency")
            if self.value > MAX_DISCOUNT_BASIS_POINTS:
                raise CommerceContractError(
                    f"a percentage discount may not exceed {MAX_DISCOUNT_BASIS_POINTS} basis points"
                )
        else:
            if not self.currency:
                raise CommerceContractError("a fixed-amount discount must name its currency")
            if self.currency not in SUPPORTED_CURRENCIES:
                raise CommerceContractError(f"{self.currency!r} is not a supported currency")
        if self.starts_at is not None and self.starts_at.tzinfo is None:
            raise CommerceContractError("starts_at must carry a timezone")
        if self.ends_at is not None and self.ends_at.tzinfo is None:
            raise CommerceContractError("ends_at must carry a timezone")
        if (
            self.starts_at is not None
            and self.ends_at is not None
            and self.ends_at <= self.starts_at
        ):
            raise CommerceContractError("a discount window must end after it starts")
        if len(set(self.channels)) != len(self.channels):
            raise CommerceContractError("a discount lists a channel twice")
        return self

    def applies_at(self, at: datetime, *, channel: Channel | None) -> bool:
        """Whether this rule is live at ``at`` for ``channel``.

        Inclusive of the start instant and exclusive of the end, so a window
        that ends where the next begins has no overlap and no gap.
        """
        if self.starts_at is not None and at < self.starts_at:
            return False
        if self.ends_at is not None and at >= self.ends_at:
            return False
        return not (self.channels and channel is not None and channel not in self.channels)


class PriceOffer(_Frozen):
    """One purchasable price point: an interval, a currency, and its channels."""

    billing_interval: BillingInterval
    currency: str = Field(min_length=3, max_length=3)
    #: The published, undiscounted price in minor units. This is the number a
    #: storefront strikes through when a discount is live — and the only number
    #: it may present as "was".
    base_price_minor: NonNegativeInt
    discount: DiscountRule | None = None
    #: Which platforms may complete a purchase of this offer. Non-empty: an
    #: offer nobody can buy anywhere is a hidden offering, expressed by
    #: ``purchasable`` rather than by an empty channel list.
    channels: tuple[Channel, ...]
    purchasable: bool = True
    #: Store-side identifiers, per channel — an App Store product id, a Play
    #: SKU, a payment-provider price id. Configuration, not a price: the amount
    #: charged is still the one published here, and a channel with no
    #: identifier simply cannot complete a purchase until a version supplies
    #: one.
    external_product_refs: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _offer_is_coherent(self) -> PriceOffer:
        if self.currency not in SUPPORTED_CURRENCIES:
            raise CommerceContractError(f"{self.currency!r} is not a supported currency")
        if not self.channels:
            raise CommerceContractError("an offer must name at least one channel")
        if len(set(self.channels)) != len(self.channels):
            raise CommerceContractError("an offer lists a channel twice")
        for key, value in self.external_product_refs.items():
            if key not in {c.value for c in Channel}:
                raise CommerceContractError(f"{key!r} is not a channel")
            # Bounded because these are stored inside a digested document that
            # an Admin payload can populate: an unbounded value is a payload
            # bomb wearing a store identifier's name.
            if not value or len(value) > 255:
                raise CommerceContractError(
                    f"the store product reference for {key!r} is empty or too long"
                )
        discount = self.discount
        if discount is not None:
            if discount.kind is DiscountKind.FIXED_AMOUNT:
                if discount.currency != self.currency:
                    raise CommerceContractError(
                        "a fixed-amount discount must be in the same currency as its offer"
                    )
                if discount.value > self.base_price_minor:
                    # A negative price is not a discount. Clamping silently
                    # would hide a data-entry error behind a free product.
                    raise CommerceContractError(
                        "a fixed-amount discount may not exceed the base price"
                    )
            unknown = set(discount.channels) - set(self.channels)
            if unknown:
                raise CommerceContractError(
                    "a discount names channels the offer does not support: "
                    + ", ".join(sorted(c.value for c in unknown))
                )
        return self


class PurchaseEligibility(_Frozen):
    """Who may buy this, and how much of it.

    Seat bounds are here rather than on the offer because they are a property
    of the package: Team is seat-based on every interval and in every currency.
    They are nullable so a package that is not seat-based says so by absence
    rather than by a sentinel.
    """

    #: Always true, and present as a field so the answer is recorded rather
    #: than assumed. No purchase path in this system serves an anonymous caller.
    requires_authenticated_account: Literal[True] = True
    #: One active purchase of this package per billing account.
    one_active_purchase_per_account: bool = True
    min_seats: int | None = Field(default=None, ge=1)
    max_seats: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _seat_bounds_are_coherent(self) -> PurchaseEligibility:
        if (
            self.min_seats is not None
            and self.max_seats is not None
            and self.max_seats < self.min_seats
        ):
            raise CommerceContractError("max_seats must not be below min_seats")
        return self


class SimorghUsageTariff(_Frozen):
    """Customer retail rates in one published commercial offering, not Engine cost."""

    currency: str = Field(min_length=3, max_length=3)
    units_per_major: Annotated[int, Field(gt=0, le=1_000_000_000, strict=True)]
    verified_code_task_units: Annotated[int, Field(gt=0, le=10**15, strict=True)]
    input_per_million_units: Annotated[int, Field(gt=0, le=10**15, strict=True)]
    output_per_million_units: Annotated[int, Field(gt=0, le=10**15, strict=True)]

    @model_validator(mode="after")
    def _valid_precision(self) -> SimorghUsageTariff:
        exponent = SUPPORTED_CURRENCIES.get(self.currency)
        if exponent is None or self.units_per_major not in (10**n for n in range(exponent, 10)):
            raise CommerceContractError("unsupported retail currency or precision")
        return self

    def charge_units(
        self,
        *,
        code_verified: bool,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> int:
        """Charge a verified code task or measured model usage; unknown usage refuses."""
        if not isinstance(code_verified, bool):
            raise CommerceContractError("verified code evidence must be boolean")
        if code_verified:
            if input_tokens != 0 or output_tokens != 0:
                raise CommerceContractError("a code-only task must have measured zero tokens")
            return self.verified_code_task_units
        if (
            input_tokens is None
            or output_tokens is None
            or isinstance(input_tokens, bool)
            or isinstance(output_tokens, bool)
            or input_tokens < 0
            or output_tokens < 0
            or input_tokens + output_tokens == 0
        ):
            raise CommerceContractError("measured non-negative token usage is required")
        numerator = (
            input_tokens * self.input_per_million_units
            + output_tokens * self.output_per_million_units
        )
        return -(-numerator // 1_000_000)


class CommercialOfferingDocument(_Frozen):
    """One published commercial version of one package.

    ``offers`` may be empty ONLY for a package that is not purchasable —
    "contact sales" is a real Enterprise shape, and forcing a price on it would
    mean inventing one. Anything purchasable must carry at least one offer,
    because a purchasable package with no price is a checkout with no amount.
    """

    schema_version: Literal["1.0"] = "1.0"

    package_key: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_]*$")

    #: The commercial price-version reference. Human-stable, distinct from the
    #: row's monotonic version number, and distinct again from the INTERNAL
    #: usage-pricing policy version — three different lifecycles that must
    #: never be read as each other.
    price_version: str = Field(min_length=1, max_length=64)

    #: The exact entitlement version a purchase of this offering grants. A row
    #: identifier rather than a package name: what a customer buys is a
    #: specific published set of limits, and a name would silently re-point at
    #: whatever superseded it.
    entitlement_version_id: str = Field(min_length=1, max_length=64)

    display_name: LocalizedText
    description: LocalizedText
    #: Bounded for the same reason every other collection here is: this
    #: document arrives from an Admin payload and is stored whole.
    features: tuple[LocalizedText, ...] = Field(default=(), max_length=32)

    visibility: Visibility = Visibility.PUBLIC
    #: Package-level purchase availability. Turning this off stops FUTURE
    #: purchases; it revokes nothing already bought, because historical
    #: purchases reference the version they were made under.
    purchasable: bool = True
    storefront_order: NonNegativeInt = 0

    tax_treatment: TaxTreatment = TaxTreatment.EXCLUSIVE
    #: A tax category identifier for whatever calculates tax downstream. Opaque
    #: here on purpose: this document publishes a price and states how tax
    #: relates to it, and does not attempt to be a tax engine.
    tax_category: str | None = Field(default=None, max_length=64)
    tax_notice: LocalizedText | None = None

    offers: tuple[PriceOffer, ...] = Field(default=(), max_length=32)
    eligibility: PurchaseEligibility = PurchaseEligibility()
    simorgh_usage_tariff: SimorghUsageTariff | None = None

    provenance_ref: str = Field(min_length=1, max_length=255)

    @model_validator(mode="after")
    def _offering_is_coherent(self) -> CommercialOfferingDocument:
        if self.purchasable and not self.offers:
            raise CommerceContractError(
                "a purchasable package must publish at least one price offer"
            )
        seen: set[tuple[str, str]] = set()
        for offer in self.offers:
            key = (offer.billing_interval.value, offer.currency)
            if key in seen:
                # Two prices for the same interval and currency: whichever is
                # read first becomes the price, which is not a decision anyone
                # made.
                raise CommerceContractError(f"more than one offer for {key[0]} in {key[1]}")
            seen.add(key)
        if (
            self.simorgh_usage_tariff is not None
            and self.simorgh_usage_tariff.currency not in self.currencies()
        ):
            raise CommerceContractError("Simorgh retail currency must match a published offer")
        return self

    def offer_for(
        self, *, billing_interval: BillingInterval, currency: str, channel: Channel | None = None
    ) -> PriceOffer | None:
        for offer in self.offers:
            if offer.billing_interval is not billing_interval or offer.currency != currency:
                continue
            if channel is not None and channel not in offer.channels:
                continue
            return offer
        return None

    def currencies(self) -> tuple[str, ...]:
        return tuple(sorted({offer.currency for offer in self.offers}))


class PriceQuote(_Frozen):
    """What one offer costs at one instant, on one channel.

    Original and final are separate fields, always both present, because a
    storefront must be able to strike through the original ONLY when a discount
    is genuinely live — and a contract returning one number forces the client to
    decide, which is how a fabricated "was" price appears.
    """

    package_key: str
    billing_interval: BillingInterval
    currency: str
    original_price_minor: int
    final_price_minor: int
    discount_amount_minor: int
    discount_active: bool
    discount_kind: DiscountKind | None = None
    discount_value: int | None = None
    discount_ends_at: datetime | None = None
    tax_treatment: TaxTreatment = TaxTreatment.EXCLUSIVE


def quote_offer(
    offer: PriceOffer,
    *,
    package_key: str,
    at: datetime,
    channel: Channel | None = None,
    tax_treatment: TaxTreatment = TaxTreatment.EXCLUSIVE,
) -> PriceQuote:
    """The authoritative price of ``offer`` at ``at``. Integers throughout.

    The discount is rounded UP — the same direction the usage path rounds, and
    the one that favours the customer by at most one minor unit. Rounding is
    bounded and stated rather than left to whatever the arithmetic happened to
    do, because a cent that moves depending on evaluation order is a cent
    somebody will eventually reconcile.
    """
    if at.tzinfo is None:
        raise CommerceContractError("a quote instant must carry a timezone")
    base = offer.base_price_minor
    discount = offer.discount
    if discount is None or not discount.applies_at(at, channel=channel):
        return PriceQuote(
            package_key=package_key,
            billing_interval=offer.billing_interval,
            currency=offer.currency,
            original_price_minor=base,
            final_price_minor=base,
            discount_amount_minor=0,
            discount_active=False,
            tax_treatment=tax_treatment,
        )

    if discount.kind is DiscountKind.PERCENTAGE:
        amount = -(-base * discount.value // MAX_DISCOUNT_BASIS_POINTS)
    else:
        amount = discount.value
    # The model already refuses a fixed discount above the base price; the
    # clamp is here because a percentage of 10000 basis points must land on
    # exactly zero rather than on -0 or on a rounding artefact.
    amount = min(amount, base)
    return PriceQuote(
        package_key=package_key,
        billing_interval=offer.billing_interval,
        currency=offer.currency,
        original_price_minor=base,
        final_price_minor=base - amount,
        discount_amount_minor=amount,
        discount_active=True,
        discount_kind=discount.kind,
        discount_value=discount.value,
        discount_ends_at=discount.ends_at,
        tax_treatment=tax_treatment,
    )


def canonical_offering_bytes(document: CommercialOfferingDocument) -> bytes:
    """Deterministic serialization: same document, same bytes, every process."""
    # Preserve pre-tariff published digests exactly; an absent optional tariff
    # cannot retroactively invalidate a historical commercial version.
    payload = document.model_dump(
        mode="json",
        exclude={"simorgh_usage_tariff"} if document.simorgh_usage_tariff is None else None,
    )
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def offering_digest(document: CommercialOfferingDocument) -> str:
    return hashlib.sha256(canonical_offering_bytes(document)).hexdigest()


def parse_offering(raw: dict[str, Any]) -> CommercialOfferingDocument:
    """Validate a stored offering, refusing rather than coercing.

    A row that no longer parses must fail closed at the catalogue, not be
    repaired here into something plausible — the repaired version would decide
    what somebody is charged.
    """
    try:
        return CommercialOfferingDocument.model_validate(raw)
    except Exception as error:  # pydantic ValidationError and friends
        raise CommerceContractError(f"commercial offering is not valid: {error}") from error


def utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "DEFAULT_LOCALE",
    "MAX_DISCOUNT_BASIS_POINTS",
    "SUPPORTED_CURRENCIES",
    "BillingInterval",
    "Channel",
    "CommerceContractError",
    "CommercialOfferingDocument",
    "DiscountKind",
    "DiscountRule",
    "LocalizedText",
    "PriceOffer",
    "PriceQuote",
    "PurchaseEligibility",
    "TaxTreatment",
    "Visibility",
    "canonical_offering_bytes",
    "offering_digest",
    "parse_offering",
    "quote_offer",
    "utc_now",
]
