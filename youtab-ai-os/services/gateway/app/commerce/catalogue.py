"""The authoritative commercial catalogue — validate, preview, publish, quote.

Everything an Admin or Storefront API needs, and nothing an API would add
----------------------------------------------------------------------------
These are domain services, not endpoints. They take a session and typed values
and they return typed values; they do not know about HTTP, authentication or
serialization formats. A later PR puts routes in front of them, and the routes
add exactly one thing this layer deliberately does not: who is asking. That
split is why the same service can back a Superadmin panel, a public storefront
and a checkout revalidation without any of the three re-deriving a price.

The four states a commercial offering can be in
-----------------------------------------------
    in the inventory            the package key exists; nothing is published
    published, not purchasable  listed with a price or "contact sales"
    published and purchasable   a checkout may quote it
    superseded                  closed, immutable, still explains old purchases

Nothing deletes. Withdrawing a package from sale publishes a superseding
version with purchase turned off; retiring it closes the version. Both keep
every historical row intact, because a purchase made under a version has to
stay explainable after the offering changes — and because "revoke what people
already bought" is never what "stop selling this" means.

What this layer refuses
-----------------------
Negative prices, discounts above the permitted bound, fixed discounts in the
wrong currency, windows that end before they start, windows already over at
publication, an offering linked to an entitlement version that does not exist,
is not in force, belongs to another product, or grants a DIFFERENT package than
the one being sold. That last one is the check nobody writes and everybody
needs: a Pro price row pointing at the Free entitlement sells Pro and delivers
Free, and every part of it looks correct in isolation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

from app.db.commerce_models import CommercialPackage, CommercialPackageVersion
from app.usage.binding import AuthorityRefused, authority_for_version
from sqlalchemy import select
from sqlalchemy.orm import Session

from .contracts import (
    BillingInterval,
    Channel,
    CommerceContractError,
    CommercialOfferingDocument,
    PriceQuote,
    TaxTreatment,
    Visibility,
    offering_digest,
    parse_offering,
    quote_offer,
)

log = logging.getLogger(__name__)


class CommerceRefused(RuntimeError):  # noqa: N818 - reads as its refusal, not a type
    """A commercial operation was refused. Carries a stable code, never a secret."""

    def __init__(self, code: str, detail: str, **context: object) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.context = context


def _as_utc(value: datetime) -> datetime:
    """Compare timestamps in UTC whatever the driver returned.

    SQLite hands back naive datetimes for timezone-aware columns; comparing one
    against an aware ``now`` raises, and an in-force check that raises hides a
    published price instead of serving it.
    """
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


# ---------------------------------------------------------------- inventory


def inventory(db: Session, *, product_id: str) -> list[CommercialPackage]:
    """Every package key this product sells, published or not.

    Includes inactive rows. An Admin surface must be able to see a package it
    has withdrawn — a package that vanishes from the list is a package nobody
    can put back.
    """
    return list(
        db.execute(
            select(CommercialPackage)
            .where(CommercialPackage.product_id == product_id)
            .order_by(CommercialPackage.package_key)
        )
        .scalars()
        .all()
    )


def package(db: Session, *, product_id: str, package_key: str) -> CommercialPackage:
    row = db.execute(
        select(CommercialPackage).where(
            CommercialPackage.product_id == product_id,
            CommercialPackage.package_key == package_key,
        )
    ).scalar_one_or_none()
    if row is None:
        raise CommerceRefused(
            "package_not_in_inventory",
            "this product does not sell a package with that key",
            package_key=package_key,
        )
    return row


# ------------------------------------------------------------------ versions


def _verified_document(row: CommercialPackageVersion) -> CommercialOfferingDocument:
    """Parse and integrity-check one stored version.

    Same shape as the entitlement resolver's check, and for the same reason: a
    row edited in place — by a console, a botched migration, a well-meaning fix
    — no longer matches the digest published with it, and a price nobody
    published must not be charged.
    """
    try:
        document = parse_offering(dict(row.config or {}))
    except CommerceContractError as error:
        log.error(
            "commerce outcome=offering_invalid package=%s version=%s",
            row.package_key,
            row.version,
        )
        raise CommerceRefused(
            "offering_document_invalid",
            "the published commercial offering is not valid",
        ) from error
    if offering_digest(document) != row.config_digest:
        log.error(
            "commerce outcome=offering_tampered package=%s version=%s",
            row.package_key,
            row.version,
        )
        raise CommerceRefused(
            "offering_document_tampered",
            "the published commercial offering no longer matches its digest",
        )
    if document.package_key != row.package_key:
        raise CommerceRefused(
            "offering_package_conflict",
            "the published row and document name different packages",
        )
    if (
        document.entitlement_version_id != row.entitlement_version_id
        or document.price_version != row.price_version
    ):
        raise CommerceRefused(
            "offering_version_conflict",
            "the published row and document name different price or entitlement versions",
        )
    return document


@dataclass(frozen=True)
class PublishedOffering:
    """One in-force commercial version, verified."""

    version_id: str
    product_id: str
    package_key: str
    version: int
    price_version: str
    entitlement_version_id: str
    document: CommercialOfferingDocument
    effective_from: datetime
    published_by: str
    publish_reason: str


def _published_row(
    db: Session, *, product_id: str, package_key: str, now: datetime
) -> CommercialPackageVersion | None:
    rows = list(
        db.execute(
            select(CommercialPackageVersion).where(
                CommercialPackageVersion.product_id == product_id,
                CommercialPackageVersion.package_key == package_key,
                CommercialPackageVersion.status == "enabled",
            )
        )
        .scalars()
        .all()
    )
    in_force = [
        r
        for r in rows
        if _as_utc(r.effective_from) <= now
        and (r.effective_until is None or _as_utc(r.effective_until) > now)
    ]
    if not in_force:
        return None
    if len(in_force) > 1:
        # A partial unique index makes this unrepresentable on both engines the
        # project runs on. Failing closed anyway, because ``.first()`` would
        # charge whichever price the planner happened to return.
        log.error("commerce outcome=multiple_active_versions package=%s", package_key)
        raise CommerceRefused(
            "offering_version_conflict",
            "more than one commercial version is in force for this package",
            package_key=package_key,
        )
    return in_force[0]


def published(
    db: Session, *, product_id: str, package_key: str, now: datetime | None = None
) -> PublishedOffering | None:
    """The one in-force commercial version, or ``None`` if nothing is published.

    ``None`` is a legitimate answer and not an error: a package can exist in
    the inventory with no price yet. The storefront omits it; an Admin surface
    shows it as awaiting publication. Inventing a placeholder price here is
    exactly the failure mode this returns ``None`` to avoid.
    """
    now = now or datetime.now(UTC)
    row = _published_row(db, product_id=product_id, package_key=package_key, now=now)
    if row is None:
        return None
    return PublishedOffering(
        version_id=row.id,
        product_id=row.product_id,
        package_key=row.package_key,
        version=int(row.version),
        price_version=row.price_version,
        entitlement_version_id=row.entitlement_version_id,
        document=_verified_document(row),
        effective_from=_as_utc(row.effective_from),
        published_by=row.published_by,
        publish_reason=row.publish_reason,
    )


def retail_for_entitlement(
    db: Session, *, product_id: str, entitlement_version_id: str
) -> PublishedOffering:
    """Resolve one immutable retail price for a server-derived entitlement version."""
    rows = list(
        db.execute(
            select(CommercialPackageVersion)
            .where(
                CommercialPackageVersion.product_id == product_id,
                CommercialPackageVersion.entitlement_version_id == entitlement_version_id,
            )
            .limit(2)
        )
        .scalars()
        .all()
    )
    if len(rows) != 1:
        raise CommerceRefused("retail_version_unavailable", "one retail price version is required")
    row = rows[0]
    document = _verified_document(row)
    if document.simorgh_usage_tariff is None:
        raise CommerceRefused(
            "retail_tariff_missing", "this entitlement has no Simorgh retail tariff"
        )
    return PublishedOffering(
        version_id=row.id,
        product_id=row.product_id,
        package_key=row.package_key,
        version=int(row.version),
        price_version=row.price_version,
        entitlement_version_id=row.entitlement_version_id,
        document=document,
        effective_from=_as_utc(row.effective_from),
        published_by=row.published_by,
        publish_reason=row.publish_reason,
    )


def history(db: Session, *, product_id: str, package_key: str) -> list[CommercialPackageVersion]:
    """Every version ever published for this package, newest first.

    Nothing is filtered out. A superseded version is the record of what
    somebody paid, and an audit surface that hides it cannot answer the only
    question it will ever be asked.
    """
    return list(
        db.execute(
            select(CommercialPackageVersion)
            .where(
                CommercialPackageVersion.product_id == product_id,
                CommercialPackageVersion.package_key == package_key,
            )
            .order_by(CommercialPackageVersion.version.desc())
        )
        .scalars()
        .all()
    )


# ----------------------------------------------------------------- validation


def validate_draft(
    db: Session,
    document: CommercialOfferingDocument,
    *,
    product_id: str,
    now: datetime | None = None,
) -> None:
    """Everything that must be true before a draft may be published.

    Runs server-side and only server-side. A draft arriving from an Admin
    surface has already been through the document's own validators — bounds,
    currencies, windows, channel coherence — so what is left is the part that
    needs the database: does this package exist, and does the entitlement it
    claims to grant actually say what it claims.
    """
    now = now or datetime.now(UTC)
    row = package(db, product_id=product_id, package_key=document.package_key)
    if row.status != "active":
        raise CommerceRefused(
            "package_inactive",
            "this package is not active and may not publish a new version",
            package_key=document.package_key,
        )

    # THE cross-authority check. A commercial version sells a package; the
    # entitlement version it names is what the buyer actually receives. If the
    # two disagree, the storefront is honest, the checkout is honest, the
    # payment is honest, and the customer gets the wrong product.
    try:
        authority = authority_for_version(
            db,
            entitlement_version_id=document.entitlement_version_id,
            product_id=product_id,
        )
    except AuthorityRefused as error:
        raise CommerceRefused(
            "entitlement_version_unusable",
            "the entitlement version this offering grants cannot be resolved",
            operational_code=error.operational_code,
        ) from error
    if authority.package_key != document.package_key:
        raise CommerceRefused(
            "entitlement_package_mismatch",
            "this offering would sell one package and grant another",
            sells=document.package_key,
            grants=authority.package_key,
        )

    for offer in document.offers:
        discount = offer.discount
        if discount is None:
            continue
        # A window that is already over cannot discount anything. Publishing it
        # is always a mistake — usually a copied date — and it is invisible
        # afterwards because the price simply looks undiscounted.
        if discount.ends_at is not None and discount.ends_at <= now:
            raise CommerceRefused(
                "discount_window_expired",
                "this discount's window has already ended",
                billing_interval=offer.billing_interval.value,
                currency=offer.currency,
            )
        if offer.purchasable and not offer.external_product_refs:
            # Not a refusal: web and desktop checkout need no store product id.
            # Logged so a channel that DOES need one is visible before its PR.
            for channel in offer.channels:
                if channel in (Channel.IOS, Channel.ANDROID):
                    log.warning(
                        "commerce outcome=store_product_ref_missing package=%s channel=%s",
                        document.package_key,
                        channel.value,
                    )


# -------------------------------------------------------------------- preview


@dataclass(frozen=True)
class OfferingPreview:
    """What an Admin sees before publishing. Never written anywhere."""

    package_key: str
    price_version: str
    entitlement_version_id: str
    entitlement_package_key: str | None
    valid: bool
    refusal_code: str | None
    refusal_detail: str | None
    quotes: tuple[PriceQuote, ...]


def preview(
    db: Session,
    document: CommercialOfferingDocument,
    *,
    product_id: str,
    at: datetime | None = None,
    channel: Channel | None = None,
) -> OfferingPreview:
    """Validate and price a draft WITHOUT publishing it.

    Returns the refusal rather than raising it, because a preview's job is to
    show an operator what is wrong while they are still editing. Publication
    raises; preview reports.
    """
    at = at or datetime.now(UTC)
    code = detail = None
    entitlement_package = None
    try:
        validate_draft(db, document, product_id=product_id, now=at)
        entitlement_package = authority_for_version(
            db,
            entitlement_version_id=document.entitlement_version_id,
            product_id=product_id,
        ).package_key
    except (CommerceRefused, AuthorityRefused) as error:
        code = getattr(error, "code", None) or getattr(error, "operational_code", "invalid")
        detail = error.detail if hasattr(error, "detail") else str(error)

    quotes = tuple(
        quote_offer(
            offer,
            package_key=document.package_key,
            at=at,
            channel=channel,
            tax_treatment=document.tax_treatment,
        )
        for offer in document.offers
        if channel is None or channel in offer.channels
    )
    return OfferingPreview(
        package_key=document.package_key,
        price_version=document.price_version,
        entitlement_version_id=document.entitlement_version_id,
        entitlement_package_key=entitlement_package,
        valid=code is None,
        refusal_code=code,
        refusal_detail=detail,
        quotes=quotes,
    )


# -------------------------------------------------------------------- publish


def publish(
    db: Session,
    document: CommercialOfferingDocument,
    *,
    product_id: str,
    actor_user_id: str,
    reason: str,
    now: datetime | None = None,
) -> PublishedOffering:
    """Publish a version and close the previous one, in ONE transaction.

    The caller commits. Everything here happens inside its transaction, so the
    close and the insert are atomic: there is no instant with two effective
    versions and none with zero. The partial unique index is the backstop — if
    the ordering were ever wrong the INSERT fails rather than producing two
    live prices.

    An actor and a reason are required, not optional. A published price change
    with neither is a change nobody can explain, and this is the table that
    will be read when somebody asks why they were charged what they were.
    """
    now = now or datetime.now(UTC)
    if not actor_user_id or not actor_user_id.strip():
        raise CommerceRefused("actor_required", "publishing requires an identified actor")
    if not reason or not reason.strip():
        raise CommerceRefused("reason_required", "publishing requires a stated reason")

    validate_draft(db, document, product_id=product_id, now=now)

    current = _published_row(db, product_id=product_id, package_key=document.package_key, now=now)
    if current is not None:
        if current.config_digest == offering_digest(document):
            # Republishing identical bytes creates a version that differs from
            # its predecessor only in its timestamps, which makes the history
            # longer without making it more informative.
            raise CommerceRefused(
                "offering_unchanged",
                "this draft is identical to the version already published",
                package_key=document.package_key,
            )
        current.effective_until = now

    highest = db.execute(
        select(CommercialPackageVersion.version)
        .where(
            CommercialPackageVersion.product_id == product_id,
            CommercialPackageVersion.package_key == document.package_key,
        )
        .order_by(CommercialPackageVersion.version.desc())
        .limit(1)
    ).scalar_one_or_none()

    row = CommercialPackageVersion(
        id=f"cpv_{uuid.uuid4().hex}",
        product_id=product_id,
        package_key=document.package_key,
        version=int(highest or 0) + 1,
        price_version=document.price_version,
        entitlement_version_id=document.entitlement_version_id,
        effective_from=now,
        effective_until=None,
        status="enabled",
        config=document.model_dump(mode="json"),
        config_digest=offering_digest(document),
        published_by=actor_user_id,
        publish_reason=reason.strip(),
        provenance_ref=document.provenance_ref,
        created_at=now,
    )
    db.add(row)
    db.flush()
    log.info(
        "commerce outcome=version_published package=%s version=%d actor=%s",
        row.package_key,
        row.version,
        actor_user_id,
    )
    return PublishedOffering(
        version_id=row.id,
        product_id=product_id,
        package_key=row.package_key,
        version=int(row.version),
        price_version=row.price_version,
        entitlement_version_id=row.entitlement_version_id,
        document=document,
        effective_from=now,
        published_by=actor_user_id,
        publish_reason=row.publish_reason,
    )


def withdraw_from_sale(
    db: Session,
    *,
    product_id: str,
    package_key: str,
    actor_user_id: str,
    reason: str,
    now: datetime | None = None,
) -> PublishedOffering:
    """Stop FUTURE purchases without touching anything already bought.

    Implemented as a publication rather than an UPDATE, so the withdrawal is
    itself versioned, digested and attributed. Existing subscriptions reference
    the version they were purchased under, which is still there and still says
    what it said — turning off sales is not a revocation and must not be
    expressible as one.
    """
    now = now or datetime.now(UTC)
    live = published(db, product_id=product_id, package_key=package_key, now=now)
    if live is None:
        raise CommerceRefused(
            "nothing_published",
            "this package has no published version to withdraw",
            package_key=package_key,
        )
    if not live.document.purchasable:
        raise CommerceRefused(
            "already_withdrawn",
            "this package is already withdrawn from sale",
            package_key=package_key,
        )
    # The suffix must fit the column, so the BASE is truncated rather than the
    # suffix: a clipped suffix could collide with another withdrawal's, and
    # ``uq_commercial_price_version`` would refuse the publication for a reason
    # that has nothing to do with what the operator was doing.
    suffix = f"+withdrawn.{live.version + 1}"
    withdrawn = live.document.model_copy(
        update={
            "purchasable": False,
            "price_version": live.document.price_version[: 64 - len(suffix)] + suffix,
            "offers": tuple(
                offer.model_copy(update={"purchasable": False}) for offer in live.document.offers
            ),
        }
    )
    return publish(
        db,
        withdrawn,
        product_id=product_id,
        actor_user_id=actor_user_id,
        reason=reason,
        now=now,
    )


# ----------------------------------------------------------------- storefront


@dataclass(frozen=True)
class StorefrontOffering:
    """One package as a buyer sees it. No internal identifier appears here.

    ``original_price_minor`` and ``final_price_minor`` are ALWAYS both present
    and ``discount_active`` says whether they differ for a reason. A client may
    strike through the original only when that flag is true — which is what
    stops a fabricated "was" price, and why the contract does not simply return
    one number and a percentage.
    """

    package_key: str
    display_name: str
    description: str
    features: tuple[str, ...]
    storefront_order: int
    purchasable: bool
    seat_based: bool
    tax_treatment: TaxTreatment
    tax_notice: str | None
    quotes: tuple[PriceQuote, ...]
    #: True when the package is listed with no price at all — the
    #: "contact sales" shape. A client renders a call to action rather than a
    #: zero.
    quote_on_request: bool


def storefront(
    db: Session,
    *,
    product_id: str,
    channel: Channel | None = None,
    currency: str | None = None,
    locale: str | None = None,
    now: datetime | None = None,
    include_unlisted: bool = False,
) -> list[StorefrontOffering]:
    """Every publicly listed package with a published version, priced at ``now``.

    A package with no published version is omitted. That is deliberate and it
    is the honest answer: a key in the inventory whose price nobody has
    published has no price, and displaying one would mean this function chose
    it.

    ``locale`` selects translations with an English fallback at every level —
    name, description, each feature, the tax notice. Absence of a translation
    never yields an empty string or another language.
    """
    now = now or datetime.now(UTC)
    seat_based = {
        row.package_key: row.seat_based == "true"
        for row in inventory(db, product_id=product_id)
        if row.status == "active"
    }

    listings: list[StorefrontOffering] = []
    for package_key, is_seat_based in seat_based.items():
        live = published(db, product_id=product_id, package_key=package_key, now=now)
        if live is None:
            continue
        document = live.document
        if document.visibility is Visibility.HIDDEN:
            continue
        if document.visibility is Visibility.UNLISTED and not include_unlisted:
            continue

        quotes = tuple(
            quote_offer(
                offer,
                package_key=package_key,
                at=now,
                channel=channel,
                tax_treatment=document.tax_treatment,
            )
            for offer in document.offers
            if (channel is None or channel in offer.channels)
            and (currency is None or offer.currency == currency)
        )
        listings.append(
            StorefrontOffering(
                package_key=package_key,
                display_name=document.display_name.resolve(locale),
                description=document.description.resolve(locale),
                features=tuple(feature.resolve(locale) for feature in document.features),
                storefront_order=document.storefront_order,
                purchasable=document.purchasable and bool(quotes),
                seat_based=is_seat_based,
                tax_treatment=document.tax_treatment,
                tax_notice=(document.tax_notice.resolve(locale) if document.tax_notice else None),
                quotes=quotes,
                quote_on_request=not document.offers,
            )
        )
    listings.sort(key=lambda item: (item.storefront_order, item.package_key))
    return listings


# -------------------------------------------------------------------- quoting


@dataclass(frozen=True)
class PurchaseQuote:
    """The server's answer to "what would this cost", bound to a version.

    Everything a checkout needs to charge, plus everything needed to prove
    later that it charged what was published. ``quote_digest`` covers the
    version, the amount and the terms, so a client returning a modified quote
    fails a comparison rather than a code review.
    """

    product_id: str
    package_key: str
    commercial_version_id: str
    price_version: str
    entitlement_version_id: str
    channel: Channel
    billing_interval: BillingInterval
    currency: str
    original_price_minor: int
    final_price_minor: int
    discount_amount_minor: int
    discount_active: bool
    tax_treatment: TaxTreatment
    quoted_at: datetime
    quote_digest: str


def _quote_digest(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def quote_purchase(
    db: Session,
    *,
    product_id: str,
    package_key: str,
    billing_interval: BillingInterval,
    currency: str,
    channel: Channel,
    now: datetime | None = None,
) -> PurchaseQuote:
    """THE amount a checkout may charge. Derived, never accepted.

    A client tells the server which package, interval, currency and channel it
    wants — four identities. It never tells the server the price, the discount
    or whether it is entitled to one; all three are computed here from the
    published version. That is the whole defence against a client-supplied
    amount, and it is why this returns a quote rather than validating one.
    """
    now = now or datetime.now(UTC)
    live = published(db, product_id=product_id, package_key=package_key, now=now)
    if live is None:
        raise CommerceRefused(
            "nothing_published",
            "this package has no published price",
            package_key=package_key,
        )
    document = live.document
    if not document.purchasable:
        raise CommerceRefused(
            "not_purchasable",
            "this package is not currently available for purchase",
            package_key=package_key,
        )
    offer = document.offer_for(
        billing_interval=billing_interval, currency=currency, channel=channel
    )
    if offer is None:
        raise CommerceRefused(
            "offer_not_available",
            "this package is not sold on that interval, currency and channel",
            package_key=package_key,
            billing_interval=billing_interval.value,
            currency=currency,
            channel=channel.value,
        )
    if not offer.purchasable:
        raise CommerceRefused(
            "not_purchasable",
            "this offer is not currently available for purchase",
            package_key=package_key,
        )

    priced = quote_offer(
        offer,
        package_key=package_key,
        at=now,
        channel=channel,
        tax_treatment=document.tax_treatment,
    )
    payload = {
        "product_id": product_id,
        "package_key": package_key,
        "commercial_version_id": live.version_id,
        "price_version": live.price_version,
        "entitlement_version_id": live.entitlement_version_id,
        "channel": channel.value,
        "billing_interval": billing_interval.value,
        "currency": currency,
        "original": priced.original_price_minor,
        "final": priced.final_price_minor,
        "discount": priced.discount_amount_minor,
        "tax_treatment": document.tax_treatment.value,
    }
    return PurchaseQuote(
        product_id=product_id,
        package_key=package_key,
        commercial_version_id=live.version_id,
        price_version=live.price_version,
        entitlement_version_id=live.entitlement_version_id,
        channel=channel,
        billing_interval=billing_interval,
        currency=currency,
        original_price_minor=priced.original_price_minor,
        final_price_minor=priced.final_price_minor,
        discount_amount_minor=priced.discount_amount_minor,
        discount_active=priced.discount_active,
        tax_treatment=document.tax_treatment,
        quoted_at=now,
        quote_digest=_quote_digest(payload),
    )


def revalidate_quote(
    db: Session, quote: PurchaseQuote, *, now: datetime | None = None
) -> PurchaseQuote:
    """Re-derive the price at capture time and refuse if anything moved.

    Between "show me the price" and "take my money" a discount can end, a
    version can be superseded and a package can be withdrawn. Charging the
    older quote would charge a price that is no longer published; charging the
    newer one silently would charge more than was shown. So this recomputes and
    refuses on any difference, and the checkout re-quotes and asks again.

    The client's copy of the quote is never trusted here either — only its four
    identities are read back, and everything else is recomputed.
    """
    now = now or datetime.now(UTC)
    fresh = quote_purchase(
        db,
        product_id=quote.product_id,
        package_key=quote.package_key,
        billing_interval=quote.billing_interval,
        currency=quote.currency,
        channel=quote.channel,
        now=now,
    )
    if fresh.commercial_version_id != quote.commercial_version_id:
        raise CommerceRefused(
            "price_superseded",
            "the published price changed since this quote was issued",
            package_key=quote.package_key,
        )
    if fresh.quote_digest != quote.quote_digest:
        raise CommerceRefused(
            "quote_stale",
            "the amount payable changed since this quote was issued",
            package_key=quote.package_key,
        )
    return fresh


# --------------------------------------------------------- legacy continuity


@dataclass(frozen=True)
class LegacyDivergence:
    """One place the published catalogue and the legacy plan row disagree."""

    package_key: str
    legacy_plan_id: str
    field: str
    legacy_value: int | None
    published_value: int | None


def legacy_plan_divergence(
    db: Session, *, product_id: str, currency: str = "EUR", now: datetime | None = None
) -> list[LegacyDivergence]:
    """Where the authoritative catalogue differs from the legacy ``plans`` row.

    The legacy rows are preserved untouched and still serve the existing public
    price page until a later PR moves it onto the Storefront contract. Two
    readers of two tables is a transitional state, and a transitional state
    nobody can observe becomes a permanent one — so this makes the difference
    reportable rather than leaving it to be discovered by a customer.

    Compares minor units (cents), because ``plans.price_monthly`` is a
    euro price that may carry cents (Numeric(10,2) since migration 0061)
    while the catalogue stores minor units. Comparing whole euros would
    falsely report equality between 29.99 and 29.00.
    """
    from app.db.plan_models import Plan

    now = now or datetime.now(UTC)
    out: list[LegacyDivergence] = []
    for row in inventory(db, product_id=product_id):
        if not row.legacy_plan_id:
            continue
        plan = db.get(Plan, row.legacy_plan_id)
        if plan is None:
            continue
        live = published(db, product_id=product_id, package_key=row.package_key, now=now)
        for field, interval in (
            ("price_monthly", BillingInterval.MONTHLY),
            ("price_annual", BillingInterval.ANNUAL),
        ):
            raw = getattr(plan, field, None)
            # euro (Decimal or int) -> cents (int). Decimal(str(...)) also
            # normalises pre-migration Integer reads.
            legacy = (
                int((Decimal(str(raw)) * 100).quantize(Decimal("1"))) if raw is not None else None
            )
            offer = (
                live.document.offer_for(billing_interval=interval, currency=currency)
                if live is not None
                else None
            )
            catalogue = offer.base_price_minor if offer is not None else None
            if (legacy or None) != (catalogue or None):
                out.append(
                    LegacyDivergence(
                        package_key=row.package_key,
                        legacy_plan_id=row.legacy_plan_id,
                        field=field,
                        legacy_value=legacy,
                        published_value=catalogue,
                    )
                )
    return out


__all__ = [
    "CommerceRefused",
    "LegacyDivergence",
    "OfferingPreview",
    "PublishedOffering",
    "PurchaseQuote",
    "StorefrontOffering",
    "history",
    "inventory",
    "legacy_plan_divergence",
    "package",
    "preview",
    "publish",
    "published",
    "quote_purchase",
    "revalidate_quote",
    "storefront",
    "validate_draft",
    "withdraw_from_sale",
]
