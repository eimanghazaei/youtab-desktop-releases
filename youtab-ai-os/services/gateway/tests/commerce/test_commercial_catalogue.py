"""The commercial catalogue: inventory, publication, discounts, quoting.

The properties under test
-------------------------
* Every required package key exists in the inventory, including Team, and
  nothing pre-existing was renamed or removed.
* A price is published, never edited. One version is in force at a time, and a
  superseded version keeps its price, its digest and its audit trail.
* A commercial version cannot sell one package and grant another. That check
  is the reason nothing but Free ships priced: no entitlement version exists
  for the rest, so no price for them can be published.
* Original and final prices are returned separately, and a strikethrough is
  only ever justified by ``discount_active``.
* A discount is refused when it is negative, out of bounds, in the wrong
  currency, scheduled backwards, already expired, or aimed at a channel the
  offer does not sell on.
* A checkout amount is derived from the published version, never accepted from
  a caller, and re-derived at capture time.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from app.commerce import canonical as K
from app.commerce import catalogue as C
from app.commerce.contracts import (
    BillingInterval,
    Channel,
    CommerceContractError,
    CommercialOfferingDocument,
    DiscountKind,
    DiscountRule,
    LocalizedText,
    PriceOffer,
    Visibility,
    offering_digest,
    parse_offering,
    quote_offer,
)
from pydantic import ValidationError

from .conftest import POSTGRES_ONLY, PRODUCT, TEST_PREFIX, publish_entitlement_for

pytestmark = POSTGRES_ONLY

#: Both are refusals, and which one surfaces depends only on how the document
#: was built. Pydantic wraps an error raised inside a model validator, so DIRECT
#: construction raises ``ValidationError``; ``parse_offering`` unwraps it to the
#: domain type, which is the path an Admin payload actually takes. Tests below
#: assert the refusal, not the wrapper — except where the domain type is the
#: point, and there ``parse_offering`` is called explicitly.
REFUSED = (CommerceContractError, ValidationError)

ACTOR = "user-owner-1"
REASON = "checkpoint-4 suite"


def _free_entitlement_id(db):
    """The Free v2 row. The only published entitlement this deployment has."""
    return db.execute(
        sa.text(
            "select id from package_entitlement_versions"
            " where product_id = :p and package_key = 'free' and version = 2"
        ),
        {"p": PRODUCT},
    ).scalar_one()


def _sellable(db, name, *, seat_based=False, status="active"):
    """A package in the inventory WITH its own published entitlement version.

    The order matters and mirrors the Owner's: publish what the package grants,
    then publish what it costs. A commercial version cannot exist before the
    entitlement it sells.
    """
    key = f"{TEST_PREFIX}{name}"
    _register(db, key, seat_based=seat_based, status=status)
    return key, publish_entitlement_for(db, key)


def _register(db, key, *, seat_based=False, status="active"):
    db.execute(
        sa.text(
            "INSERT INTO commercial_packages (id, product_id, package_key, status,"
            " legacy_plan_id, seat_based, provenance_ref, created_at)"
            " VALUES (:id, :p, :k, :s, NULL, :seat, 'test/commerce', now())"
        ),
        {
            "id": f"cpk_{uuid.uuid4().hex}",
            "p": PRODUCT,
            "k": key,
            "s": status,
            "seat": "true" if seat_based else "false",
        },
    )
    db.commit()
    return key


def _offering(db, key, entitlement_version_id=None, **overrides):
    """A minimal valid offering for ``key``.

    ``entitlement_version_id`` defaults to Free's, which is the WRONG grant for
    any test package — used deliberately by the mismatch tests. Tests that mean
    to publish successfully pass the id returned by ``_sellable``.
    """
    base = {
        "package_key": key,
        "price_version": f"{key}-2026-08.v1",
        "entitlement_version_id": entitlement_version_id or _free_entitlement_id(db),
        "display_name": LocalizedText(default_en="Test Package"),
        "description": LocalizedText(default_en="A package published by the suite."),
        "offers": (
            PriceOffer(
                billing_interval=BillingInterval.MONTHLY,
                currency="EUR",
                base_price_minor=4900,
                channels=(Channel.WEB, Channel.DESKTOP),
            ),
        ),
        "provenance_ref": "test/commerce",
    }
    base.update(overrides)
    return CommercialOfferingDocument(**base)


# ------------------------------------------------------------------ inventory


def test_every_required_package_key_is_in_the_inventory(db):
    """Free, Pro, Team, Business, Enterprise — Team as a first-class key."""
    keys = {row.package_key for row in C.inventory(db, product_id=PRODUCT)}
    for required in (K.FREE, K.PRO, K.TEAM, K.BUSINESS, K.ENTERPRISE):
        assert required in keys, f"{required} is not in the commercial inventory"


def test_team_is_a_package_not_an_alias_for_business(db):
    """Two rows, two keys, and only one of them is seat-based."""
    rows = {r.package_key: r for r in C.inventory(db, product_id=PRODUCT)}
    assert rows[K.TEAM].id != rows[K.BUSINESS].id
    assert rows[K.TEAM].seat_based == "true"
    assert rows[K.BUSINESS].seat_based == "false"


def test_the_pre_existing_trial_package_was_preserved_not_folded_in(db):
    """Renaming an existing offering would strand anybody holding it."""
    rows = {r.package_key: r for r in C.inventory(db, product_id=PRODUCT)}
    assert K.TRIAL in rows
    assert rows[K.TRIAL].legacy_plan_id == "trial_ai_os"
    assert rows[K.PRO].legacy_plan_id == "pro_ai_os"
    assert rows[K.ENTERPRISE].legacy_plan_id == "enterprise_ai_os"


def test_the_legacy_plan_rows_were_not_modified(db):
    """0049 adds tables. It does not touch the commercial surface that exists.

    Asserted against the columns the public price page reads, because a
    migration that "helpfully" normalised one of them would change what
    customers see today.
    """
    columns = {
        row[0]
        for row in db.execute(
            sa.text("select column_name from information_schema.columns where table_name = 'plans'")
        )
    }
    assert "price_monthly" in columns and "original_price_monthly" in columns
    assert not columns & {"commercial_version_id", "price_minor", "currency"}


def test_the_packages_awaiting_an_owner_price_have_no_published_version(db):
    """Inventory without a price is the honest state, and it is asserted.

    Pro, Team, Business and Enterprise exist and are unpriced because no
    entitlement version is published for them. A seeded placeholder price would
    be this code choosing a number, which is the one thing it must not do.
    """
    for key in K.AWAITING_OWNER_PRICE:
        assert C.published(db, product_id=PRODUCT, package_key=key) is None, key


def test_free_is_published_listed_and_not_purchasable(db):
    live = C.published(db, product_id=PRODUCT, package_key=K.FREE)
    assert live is not None
    assert live.document.visibility is Visibility.PUBLIC
    assert live.document.purchasable is False
    assert live.document.offers[0].base_price_minor == 0
    assert live.entitlement_version_id == _free_entitlement_id(db)


# ---------------------------------------------------------------- publication


def test_publishing_supersedes_without_deleting(db):
    key, ent = _sellable(db, "super")
    first = C.publish(
        db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON
    )
    db.commit()
    second_doc = _offering(
        db,
        key,
        ent,
        price_version=f"{key}-2026-09.v2",
        offers=(
            PriceOffer(
                billing_interval=BillingInterval.MONTHLY,
                currency="EUR",
                base_price_minor=5900,
                channels=(Channel.WEB,),
            ),
        ),
    )
    second = C.publish(db, second_doc, product_id=PRODUCT, actor_user_id=ACTOR, reason="price rise")
    db.commit()

    assert second.version == first.version + 1
    live = C.published(db, product_id=PRODUCT, package_key=key)
    assert live.version_id == second.version_id
    versions = C.history(db, product_id=PRODUCT, package_key=key)
    assert [v.version for v in versions] == [2, 1]
    old = next(v for v in versions if v.version == 1)
    assert old.effective_until is not None, "the superseded version was closed"
    assert json.loads(json.dumps(old.config))["offers"][0]["base_price_minor"] == 4900


def test_two_effective_versions_are_unrepresentable(db):
    """The partial unique index, proven on the engine that enforces it."""
    key, ent = _sellable(db, "dupe")
    C.publish(db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.commit()
    with pytest.raises(sa.exc.IntegrityError):
        db.execute(
            sa.text(
                "INSERT INTO commercial_package_versions (id, product_id, package_key, version,"
                " price_version, entitlement_version_id, effective_from, effective_until, status,"
                " config, config_digest, published_by, publish_reason, provenance_ref, created_at)"
                " VALUES (:id, :p, :k, 99, 'x.v99', :e, now(), NULL, 'enabled', '{}', 'd',"
                " 'x', 'x', 'x', now())"
            ),
            {
                "id": f"cpv_{uuid.uuid4().hex}",
                "p": PRODUCT,
                "k": key,
                "e": _free_entitlement_id(db),
            },
        )
    db.rollback()


def test_a_published_version_cannot_be_edited_or_deleted(db):
    """The trigger, not a convention. Price, digest and grant are all frozen."""
    key, ent = _sellable(db, "frozen")
    published = C.publish(
        db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON
    )
    db.commit()
    for statement, params in (
        ("update commercial_package_versions set config = '{}' where id = :i", {}),
        ("update commercial_package_versions set config_digest = 'x' where id = :i", {}),
        ("update commercial_package_versions set price_version = 'x' where id = :i", {}),
        (
            "update commercial_package_versions set entitlement_version_id = 'x' where id = :i",
            {},
        ),
        ("update commercial_package_versions set published_by = 'x' where id = :i", {}),
        ("delete from commercial_package_versions where id = :i", {}),
    ):
        with pytest.raises(sa.exc.DBAPIError):
            db.execute(sa.text(statement), {"i": published.version_id, **params})
        db.rollback()


def test_the_supersede_fields_remain_writable(db):
    """A guard that froze these would break the lifecycle it protects."""
    key, ent = _sellable(db, "closeable")
    published = C.publish(
        db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON
    )
    db.commit()
    db.execute(
        sa.text(
            "update commercial_package_versions set effective_until = now() + interval '1 day',"
            " status = 'retired' where id = :i"
        ),
        {"i": published.version_id},
    )
    db.commit()
    assert C.published(db, product_id=PRODUCT, package_key=key) is None


def test_publishing_requires_an_actor_and_a_reason(db):
    key, ent = _sellable(db, "audited")
    document = _offering(db, key, ent)
    with pytest.raises(C.CommerceRefused) as refusal:
        C.publish(db, document, product_id=PRODUCT, actor_user_id="", reason=REASON)
    assert refusal.value.code == "actor_required"
    with pytest.raises(C.CommerceRefused) as refusal:
        C.publish(db, document, product_id=PRODUCT, actor_user_id=ACTOR, reason="  ")
    assert refusal.value.code == "reason_required"
    db.rollback()


def test_the_audit_trail_records_who_and_why(db):
    key, ent = _sellable(db, "trail")
    C.publish(
        db,
        _offering(db, key, ent),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason="launch pricing approved by Owner",
    )
    db.commit()
    row = C.history(db, product_id=PRODUCT, package_key=key)[0]
    assert row.published_by == ACTOR
    assert "Owner" in row.publish_reason
    assert row.created_at is not None


def test_republishing_identical_bytes_is_refused(db):
    key, ent = _sellable(db, "same")
    document = _offering(db, key, ent)
    C.publish(db, document, product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.commit()
    with pytest.raises(C.CommerceRefused) as refusal:
        C.publish(db, document, product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.rollback()
    assert refusal.value.code == "offering_unchanged"


def test_a_version_edited_in_place_stops_being_served(db):
    """The digest is checked on every read, exactly as entitlements are."""
    key, ent = _sellable(db, "tampered")
    published = C.publish(
        db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON
    )
    db.commit()
    cheaper = _offering(db, key, ent).model_copy(
        update={
            "offers": (
                PriceOffer(
                    billing_interval=BillingInterval.MONTHLY,
                    currency="EUR",
                    base_price_minor=1,
                    channels=(Channel.WEB,),
                ),
            )
        }
    )
    db.execute(sa.text("SET session_replication_role = replica"))
    db.execute(
        sa.text("update commercial_package_versions set config = :c where id = :i"),
        {"c": json.dumps(cheaper.model_dump(mode="json")), "i": published.version_id},
    )
    db.execute(sa.text("SET session_replication_role = origin"))
    db.commit()
    with pytest.raises(C.CommerceRefused) as refusal:
        C.published(db, product_id=PRODUCT, package_key=key)
    assert refusal.value.code == "offering_document_tampered"


def test_withdrawing_from_sale_stops_purchases_and_revokes_nothing(db):
    key, ent = _sellable(db, "withdrawn")
    original = C.publish(
        db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON
    )
    db.commit()
    C.withdraw_from_sale(
        db,
        product_id=PRODUCT,
        package_key=key,
        actor_user_id=ACTOR,
        reason="withdrawn pending repricing",
    )
    db.commit()

    live = C.published(db, product_id=PRODUCT, package_key=key)
    assert live.document.purchasable is False
    with pytest.raises(C.CommerceRefused) as refusal:
        C.quote_purchase(
            db,
            product_id=PRODUCT,
            package_key=key,
            billing_interval=BillingInterval.MONTHLY,
            currency="EUR",
            channel=Channel.WEB,
        )
    assert refusal.value.code == "not_purchasable"
    # The version people bought under is untouched and still readable.
    historic = next(
        v for v in C.history(db, product_id=PRODUCT, package_key=key) if v.id == original.version_id
    )
    assert historic.config_digest == offering_digest(_offering(db, key, ent))
    assert parse_offering(dict(historic.config)).purchasable is True


# ----------------------------------------------------- cross-authority checks


def test_an_offering_cannot_sell_one_package_and_grant_another(db):
    """The check nobody writes and everybody needs.

    Every part of a mismatched pair looks correct in isolation: the price is
    published, the entitlement is published, the payment succeeds. The customer
    receives the wrong product.
    """
    key = _register(db, f"{TEST_PREFIX}mismatch")
    with pytest.raises(C.CommerceRefused) as refusal:
        C.publish(db, _offering(db, key), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.rollback()
    assert refusal.value.code == "entitlement_package_mismatch"
    assert refusal.value.context == {"sells": key, "grants": "free"}


def test_an_offering_for_a_package_not_in_the_inventory_is_refused(db):
    with pytest.raises(C.CommerceRefused) as refusal:
        C.publish(
            db,
            _offering(db, f"{TEST_PREFIX}ghost"),
            product_id=PRODUCT,
            actor_user_id=ACTOR,
            reason=REASON,
        )
    db.rollback()
    assert refusal.value.code == "package_not_in_inventory"


def test_an_offering_naming_an_entitlement_that_does_not_exist_is_refused(db):
    key, _ent = _sellable(db, "noent")
    document = _offering(db, key, "pev_nope")
    with pytest.raises(C.CommerceRefused) as refusal:
        C.publish(db, document, product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.rollback()
    assert refusal.value.code == "entitlement_version_unusable"


def test_an_inactive_package_cannot_publish(db):
    key = _register(db, f"{TEST_PREFIX}inactive", status="inactive")
    with pytest.raises(C.CommerceRefused) as refusal:
        C.publish(db, _offering(db, key), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.rollback()
    assert refusal.value.code == "package_inactive"


# -------------------------------------------------------------------- pricing


def _offer(base=10_000, discount=None, channels=(Channel.WEB,), currency="EUR"):
    return PriceOffer(
        billing_interval=BillingInterval.MONTHLY,
        currency=currency,
        base_price_minor=base,
        discount=discount,
        channels=channels,
    )


def test_original_and_final_are_returned_separately_with_no_discount(db):
    quote = quote_offer(_offer(), package_key="x", at=datetime.now(UTC), channel=Channel.WEB)
    assert quote.original_price_minor == 10_000
    assert quote.final_price_minor == 10_000
    assert quote.discount_active is False
    assert quote.discount_amount_minor == 0


def test_a_percentage_discount_reduces_only_the_final_price(db):
    rule = DiscountRule(kind=DiscountKind.PERCENTAGE, value=2_500, provenance_ref="owner/summer")
    quote = quote_offer(
        _offer(discount=rule), package_key="x", at=datetime.now(UTC), channel=Channel.WEB
    )
    assert quote.original_price_minor == 10_000
    assert quote.final_price_minor == 7_500
    assert quote.discount_amount_minor == 2_500
    assert quote.discount_active is True


def test_a_fixed_discount_reduces_only_the_final_price(db):
    rule = DiscountRule(
        kind=DiscountKind.FIXED_AMOUNT,
        value=1_500,
        currency="EUR",
        provenance_ref="owner/voucher",
    )
    quote = quote_offer(
        _offer(discount=rule), package_key="x", at=datetime.now(UTC), channel=Channel.WEB
    )
    assert (quote.original_price_minor, quote.final_price_minor) == (10_000, 8_500)


def test_a_scheduled_discount_is_inert_before_and_after_its_window(db):
    """Activation and expiration are instants, compared, never assumed."""
    start = datetime(2026, 9, 1, tzinfo=UTC)
    end = datetime(2026, 9, 8, tzinfo=UTC)
    rule = DiscountRule(
        kind=DiscountKind.PERCENTAGE,
        value=5_000,
        starts_at=start,
        ends_at=end,
        provenance_ref="owner/launch-week",
    )
    offer = _offer(discount=rule)
    before = quote_offer(
        offer, package_key="x", at=start - timedelta(seconds=1), channel=Channel.WEB
    )
    at_start = quote_offer(offer, package_key="x", at=start, channel=Channel.WEB)
    at_end = quote_offer(offer, package_key="x", at=end, channel=Channel.WEB)
    assert before.discount_active is False and before.final_price_minor == 10_000
    assert at_start.discount_active is True and at_start.final_price_minor == 5_000
    # Exclusive end: the instant a window closes it is over, so a window that
    # ends where the next begins leaves no overlap and no gap.
    assert at_end.discount_active is False and at_end.final_price_minor == 10_000


def test_a_channel_scoped_discount_applies_only_there(db):
    rule = DiscountRule(
        kind=DiscountKind.PERCENTAGE,
        value=1_000,
        channels=(Channel.WEB,),
        provenance_ref="owner/web-only",
    )
    offer = _offer(discount=rule, channels=(Channel.WEB, Channel.DESKTOP))
    web = quote_offer(offer, package_key="x", at=datetime.now(UTC), channel=Channel.WEB)
    desktop = quote_offer(offer, package_key="x", at=datetime.now(UTC), channel=Channel.DESKTOP)
    assert web.discount_active is True and web.final_price_minor == 9_000
    assert desktop.discount_active is False and desktop.final_price_minor == 10_000


def test_a_hundred_percent_discount_lands_exactly_on_zero(db):
    rule = DiscountRule(
        kind=DiscountKind.PERCENTAGE, value=10_000, provenance_ref="owner/free-month"
    )
    quote = quote_offer(
        _offer(discount=rule), package_key="x", at=datetime.now(UTC), channel=Channel.WEB
    )
    assert quote.final_price_minor == 0
    assert quote.original_price_minor == 10_000


def test_a_discount_rounds_in_the_customers_favour(db):
    """One minor unit, in a stated direction, matching the usage path."""
    rule = DiscountRule(kind=DiscountKind.PERCENTAGE, value=3_333, provenance_ref="owner/third")
    quote = quote_offer(_offer(base=1_001, discount=rule), package_key="x", at=datetime.now(UTC))
    # 1001 * 3333 / 10000 = 333.63 -> the discount rounds UP to 334.
    assert quote.discount_amount_minor == 334
    assert quote.final_price_minor == 667


# ------------------------------------------------------------ discount rules


def test_a_discount_above_the_permitted_bound_is_refused():
    with pytest.raises(REFUSED):
        DiscountRule(kind=DiscountKind.PERCENTAGE, value=10_001, provenance_ref="owner/impossible")


def test_a_zero_or_negative_discount_is_refused():
    for value in (0, -1):
        with pytest.raises(REFUSED):
            DiscountRule(kind=DiscountKind.PERCENTAGE, value=value, provenance_ref="owner/nothing")


def test_a_percentage_discount_may_not_carry_a_currency():
    with pytest.raises(REFUSED):
        DiscountRule(
            kind=DiscountKind.PERCENTAGE,
            value=1_000,
            currency="EUR",
            provenance_ref="owner/confused",
        )


def test_a_fixed_discount_in_another_currency_is_refused():
    rule = DiscountRule(
        kind=DiscountKind.FIXED_AMOUNT,
        value=100,
        currency="USD",
        provenance_ref="owner/wrong-currency",
    )
    with pytest.raises(REFUSED):
        _offer(discount=rule, currency="EUR")


def test_a_fixed_discount_larger_than_the_price_is_refused():
    """A negative price is not a discount, and clamping would hide the typo."""
    rule = DiscountRule(
        kind=DiscountKind.FIXED_AMOUNT,
        value=20_000,
        currency="EUR",
        provenance_ref="owner/too-big",
    )
    with pytest.raises(REFUSED):
        _offer(base=10_000, discount=rule)


def test_a_window_that_ends_before_it_starts_is_refused():
    with pytest.raises(REFUSED):
        DiscountRule(
            kind=DiscountKind.PERCENTAGE,
            value=1_000,
            starts_at=datetime(2026, 9, 8, tzinfo=UTC),
            ends_at=datetime(2026, 9, 1, tzinfo=UTC),
            provenance_ref="owner/backwards",
        )


def test_a_naive_timestamp_is_refused():
    """A discount window in an unstated timezone means something different
    everywhere it is read."""
    with pytest.raises(REFUSED):
        DiscountRule(
            kind=DiscountKind.PERCENTAGE,
            value=1_000,
            starts_at=datetime(2026, 9, 1),  # noqa: DTZ001 - the point of the test
            provenance_ref="owner/naive",
        )


def test_a_discount_aimed_at_a_channel_the_offer_does_not_sell_on_is_refused():
    rule = DiscountRule(
        kind=DiscountKind.PERCENTAGE,
        value=1_000,
        channels=(Channel.IOS,),
        provenance_ref="owner/ios",
    )
    with pytest.raises(REFUSED):
        _offer(discount=rule, channels=(Channel.WEB,))


def test_an_already_expired_discount_cannot_be_published(db):
    """It would be invisible: the price simply looks undiscounted."""
    key, ent = _sellable(db, "stale")
    rule = DiscountRule(
        kind=DiscountKind.PERCENTAGE,
        value=1_000,
        starts_at=datetime(2020, 1, 1, tzinfo=UTC),
        ends_at=datetime(2020, 2, 1, tzinfo=UTC),
        provenance_ref="owner/old",
    )
    document = _offering(db, key, ent, offers=(_offer(discount=rule),))
    with pytest.raises(C.CommerceRefused) as refusal:
        C.validate_draft(db, document, product_id=PRODUCT)
    assert refusal.value.code == "discount_window_expired"


def test_an_unsupported_currency_is_refused():
    """Minor-unit exponents differ; guessing two would misprice by a hundred."""
    with pytest.raises(REFUSED):
        _offer(currency="JPY")


def test_two_offers_for_the_same_interval_and_currency_are_refused(db):
    with pytest.raises(REFUSED):
        CommercialOfferingDocument(
            package_key="x",
            price_version="x.v1",
            entitlement_version_id="pev_x",
            display_name=LocalizedText(default_en="X"),
            description=LocalizedText(default_en="X"),
            offers=(_offer(base=100), _offer(base=200)),
            provenance_ref="test",
        )


def test_a_purchasable_package_must_publish_a_price(db):
    with pytest.raises(REFUSED):
        CommercialOfferingDocument(
            package_key="x",
            price_version="x.v1",
            entitlement_version_id="pev_x",
            display_name=LocalizedText(default_en="X"),
            description=LocalizedText(default_en="X"),
            purchasable=True,
            offers=(),
            provenance_ref="test",
        )


def test_a_contact_sales_package_may_publish_no_price(db):
    """Enterprise's real shape. Refusing it would force inventing a number."""
    document = CommercialOfferingDocument(
        package_key="x",
        price_version="x.v1",
        entitlement_version_id="pev_x",
        display_name=LocalizedText(default_en="X"),
        description=LocalizedText(default_en="X"),
        purchasable=False,
        offers=(),
        provenance_ref="test",
    )
    assert document.offers == ()


# --------------------------------------------------------------- mass assign


def test_an_offering_refuses_a_field_nobody_defined():
    payload = K.free_offering("pev_x").model_dump(mode="json")
    payload["final_price_minor"] = 1
    with pytest.raises(CommerceContractError):
        parse_offering(payload)


def test_an_offering_refuses_an_injected_discount_key():
    payload = K.free_offering("pev_x").model_dump(mode="json")
    payload["offers"][0]["discount_percent"] = 100
    with pytest.raises(CommerceContractError):
        parse_offering(payload)


# --------------------------------------------------------------------- i18n


def test_a_missing_translation_falls_back_to_english_not_to_another_locale():
    text = LocalizedText(default_en="Team", translations={"fa": "تیم", "nl": "Team"})
    assert text.resolve("fa") == "تیم"
    assert text.resolve("de") == "Team"
    assert text.resolve(None) == "Team"
    assert text.resolve("") == "Team"


def test_a_regional_locale_falls_back_to_its_language(db):
    text = LocalizedText(default_en="Pro", translations={"pt": "Profissional"})
    assert text.resolve("pt-BR") == "Profissional"


def test_english_may_not_be_duplicated_into_translations():
    """Two English strings, one of which silently wins."""
    with pytest.raises(REFUSED):
        LocalizedText(default_en="Free", translations={"en": "Free!"})


def test_a_malformed_locale_tag_is_refused():
    for bad in ("english", "EN", "e", "fa_IR", "x-attacker-controlled"):
        with pytest.raises(REFUSED):
            LocalizedText(default_en="X", translations={bad: "y"})


def test_the_storefront_localizes_every_field_with_an_english_fallback(db):
    """Name, description, features and the tax notice, each resolved separately.

    The feature has no Persian translation on purpose: a partial translation
    must fall back per string, not drop the whole package back to English and
    not render an empty line.
    """
    key, ent = _sellable(db, "i18n")
    C.publish(
        db,
        _offering(
            db,
            key,
            ent,
            display_name=LocalizedText(default_en="Team", translations={"fa": "تیم"}),
            description=LocalizedText(
                default_en="For teams",
                translations={"fa": "برای تیم‌ها"},  # noqa: RUF001 - Persian, not ambiguous Latin
            ),
            features=(LocalizedText(default_en="Shared seats"),),
            tax_notice=LocalizedText(default_en="VAT excluded"),
        ),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason=REASON,
    )
    db.commit()

    persian = next(
        item
        for item in C.storefront(db, product_id=PRODUCT, locale="fa")
        if item.package_key == key
    )
    assert persian.display_name == "تیم"
    assert persian.description == "برای تیم‌ها"  # noqa: RUF001 - Persian, not ambiguous Latin
    assert persian.features == ("Shared seats",)
    assert persian.tax_notice == "VAT excluded"

    german = next(
        item
        for item in C.storefront(db, product_id=PRODUCT, locale="de")
        if item.package_key == key
    )
    assert german.display_name == "Team", "an absent translation falls back to English"


def test_the_seeded_free_offering_is_english_by_default(db):
    listings = C.storefront(db, product_id=PRODUCT, locale="fa")
    free = next(item for item in listings if item.package_key == K.FREE)
    assert free.display_name == "Free"
    assert free.description.startswith("Everyday")


# --------------------------------------------------------------- storefront


def test_the_storefront_omits_a_package_with_no_published_version(db):
    listed = {item.package_key for item in C.storefront(db, product_id=PRODUCT)}
    assert K.FREE in listed
    for awaiting in K.AWAITING_OWNER_PRICE:
        assert awaiting not in listed, f"{awaiting} was listed with a price nobody published"


def test_a_hidden_package_never_appears_and_an_unlisted_one_only_on_request(db):
    hidden_key, hidden_ent = _sellable(db, "hidden")
    unlisted_key, unlisted_ent = _sellable(db, "unlisted")
    C.publish(
        db,
        _offering(db, hidden_key, hidden_ent, visibility=Visibility.HIDDEN),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason=REASON,
    )
    C.publish(
        db,
        _offering(db, unlisted_key, unlisted_ent, visibility=Visibility.UNLISTED),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason=REASON,
    )
    db.commit()

    listed = {item.package_key for item in C.storefront(db, product_id=PRODUCT)}
    assert hidden_key not in listed
    assert unlisted_key not in listed
    with_unlisted = {
        item.package_key for item in C.storefront(db, product_id=PRODUCT, include_unlisted=True)
    }
    assert unlisted_key in with_unlisted
    assert hidden_key not in with_unlisted, "hidden is hidden from every caller"


def test_the_storefront_returns_original_and_final_separately(db):
    """The contract a strikethrough may be rendered from, and only from."""
    key, ent = _sellable(db, "sale")
    rule = DiscountRule(kind=DiscountKind.PERCENTAGE, value=2_000, provenance_ref="owner/launch")
    C.publish(
        db,
        _offering(db, key, ent, offers=(_offer(base=4900, discount=rule),)),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason=REASON,
    )
    db.commit()
    listings = C.storefront(db, product_id=PRODUCT, channel=Channel.WEB, currency="EUR")

    discounted = next(item for item in listings if item.package_key == key)
    quote = discounted.quotes[0]
    assert (quote.original_price_minor, quote.final_price_minor) == (4900, 3920)
    assert quote.discount_active is True

    free = next(item for item in listings if item.package_key == K.FREE)
    plain = free.quotes[0]
    assert plain.original_price_minor == plain.final_price_minor
    assert (
        plain.discount_active is False
    ), "a strikethrough is only ever justified by discount_active"


def test_the_storefront_is_ordered_deterministically(db):
    listings = C.storefront(db, product_id=PRODUCT)
    orders = [(item.storefront_order, item.package_key) for item in listings]
    assert orders == sorted(orders)


# ------------------------------------------------------------------- quoting


def test_a_quote_is_derived_from_the_published_version_not_from_a_caller(db):
    """The signature is the boundary: four identities in, an amount out."""
    import inspect

    params = set(inspect.signature(C.quote_purchase).parameters)
    assert params == {
        "db",
        "product_id",
        "package_key",
        "billing_interval",
        "currency",
        "channel",
        "now",
    }
    assert not params & {"price", "amount", "discount", "final_price_minor", "paid"}


def test_quoting_an_unpriced_package_is_refused_rather_than_guessed(db):
    with pytest.raises(C.CommerceRefused) as refusal:
        C.quote_purchase(
            db,
            product_id=PRODUCT,
            package_key=K.TEAM,
            billing_interval=BillingInterval.MONTHLY,
            currency="EUR",
            channel=Channel.WEB,
        )
    assert refusal.value.code == "nothing_published"


def test_quoting_a_channel_the_offer_does_not_sell_on_is_refused(db):
    with pytest.raises(C.CommerceRefused) as refusal:
        C.quote_purchase(
            db,
            product_id=PRODUCT,
            package_key=K.FREE,
            billing_interval=BillingInterval.MONTHLY,
            currency="EUR",
            channel=Channel.IOS,
        )
    # Free is not purchasable at all, which is checked before the channel.
    assert refusal.value.code in {"not_purchasable", "offer_not_available"}


def test_a_quote_carries_the_version_and_the_amount_it_was_derived_from(db):
    key, ent = _sellable(db, "quotable")
    C.publish(db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.commit()
    quote = C.quote_purchase(
        db,
        product_id=PRODUCT,
        package_key=key,
        billing_interval=BillingInterval.MONTHLY,
        currency="EUR",
        channel=Channel.WEB,
    )
    live = C.published(db, product_id=PRODUCT, package_key=key)
    assert quote.commercial_version_id == live.version_id
    assert quote.entitlement_version_id == ent
    assert (quote.original_price_minor, quote.final_price_minor) == (4900, 4900)
    assert C.revalidate_quote(db, quote).quote_digest == quote.quote_digest


def test_revalidation_refuses_a_quote_whose_price_was_superseded(db):
    """Between "show me the price" and "take my money", the price can move."""
    key, ent = _sellable(db, "resale")
    C.publish(db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.commit()
    quote = C.quote_purchase(
        db,
        product_id=PRODUCT,
        package_key=key,
        billing_interval=BillingInterval.MONTHLY,
        currency="EUR",
        channel=Channel.WEB,
    )
    C.publish(
        db,
        _offering(
            db,
            key,
            ent,
            price_version=f"{key}-2026-09.v2",
            offers=(_offer(base=5900, channels=(Channel.WEB,)),),
        ),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason="price rise",
    )
    db.commit()
    with pytest.raises(C.CommerceRefused) as refusal:
        C.revalidate_quote(db, quote)
    assert refusal.value.code == "price_superseded"


def test_a_tampered_quote_fails_revalidation(db):
    """A client returning a cheaper amount fails a comparison, not a review."""
    key, ent = _sellable(db, "forge")
    C.publish(db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.commit()
    genuine = C.quote_purchase(
        db,
        product_id=PRODUCT,
        package_key=key,
        billing_interval=BillingInterval.MONTHLY,
        currency="EUR",
        channel=Channel.WEB,
    )
    forged = C.PurchaseQuote(
        **{
            **genuine.__dict__,
            "final_price_minor": 1,
            "quote_digest": "forged-but-plausible",
        }
    )
    with pytest.raises(C.CommerceRefused) as refusal:
        C.revalidate_quote(db, forged)
    assert refusal.value.code == "quote_stale"
    # And the server's own answer is unchanged by the attempt.
    assert C.revalidate_quote(db, genuine).final_price_minor == 4900


def test_a_discount_that_expires_between_quote_and_capture_is_caught(db):
    """The other direction: the shown price is no longer the published one."""
    key, ent = _sellable(db, "expiring")
    ends = datetime.now(UTC) + timedelta(hours=1)
    rule = DiscountRule(
        kind=DiscountKind.PERCENTAGE,
        value=5_000,
        ends_at=ends,
        provenance_ref="owner/flash-sale",
    )
    C.publish(
        db,
        _offering(db, key, ent, offers=(_offer(base=4900, discount=rule),)),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason=REASON,
    )
    db.commit()
    quote = C.quote_purchase(
        db,
        product_id=PRODUCT,
        package_key=key,
        billing_interval=BillingInterval.MONTHLY,
        currency="EUR",
        channel=Channel.WEB,
    )
    assert quote.discount_active is True and quote.final_price_minor == 2450
    with pytest.raises(C.CommerceRefused) as refusal:
        C.revalidate_quote(db, quote, now=ends + timedelta(seconds=1))
    assert refusal.value.code == "quote_stale"


# ------------------------------------------------------------ legacy bridge


def test_legacy_divergence_is_reportable_rather_than_silent(db):
    """Two readers of two tables is transitional; an unobservable one is not."""
    report = C.legacy_plan_divergence(db, product_id=PRODUCT)
    assert isinstance(report, list)
    for row in report:
        assert row.package_key in {r.package_key for r in C.inventory(db, product_id=PRODUCT)}
        assert row.field in {"price_monthly", "price_annual"}


def test_a_store_product_reference_is_bounded_and_channel_named():
    """These land inside a digested document an Admin payload can populate."""
    with pytest.raises(REFUSED):
        PriceOffer(
            billing_interval=BillingInterval.MONTHLY,
            currency="EUR",
            base_price_minor=100,
            channels=(Channel.IOS,),
            external_product_refs={"ios": "x" * 256},
        )
    with pytest.raises(REFUSED):
        PriceOffer(
            billing_interval=BillingInterval.MONTHLY,
            currency="EUR",
            base_price_minor=100,
            channels=(Channel.IOS,),
            external_product_refs={"not_a_channel": "com.youtab.pro"},
        )
    ok = PriceOffer(
        billing_interval=BillingInterval.MONTHLY,
        currency="EUR",
        base_price_minor=100,
        channels=(Channel.IOS,),
        external_product_refs={"ios": "com.youtab.pro.monthly"},
    )
    assert ok.external_product_refs["ios"] == "com.youtab.pro.monthly"


def test_withdrawing_twice_stays_inside_the_price_version_column(db):
    """The suffix must fit, so the base is truncated rather than the suffix.

    A clipped suffix could collide with another withdrawal's, and the unique
    constraint would then refuse the publication for a reason that has nothing
    to do with what the operator was doing.
    """
    key, ent = _sellable(db, "longname")
    long_version = "p" * 60
    C.publish(
        db,
        _offering(db, key, ent, price_version=long_version),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason=REASON,
    )
    db.commit()
    withdrawn = C.withdraw_from_sale(
        db, product_id=PRODUCT, package_key=key, actor_user_id=ACTOR, reason="pause"
    )
    db.commit()
    assert len(withdrawn.price_version) <= 64
    assert withdrawn.price_version.endswith("+withdrawn.2")
    assert C.published(db, product_id=PRODUCT, package_key=key).document.purchasable is False


def test_a_withdrawn_package_can_be_put_back_on_sale(db):
    """Withdrawal is a publication, so returning is another one — not an undo."""
    key, ent = _sellable(db, "returning")
    C.publish(db, _offering(db, key, ent), product_id=PRODUCT, actor_user_id=ACTOR, reason=REASON)
    db.commit()
    C.withdraw_from_sale(
        db, product_id=PRODUCT, package_key=key, actor_user_id=ACTOR, reason="pause"
    )
    db.commit()
    C.publish(
        db,
        _offering(db, key, ent, price_version=f"{key}-2026-10.v3"),
        product_id=PRODUCT,
        actor_user_id=ACTOR,
        reason="back on sale",
    )
    db.commit()
    assert C.published(db, product_id=PRODUCT, package_key=key).document.purchasable is True
    assert [v.version for v in C.history(db, product_id=PRODUCT, package_key=key)] == [3, 2, 1]
