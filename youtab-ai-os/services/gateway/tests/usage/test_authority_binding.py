"""Settlement is bound to the version it reserved under. Proven four ways.

The property
------------
A settlement must be explainable by the entitlement and the prices in force
when the work was reserved — not by what is in force now, and not by anything a
caller supplies. Three ways to break that, all tested here:

* re-resolving the current entitlement at settlement;
* accepting a document as an argument;
* accepting a stored row that no longer says what it said when it was published.

The last one is why every load re-derives the digest rather than trusting the
row. A row edited in place still parses and still looks reasonable; the digest
is the only signal that survives the edit, so it is checked on every read.

Four failures, kept distinct
----------------------------
``missing``, ``conflicting``, ``malformed`` and ``tampered`` are different
facts about the world and are reported as different operational codes, because
an operator's next action differs in each case. All four present publicly as
``governance_unavailable``: a user cannot fix any of them, and telling them
which one it was is a map of the system's internals.
"""

from __future__ import annotations

import json
import uuid

import pytest
import sqlalchemy as sa
from app.entitlements.contracts import document_digest
from app.usage import binding as B
from app.usage import reservation as R
from app.usage.contracts import UsageRefusalCode, UsageRefused
from app.usage.pricing import PRICING_POLICY_V1, pricing_digest

from .harness import (
    DEARER,
    DEARER_VERSION,
    FLASH,
    POSTGRES_ONLY,
    PRODUCT,
    U10,
    WIDE,
    ZERO_MARGIN,
    args,
    authority_of,
    new_account,
    publish_pricing,
    publish_variant,
)

pytestmark = POSTGRES_ONLY


def _reserved(db, authority=None):
    account = new_account()
    authority = authority or publish_variant(db, WIDE)
    outcome = R.reserve(db, **args(db, account, authority=authority))
    db.commit()
    return account, authority, outcome


def _reserved_on_its_own_pricing(db):
    """A reservation bound to a policy this test alone owns.

    The tampering tests below corrupt the row they are bound to. Doing that to
    the session-scoped policy would leave every later test bound to a broken
    one, so these publish their own — which ``clean`` removes afterwards.
    """
    publish_pricing(db, DEARER)
    authority = publish_variant(
        db, WIDE.model_copy(update={"pricing_policy_version": DEARER_VERSION})
    )
    return _reserved(db, authority)


def _settle(db, account, reserved, usage=U10):
    return R.settle(
        db,
        reservation_id=reserved.reservation_id,
        billing_account_id=account,
        usage=usage,
        engine_id=FLASH,
    )


def _tamper(db, statement, params):
    """Perform an edit the database itself refuses, to prove the digest ALSO does.

    ``trg_*_immutable`` refuses every statement below outright — that is the
    primary control and a separate suite proves it fires. But the two controls
    guard different things: the trigger stops an edit arriving through DML, the
    digest catches a row that was changed some other way (a superuser session, a
    restore from a doctored dump, a migration bug). Proving the second requires
    producing the state the first prevents, so the trigger is suspended for the
    SETUP ONLY — never for the assertion, and never anywhere production can
    reach, since ``session_replication_role`` needs privileges the runtime role
    is not meant to hold.
    """
    db.execute(sa.text("SET session_replication_role = replica"))
    db.execute(sa.text(statement), params)
    db.execute(sa.text("SET session_replication_role = origin"))
    db.commit()


def _rewrite_config(db, table, key_column, key, config):
    _tamper(
        db,
        f"UPDATE {table} SET config = :c WHERE {key_column} = :k",
        {"c": json.dumps(config, sort_keys=True), "k": key},
    )


# ------------------------------------------------------------------- tampering


def test_an_entitlement_edited_in_place_stops_settling(db):
    """The digest is the whole immutability control, and it is checked on read.

    Raising a package's own limits after work was reserved under it would
    rewrite history: an overage that really happened would settle inside the
    limit and never reach reconciliation.
    """
    account, authority, reserved = _reserved(db)
    generous = WIDE.model_copy(
        update={
            "package_key": authority.package_key,
            "compute_units": WIDE.compute_units.model_copy(update={"max_units": 10_000_000}),
        }
    )
    _rewrite_config(
        db,
        "package_entitlement_versions",
        "id",
        authority.entitlement_version_id,
        generous.model_dump(mode="json"),
    )
    with pytest.raises(UsageRefused) as refusal:
        _settle(db, account, reserved)
    db.rollback()
    assert refusal.value.code is UsageRefusalCode.GOVERNANCE_UNAVAILABLE
    assert refusal.value.operational_code == "entitlement_document_tampered"


def test_a_pricing_policy_edited_in_place_stops_settling(db):
    """Cheaper rates written under a settled reservation are still tampering."""
    account, authority, reserved = _reserved_on_its_own_pricing(db)
    free_rates = DEARER.model_copy(update={"compute_unit_micro_usd": 10_000_000})
    _rewrite_config(
        db,
        "pricing_policy_versions",
        "id",
        authority.pricing_policy_id,
        free_rates.model_dump(mode="json"),
    )
    with pytest.raises(UsageRefused) as refusal:
        _settle(db, account, reserved)
    db.rollback()
    assert refusal.value.operational_code == "pricing_document_tampered"


def test_a_relabelled_entitlement_row_is_a_conflict_not_a_rename(db):
    """The row's key and the document's key are two independent statements.

    Repointing a row at another package keeps its digest — the key inside the
    document is what the digest covers — so only comparing the two catches it.
    """
    account, authority, reserved = _reserved(db)
    _tamper(
        db,
        "UPDATE package_entitlement_versions SET package_key = :k WHERE id = :id",
        {"k": "sv_relabelled", "id": authority.entitlement_version_id},
    )
    with pytest.raises(UsageRefused) as refusal:
        _settle(db, account, reserved)
    db.rollback()
    assert refusal.value.operational_code == "entitlement_package_conflict"


def test_an_entitlement_naming_two_different_pricing_policies_is_refused(db):
    """The row column and the document field must agree about the rates.

    They are written together at publication. A disagreement means one of them
    was edited afterwards, and picking either would price an account under
    rates nobody approved for it.
    """
    account, authority, reserved = _reserved(db)
    publish_pricing(db, DEARER)
    _tamper(
        db,
        "UPDATE package_entitlement_versions SET pricing_policy_version = :v WHERE id = :id",
        {"v": DEARER_VERSION, "id": authority.entitlement_version_id},
    )
    with pytest.raises(UsageRefused) as refusal:
        _settle(db, account, reserved)
    db.rollback()
    assert refusal.value.operational_code == "entitlement_pricing_conflict"


# ------------------------------------------------------------------- malformed


def test_an_unparsable_entitlement_document_is_refused_rather_than_repaired(db):
    """A repaired document would decide what an account may spend."""
    account, authority, reserved = _reserved(db)
    _rewrite_config(
        db,
        "package_entitlement_versions",
        "id",
        authority.entitlement_version_id,
        {"package_key": "sv_broken", "nonsense": True},
    )
    with pytest.raises(UsageRefused) as refusal:
        _settle(db, account, reserved)
    db.rollback()
    assert refusal.value.operational_code == "entitlement_document_invalid"


def test_an_unparsable_pricing_document_is_refused_rather_than_repaired(db):
    account, authority, reserved = _reserved_on_its_own_pricing(db)
    _rewrite_config(
        db,
        "pricing_policy_versions",
        "id",
        authority.pricing_policy_id,
        {"policy_version": "x", "not_a_rate_table": []},
    )
    with pytest.raises(UsageRefused) as refusal:
        _settle(db, account, reserved)
    db.rollback()
    assert refusal.value.operational_code == "pricing_document_invalid"


def test_an_entitlement_that_names_no_pricing_policy_cannot_be_bound(db):
    """A governance gap is not a licence to price at zero."""
    key = f"sv_{uuid.uuid4().hex[:12]}"
    document = WIDE.model_copy(update={"package_key": key, "pricing_policy_version": None})
    db.execute(
        sa.text(
            "INSERT INTO package_entitlement_versions (id, package_key, product_id, version,"
            " effective_from, effective_until, status, config, config_digest,"
            " pricing_policy_version, provenance_ref, created_at)"
            " VALUES (:id, :k, :p, 1, now() - interval '1 hour', NULL, 'enabled', :config,"
            " :digest, '', 'test/usage-suite', now())"
        ),
        {
            "id": f"pev_{uuid.uuid4().hex}",
            "k": key,
            "p": PRODUCT,
            "config": json.dumps(document.model_dump(mode="json"), sort_keys=True),
            "digest": document_digest(document),
        },
    )
    db.commit()
    with pytest.raises(UsageRefused) as refusal:
        authority_of(db, key)
    db.rollback()
    assert refusal.value.operational_code == "entitlement_pricing_missing"


# --------------------------------------------------------------------- missing


def test_a_bound_entitlement_version_cannot_be_deleted_while_it_is_in_use(db):
    """Existence is a database guarantee, not a hope — now guaranteed twice.

    TWO independent controls refuse this, and the order matters for what the
    test can assert. ``trg_package_entitlement_versions_immutable`` fires first
    and refuses the DELETE outright (ERRCODE 0A000), so the foreign key never
    gets the chance to. The FK is still there and still load-bearing: it is what
    would refuse the delete if the trigger were ever dropped, which is the whole
    point of having both.

    So this asserts the refusal, and the paragraph below asserts the FK
    separately with the trigger suspended — otherwise "the FK protects this"
    would be an untested claim hiding behind a trigger.
    """
    account, authority, _outcome = _reserved(db)
    with pytest.raises(sa.exc.DatabaseError) as refusal:
        db.execute(
            sa.text("DELETE FROM package_entitlement_versions WHERE id = :id"),
            {"id": authority.entitlement_version_id},
        )
    db.rollback()
    assert refusal.value.orig.pgcode == "0A000", "refused, but not by the trigger"

    # The foreign key, on its own. NOT via session_replication_role: that
    # suspends FK system triggers as well, so it would prove nothing here.
    # Disabling the one named trigger leaves the FK live, and the DDL is
    # transactional, so the rollback below restores it.
    db.execute(
        sa.text(
            "ALTER TABLE package_entitlement_versions DISABLE TRIGGER trg_package_entitlement_versions_immutable"
        )
    )
    with pytest.raises(sa.exc.IntegrityError):
        db.execute(
            sa.text("DELETE FROM package_entitlement_versions WHERE id = :id"),
            {"id": authority.entitlement_version_id},
        )
    db.rollback()


def test_a_bound_pricing_policy_cannot_be_deleted_while_it_is_in_use(db):
    """Same two controls, on the other table."""
    account, authority, _outcome = _reserved(db)
    with pytest.raises(sa.exc.DatabaseError) as refusal:
        db.execute(
            sa.text("DELETE FROM pricing_policy_versions WHERE id = :id"),
            {"id": authority.pricing_policy_id},
        )
    db.rollback()
    assert refusal.value.orig.pgcode == "0A000", "refused, but not by the trigger"

    db.execute(
        sa.text(
            "ALTER TABLE pricing_policy_versions DISABLE TRIGGER trg_pricing_policy_versions_immutable"
        )
    )
    with pytest.raises(sa.exc.IntegrityError):
        db.execute(
            sa.text("DELETE FROM pricing_policy_versions WHERE id = :id"),
            {"id": authority.pricing_policy_id},
        )
    db.rollback()


def test_an_authority_naming_a_version_that_does_not_exist_is_refused(db):
    with pytest.raises(UsageRefused) as refusal:
        B.authority_for_version(db, entitlement_version_id="pev_does_not_exist", product_id=PRODUCT)
    assert refusal.value.operational_code == "entitlement_version_missing"


def test_an_entitlement_naming_an_unpublished_policy_cannot_be_bound(db):
    """Naming a policy is not publishing one."""
    document = WIDE.model_copy(
        update={"pricing_policy_version": "youtab-pricing-never-published.v1"}
    )
    with pytest.raises(UsageRefused) as refusal:
        publish_variant(db, document)
    db.rollback()
    assert refusal.value.operational_code == "pricing_policy_missing"


# ------------------------------------------------------------- currency rules


def test_a_superseded_version_still_settles_the_work_it_authorized(db):
    """Settlement requires the version to EXIST, never to still be current.

    A package republished while a request was in flight must not turn that
    request into a refusal — the work was authorised when it started, and the
    document that authorised it is still there to explain it.
    """
    account, authority, reserved = _reserved(db)
    db.execute(
        sa.text(
            "UPDATE package_entitlement_versions SET effective_until = now(), status = 'retired'"
            " WHERE id = :id"
        ),
        {"id": authority.entitlement_version_id},
    )
    db.commit()
    settled = _settle(db, account, reserved)
    db.commit()
    assert settled.compute_units == ZERO_MARGIN.compute_units(U10, engine_id=FLASH)


def test_a_retired_version_cannot_authorize_new_work(db):
    """The mirror image: existing work settles, new work does not start."""
    authority = publish_variant(db, WIDE)
    db.execute(
        sa.text("UPDATE package_entitlement_versions SET status = 'retired' WHERE id = :id"),
        {"id": authority.entitlement_version_id},
    )
    db.commit()
    with pytest.raises(UsageRefused) as refusal:
        R.reserve(db, **args(db, new_account(), authority=authority))
    db.rollback()
    assert refusal.value.operational_code == "entitlement_version_not_in_force"


def test_a_pricing_policy_not_yet_effective_cannot_authorize_new_work(db):
    # Published already dated into the future rather than published-then-moved:
    # effective_from is frozen by ``trg_pricing_policy_versions_immutable``,
    # because moving it would retroactively change which policy governed work
    # that already settled.
    publish_pricing(db, DEARER, effective_from="now() + interval '1 day'")
    db.commit()
    authority = publish_variant(
        db, WIDE.model_copy(update={"pricing_policy_version": DEARER_VERSION})
    )
    with pytest.raises(UsageRefused) as refusal:
        R.reserve(db, **args(db, new_account(), authority=authority))
    db.rollback()
    assert refusal.value.operational_code == "pricing_policy_not_in_force"


# ------------------------------------------------------ server-derived binding


def test_settlement_never_re_resolves_the_current_entitlement(db, monkeypatch):
    """Structural, not behavioural: the settlement path cannot even ask.

    A behavioural assertion would pass for the wrong reason if the resolver
    happened to return the same version. Making the resolver raise proves
    settlement never calls it, whatever it would have returned.
    """
    account, _authority, reserved = _reserved(db)

    def explode(*_a, **_kw):
        raise AssertionError("settlement re-resolved the current effective package")

    monkeypatch.setattr(B, "resolve_effective_package", explode)
    monkeypatch.setattr("app.entitlements.resolver.resolve_effective_package", explode)
    settled = _settle(db, account, reserved)
    db.commit()
    assert settled.compute_units == ZERO_MARGIN.compute_units(U10, engine_id=FLASH)


def test_an_account_with_no_subscription_binds_the_canonical_free_package(db):
    """The central law, reached through the usage path rather than the resolver.

    No authority supplied, no subscription row: the operation binds published
    Free and production's pricing policy, not "unlimited" and not a refusal.
    """
    account = new_account()
    bound = B.resolve_authority(db, billing_account_id=account, product_id=PRODUCT)
    assert bound.package_key == "free"
    assert bound.entitlements.package_key == "free"
    assert bound.pricing_policy_version == PRICING_POLICY_V1.policy_version
    assert bound.pricing.compute_unit_micro_usd == PRICING_POLICY_V1.compute_unit_micro_usd


def test_a_reservation_with_no_supplied_authority_binds_free(db):
    account = new_account()
    outcome = R.reserve(
        db,
        **{**args(db, account), "authority": None},
    )
    db.commit()
    row = db.execute(
        sa.text("select package_key, pricing_policy_version from usage_reservations where id = :i"),
        {"i": outcome.reservation_id},
    ).one()
    assert row.package_key == "free"
    assert row.pricing_policy_version == PRICING_POLICY_V1.policy_version


def test_the_digests_of_the_production_versions_are_intact(db):
    """A standing check on the rows migration 0048 published.

    If this ever fails, something edited a published version in place and every
    settlement bound to it is already refusing.
    """
    ent = db.execute(
        sa.text(
            "select config, config_digest from package_entitlement_versions"
            " where package_key='free' and version=2"
        )
    ).one()
    from app.entitlements.contracts import parse_document

    assert document_digest(parse_document(dict(ent.config))) == ent.config_digest

    pol = db.execute(
        sa.text(
            "select config, config_digest from pricing_policy_versions where policy_version=:v"
        ),
        {"v": PRICING_POLICY_V1.policy_version},
    ).one()
    from app.usage.pricing import parse_pricing_document

    assert pricing_digest(parse_pricing_document(dict(pol.config))) == pol.config_digest
    assert pricing_digest(PRICING_POLICY_V1) == pol.config_digest
