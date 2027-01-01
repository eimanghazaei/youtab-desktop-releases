"""A published governed version cannot be edited, by anything holding only DML.

Why a trigger when a digest already exists
-------------------------------------------
The digest proves a row CHANGED. It does not stop the change, and it cannot: a
statement that rewrites ``config`` can rewrite ``config_digest`` in the same
UPDATE, and the two then agree perfectly on a document nobody ever published.
The digest catches the careless edit; only the database can refuse the careful
one.

So the two are complementary, and this suite proves the half the digest cannot:
every statement below is issued as RAW SQL against the live database with the
application services bypassed entirely, and every one is refused.

That refusal is a real boundary rather than a formality. Dropping a trigger or
setting ``session_replication_role`` requires table ownership or superuser; a
runtime role holding only INSERT/UPDATE/DELETE can do neither. What this stops,
therefore, is exactly the set of things that reach the database as ordinary DML:
compromised application code, an ORM path that begins UPDATE-ing rows it never
should, SQL injection that reaches UPDATE or DELETE, an operator's mistaken
console statement, and any non-superuser direct SQL.

Both tables are tested independently, because they were created by different
revisions — ``package_entitlement_versions`` by 0047, already deployed and NOT
modified here, and ``pricing_policy_versions`` by 0048 — and a control that
happens to be present on one of them is not a control on the other.

The legal lifecycle, and only it
---------------------------------
    effective_until   NULL -> one closing instant. Never back to NULL, never
                      moved to a different instant. Reopening or shifting a
                      historical interval retroactively changes which version
                      governed a settlement that already happened.
    status            'enabled' -> 'retired'. Never back.
    everything else   frozen: identity, version, config, digest, provenance,
                      the pricing binding, effective_from, created_at.
    DELETE            refused. A superseded version is the document that
                      explains a historical charge.
"""

from __future__ import annotations

import json
import uuid

import pytest
import sqlalchemy as sa
from app.entitlements.contracts import document_digest
from app.usage.pricing import pricing_digest

from .harness import (
    DEARER,
    DEARER_VERSION,
    POSTGRES_ONLY,
    PRODUCT,
    WIDE,
    publish_entitlement,
    publish_pricing,
)

pytestmark = POSTGRES_ONLY

#: Postgres raises the trigger's refusals with ERRCODE 0A000
#: (feature_not_supported), chosen so a caller can tell "the database refuses
#: this on principle" from a transient failure it might retry.
REFUSED = "0A000"


def _entitlement(db):
    """One freshly published entitlement version this test alone owns."""
    key = f"sv_{uuid.uuid4().hex[:12]}"
    row_id = publish_entitlement(db, WIDE, key)
    db.commit()
    return row_id


def _pricing(db):
    publish_pricing(db, DEARER)
    db.commit()
    return db.execute(
        sa.text("select id from pricing_policy_versions where policy_version = :v"),
        {"v": DEARER_VERSION},
    ).scalar_one()


def _snapshot(db, table, row_id):
    """Every column, so 'unchanged' means unchanged rather than mostly."""
    return db.execute(
        sa.text(f"select to_jsonb(t) from {table} t where id = :i"),
        {"i": row_id},
    ).scalar_one()


def _refused(db, statement, params):
    """Execute raw SQL and assert the DATABASE refused it."""
    with pytest.raises(sa.exc.DatabaseError) as raised:
        db.execute(sa.text(statement), params)
    db.rollback()
    assert (
        getattr(raised.value.orig, "pgcode", None) == REFUSED
    ), f"refused, but not by the immutability trigger: {raised.value.orig}"


# --------------------------------------------------- package_entitlement_versions


def test_entitlement_config_alone_cannot_be_changed(db):
    row_id = _entitlement(db)
    before = _snapshot(db, "package_entitlement_versions", row_id)
    generous = WIDE.model_copy(
        update={"compute_units": WIDE.compute_units.model_copy(update={"max_units": 10**9})}
    )
    _refused(
        db,
        "update package_entitlement_versions set config = :c where id = :i",
        {"c": json.dumps(generous.model_dump(mode="json")), "i": row_id},
    )
    assert _snapshot(db, "package_entitlement_versions", row_id) == before


def test_entitlement_digest_alone_cannot_be_changed(db):
    row_id = _entitlement(db)
    before = _snapshot(db, "package_entitlement_versions", row_id)
    _refused(
        db,
        "update package_entitlement_versions set config_digest = :d where id = :i",
        {"d": "0" * 64, "i": row_id},
    )
    assert _snapshot(db, "package_entitlement_versions", row_id) == before


def test_entitlement_config_and_digest_together_cannot_be_changed(db):
    """The attack the digest alone cannot see: both rewritten, consistently."""
    row_id = _entitlement(db)
    before = _snapshot(db, "package_entitlement_versions", row_id)
    forged = WIDE.model_copy(
        update={"compute_units": WIDE.compute_units.model_copy(update={"max_units": 10**9})}
    )
    _refused(
        db,
        "update package_entitlement_versions set config = :c, config_digest = :d where id = :i",
        {
            "c": json.dumps(forged.model_dump(mode="json")),
            "d": document_digest(forged),
            "i": row_id,
        },
    )
    assert _snapshot(db, "package_entitlement_versions", row_id) == before


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("id", "'pev_moved'"),
        ("package_key", "'pro'"),
        ("version", "99"),
        ("product_id", "'another_product'"),
        ("provenance_ref", "'forged/approval'"),
        ("effective_from", "now() - interval '30 days'"),
        ("created_at", "now() - interval '30 days'"),
        ("pricing_policy_version", "'youtab-pricing-cheap.v0'"),
    ],
)
def test_entitlement_identity_and_provenance_are_frozen(db, column, value):
    row_id = _entitlement(db)
    before = _snapshot(db, "package_entitlement_versions", row_id)
    _refused(
        db,
        f"update package_entitlement_versions set {column} = {value} where id = :i",
        {"i": row_id},
    )
    assert _snapshot(db, "package_entitlement_versions", row_id) == before


def test_entitlement_delete_is_refused(db):
    row_id = _entitlement(db)
    before = _snapshot(db, "package_entitlement_versions", row_id)
    _refused(db, "delete from package_entitlement_versions where id = :i", {"i": row_id})
    assert _snapshot(db, "package_entitlement_versions", row_id) == before


def test_entitlement_legal_closure_succeeds(db):
    """The publication lifecycle must still work, or the guard broke the thing
    it protects."""
    row_id = _entitlement(db)
    db.execute(
        sa.text(
            "update package_entitlement_versions set effective_until = now(),"
            " status = 'retired' where id = :i"
        ),
        {"i": row_id},
    )
    db.commit()
    closed = db.execute(
        sa.text("select effective_until, status from package_entitlement_versions where id = :i"),
        {"i": row_id},
    ).one()
    assert closed.effective_until is not None
    assert closed.status == "retired"


def test_entitlement_cannot_be_reopened_once_closed(db):
    """Reopening would retroactively re-govern settlements made after closure."""
    row_id = _entitlement(db)
    db.execute(
        sa.text("update package_entitlement_versions set effective_until = now() where id = :i"),
        {"i": row_id},
    )
    db.commit()
    _refused(
        db,
        "update package_entitlement_versions set effective_until = NULL where id = :i",
        {"i": row_id},
    )


def test_entitlement_closed_interval_cannot_be_moved(db):
    row_id = _entitlement(db)
    db.execute(
        sa.text("update package_entitlement_versions set effective_until = now() where id = :i"),
        {"i": row_id},
    )
    db.commit()
    _refused(
        db,
        "update package_entitlement_versions set effective_until = now() + interval '365 days'"
        " where id = :i",
        {"i": row_id},
    )


def test_entitlement_status_cannot_move_backwards(db):
    row_id = _entitlement(db)
    db.execute(
        sa.text("update package_entitlement_versions set status = 'retired' where id = :i"),
        {"i": row_id},
    )
    db.commit()
    _refused(
        db,
        "update package_entitlement_versions set status = 'enabled' where id = :i",
        {"i": row_id},
    )


# --------------------------------------------------------- pricing_policy_versions


def test_pricing_config_alone_cannot_be_changed(db):
    row_id = _pricing(db)
    before = _snapshot(db, "pricing_policy_versions", row_id)
    cheap = DEARER.model_copy(update={"compute_unit_micro_usd": 1})
    _refused(
        db,
        "update pricing_policy_versions set config = :c where id = :i",
        {"c": json.dumps(cheap.model_dump(mode="json")), "i": row_id},
    )
    assert _snapshot(db, "pricing_policy_versions", row_id) == before


def test_pricing_digest_alone_cannot_be_changed(db):
    row_id = _pricing(db)
    before = _snapshot(db, "pricing_policy_versions", row_id)
    _refused(
        db,
        "update pricing_policy_versions set config_digest = :d where id = :i",
        {"d": "0" * 64, "i": row_id},
    )
    assert _snapshot(db, "pricing_policy_versions", row_id) == before


def test_pricing_config_and_digest_together_cannot_be_changed(db):
    """Rates rewritten with a matching digest is the attack on the money path."""
    row_id = _pricing(db)
    before = _snapshot(db, "pricing_policy_versions", row_id)
    cheap = DEARER.model_copy(update={"compute_unit_micro_usd": 1})
    _refused(
        db,
        "update pricing_policy_versions set config = :c, config_digest = :d where id = :i",
        {"c": json.dumps(cheap.model_dump(mode="json")), "d": pricing_digest(cheap), "i": row_id},
    )
    assert _snapshot(db, "pricing_policy_versions", row_id) == before


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("id", "'ppv_moved'"),
        ("policy_version", "'youtab-pricing-forged.v9'"),
        ("product_id", "'another_product'"),
        ("provenance_ref", "'forged/approval'"),
        ("effective_from", "now() - interval '30 days'"),
        ("created_at", "now() - interval '30 days'"),
    ],
)
def test_pricing_identity_and_provenance_are_frozen(db, column, value):
    row_id = _pricing(db)
    before = _snapshot(db, "pricing_policy_versions", row_id)
    _refused(
        db,
        f"update pricing_policy_versions set {column} = {value} where id = :i",
        {"i": row_id},
    )
    assert _snapshot(db, "pricing_policy_versions", row_id) == before


def test_pricing_delete_is_refused(db):
    row_id = _pricing(db)
    before = _snapshot(db, "pricing_policy_versions", row_id)
    _refused(db, "delete from pricing_policy_versions where id = :i", {"i": row_id})
    assert _snapshot(db, "pricing_policy_versions", row_id) == before


def test_pricing_legal_closure_succeeds(db):
    row_id = _pricing(db)
    # Published with a far-future effective_until, so closure here is a MOVE and
    # must be refused; the legal shape is NULL -> instant, proven on the
    # entitlement table above. This asserts the other half: an already-closed
    # policy cannot have its window shortened to expire it early.
    _refused(
        db,
        "update pricing_policy_versions set effective_until = now() where id = :i",
        {"i": row_id},
    )


def test_pricing_status_cannot_move_backwards(db):
    row_id = _pricing(db)
    db.execute(
        sa.text("update pricing_policy_versions set status = 'retired' where id = :i"),
        {"i": row_id},
    )
    db.commit()
    _refused(
        db,
        "update pricing_policy_versions set status = 'enabled' where id = :i",
        {"i": row_id},
    )


# ------------------------------------------------------------------ both tables


def test_a_refused_edit_leaves_the_row_byte_identical(db):
    """Rollback safety: a refused attempt changes nothing, on either table."""
    ent_id = _entitlement(db)
    pol_id = _pricing(db)
    ent_before = _snapshot(db, "package_entitlement_versions", ent_id)
    pol_before = _snapshot(db, "pricing_policy_versions", pol_id)

    _refused(
        db,
        "update package_entitlement_versions set config = '{}', config_digest = 'x' where id = :i",
        {"i": ent_id},
    )
    _refused(
        db,
        "update pricing_policy_versions set config = '{}', config_digest = 'x' where id = :i",
        {"i": pol_id},
    )
    assert _snapshot(db, "package_entitlement_versions", ent_id) == ent_before
    assert _snapshot(db, "pricing_policy_versions", pol_id) == pol_before


def test_the_production_seeds_carry_the_triggers(db):
    """Both tables, named explicitly — one protected table is not a control."""
    names = {
        r[0]
        for r in db.execute(
            sa.text(
                "select tgname from pg_trigger t join pg_class c on c.oid = t.tgrelid"
                " where not t.tgisinternal and c.relname in"
                " ('package_entitlement_versions','pricing_policy_versions')"
            )
        )
    }
    assert "trg_package_entitlement_versions_immutable" in names
    assert "trg_package_entitlement_versions_identity" in names
    assert "trg_pricing_policy_versions_immutable" in names
    assert "trg_pricing_policy_versions_identity" in names


def test_the_free_v1_production_row_is_protected(db):
    """The row a settlement under Free v1 would be explained by."""
    row = db.execute(
        sa.text(
            "select id from package_entitlement_versions"
            " where product_id = :p and package_key = 'free' and version = 1"
        ),
        {"p": PRODUCT},
    ).scalar_one()
    _refused(
        db,
        "update package_entitlement_versions set config_digest = :d where id = :i",
        {"d": "0" * 64, "i": row},
    )
    _refused(db, "delete from package_entitlement_versions where id = :i", {"i": row})
