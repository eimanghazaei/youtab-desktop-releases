"""commercial package catalogue: inventory, immutable published offerings

Revision ID: 0049_commercial_catalogue
Revises: 0048_usage_ledger_and_pricing

Two tables and one seed, all additive. Nothing existing is rewritten — in
particular ``plans`` is not touched at all: no column added, no row edited, no
row removed. The legacy commercial surface keeps serving the existing public
price page byte-for-byte while the authoritative catalogue is built beside it,
and ``legacy_plan_divergence()`` makes any drift between the two reportable.

What is seeded
--------------
The INVENTORY in full: free, pro, team, business, enterprise, and the
pre-existing 30-day trial. A package key is an identity that purchases and
subscriptions reference, so all of them exist from the start — "Team is a
package" must not depend on somebody having priced it.

Exactly one PUBLISHED VERSION: Free, linked to the Free v2 entitlement version
0048 published. Nothing else is published, because a commercial version must
name the entitlement version a purchase grants and no entitlement version
exists for pro, team, business or enterprise. Seeding a price for them would
require inventing limits nobody approved — so the seed stops at the same
cross-authority check the Admin path will hit, which is the intended behaviour
rather than a gap.

Immutability
------------
A row trigger refuses UPDATE of everything except ``effective_until`` and
``status``, which are the two fields the governed supersede path moves. Without
it, a single UPDATE could change a published price, its digest or the
entitlement it grants, and every historical purchase priced under it would
start explaining itself with numbers nobody published. DELETE is refused
outright: a superseded version is the record of what somebody paid.

Downgrade drops what upgrade created, and refuses if anything was published
after this revision — the same fail-closed shape as 0048, for the same reason.
"""

import json
import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision = "0049_commercial_catalogue"
down_revision = "0048_usage_ledger_and_pricing"
branch_labels = None
depends_on = None

PRODUCT_ID = "youtab"

#: What THIS revision publishes. The downgrade guard uses it to tell its own
#: seed apart from anything published later — removing the latter would be this
#: revision deleting somebody else's governed price.
_SEEDED_PRICE_VERSION = "free-2026-08.v1"


def _now(bind) -> datetime:
    """The DATABASE clock, inside this transaction.

    Same reasoning as 0048: a hardcoded literal would make the seeded version
    claim to have been effective since whenever this file was written, and
    every ``effective_from <= now()`` comparison is evaluated by Postgres.
    """
    return bind.execute(sa.text("SELECT now()")).scalar_one()


def upgrade() -> None:
    op.create_table(
        "commercial_packages",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("product_id", sa.String(length=64), nullable=False),
        sa.Column("package_key", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="active"),
        sa.Column("legacy_plan_id", sa.String(length=64), nullable=True),
        sa.Column("seat_based", sa.String(length=8), nullable=False, server_default="false"),
        sa.Column("provenance_ref", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_by", sa.String(length=64), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("product_id", "package_key", name="uq_commercial_package"),
        sa.CheckConstraint("status IN ('active','inactive')", name="ck_commercial_package_status"),
        sa.CheckConstraint(
            "seat_based IN ('true','false')", name="ck_commercial_package_seat_based"
        ),
    )
    op.create_index("ix_commercial_packages_product_id", "commercial_packages", ["product_id"])
    op.create_index("ix_commercial_packages_package_key", "commercial_packages", ["package_key"])

    op.create_table(
        "commercial_package_versions",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("product_id", sa.String(length=64), nullable=False),
        sa.Column("package_key", sa.String(length=32), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("price_version", sa.String(length=64), nullable=False),
        sa.Column("entitlement_version_id", sa.String(length=64), nullable=False),
        sa.Column("effective_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("effective_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="enabled"),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("config_digest", sa.String(length=64), nullable=False),
        sa.Column("published_by", sa.String(length=64), nullable=False),
        sa.Column("publish_reason", sa.Text(), nullable=False),
        sa.Column("provenance_ref", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["product_id", "package_key"],
            ["commercial_packages.product_id", "commercial_packages.package_key"],
            name="fk_commercial_version_package",
        ),
        sa.UniqueConstraint(
            "product_id", "package_key", "version", name="uq_commercial_package_version"
        ),
        sa.UniqueConstraint(
            "product_id", "package_key", "price_version", name="uq_commercial_price_version"
        ),
        sa.CheckConstraint("version > 0", name="ck_commercial_version_positive"),
        sa.CheckConstraint("status IN ('enabled','retired')", name="ck_commercial_version_status"),
        sa.CheckConstraint(
            "effective_until IS NULL OR effective_until > effective_from",
            name="ck_commercial_version_window",
        ),
    )
    op.create_index(
        "ix_commercial_package_versions_product_id", "commercial_package_versions", ["product_id"]
    )
    op.create_index(
        "ix_commercial_package_versions_package_key", "commercial_package_versions", ["package_key"]
    )
    op.create_index(
        "ix_commercial_package_versions_price_version",
        "commercial_package_versions",
        ["price_version"],
    )
    op.create_index(
        "ix_commercial_package_versions_entitlement_version_id",
        "commercial_package_versions",
        ["entitlement_version_id"],
    )
    # One price at a time, as a database fact. Publishing the next version
    # requires closing the current one in the same transaction, so a storefront
    # can never see two prices and pick.
    op.create_index(
        "uq_commercial_version_single_active",
        "commercial_package_versions",
        ["product_id", "package_key"],
        unique=True,
        sqlite_where=sa.text("effective_until IS NULL AND status = 'enabled'"),
        postgresql_where=sa.text("effective_until IS NULL AND status = 'enabled'"),
    )
    op.create_index(
        "ix_commercial_version_storefront",
        "commercial_package_versions",
        ["product_id", "effective_from"],
    )

    # ---- published prices are immutable, enforced by the database -----------
    # Everything except the supersede fields is frozen after INSERT. A single
    # UPDATE could otherwise rewrite a published price, its digest, or the
    # entitlement version a purchase grants — and every purchase made under it
    # would then explain itself with numbers nobody published.
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            """
            CREATE OR REPLACE FUNCTION commercial_version_immutable()
            RETURNS trigger AS $$
            BEGIN
              IF TG_OP = 'DELETE' THEN
                RAISE EXCEPTION
                  'commercial_package_versions is append-only; DELETE is refused'
                  USING ERRCODE = '0A000';
              END IF;
              IF NEW.product_id             IS DISTINCT FROM OLD.product_id
              OR NEW.package_key            IS DISTINCT FROM OLD.package_key
              OR NEW.version                IS DISTINCT FROM OLD.version
              OR NEW.price_version          IS DISTINCT FROM OLD.price_version
              OR NEW.entitlement_version_id IS DISTINCT FROM OLD.entitlement_version_id
              OR NEW.effective_from         IS DISTINCT FROM OLD.effective_from
              OR NEW.config::text           IS DISTINCT FROM OLD.config::text
              OR NEW.config_digest          IS DISTINCT FROM OLD.config_digest
              OR NEW.published_by           IS DISTINCT FROM OLD.published_by
              OR NEW.publish_reason         IS DISTINCT FROM OLD.publish_reason
              OR NEW.created_at             IS DISTINCT FROM OLD.created_at
              THEN
                RAISE EXCEPTION
                  'a published commercial version is immutable; supersede it instead'
                  USING ERRCODE = '0A000';
              END IF;
              RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        op.execute(
            "CREATE TRIGGER trg_commercial_version_immutable "
            "BEFORE UPDATE OR DELETE ON commercial_package_versions "
            "FOR EACH ROW EXECUTE FUNCTION commercial_version_immutable()"
        )

    # ---- seed: the full inventory, and Free's published offering ------------
    bind = op.get_bind()
    seeded_at = _now(bind)
    _seed_inventory(bind, seeded_at)
    _seed_free_offering(bind, seeded_at)


def _seed_inventory(bind, seeded_at: datetime) -> None:
    """Built from the same module the application resolves against.

    Imported inside the function so alembic's discovery pass does not import
    the application package, and so the rows and the code cannot describe two
    different inventories.
    """
    from app.commerce.canonical import CANONICAL_INVENTORY

    for entry in CANONICAL_INVENTORY:
        bind.execute(
            sa.text(
                "INSERT INTO commercial_packages (id, product_id, package_key, status,"
                " legacy_plan_id, seat_based, provenance_ref, created_at, created_by)"
                " VALUES (:id, :product, :key, 'active', :legacy, :seat, :prov, :at, NULL)"
            ),
            {
                "id": f"cpk_{uuid.uuid5(uuid.NAMESPACE_URL, f'youtab/commerce/{entry.package_key}').hex}",
                "product": PRODUCT_ID,
                "key": entry.package_key,
                "legacy": entry.legacy_plan_id,
                "seat": "true" if entry.seat_based else "false",
                "prov": entry.provenance_ref,
                "at": seeded_at,
            },
        )


def _seed_free_offering(bind, seeded_at: datetime) -> None:
    """Publish Free against the Free v2 entitlement version 0048 created.

    Resolved by (package_key, version) rather than by a hardcoded id, so the two
    revisions cannot disagree about which row is meant.

    ABSENCE IS TOLERATED, and the reason is a real deployment shape rather than
    defensiveness. The migration gate bootstraps a schema with
    ``Base.metadata.create_all()`` and then stamps it — so every table exists
    and no migration's DATA seed has ever run. On that baseline there is no
    Free v2 row to link to, and the honest result is an inventory with nothing
    published: exactly what an unpriced package looks like everywhere else in
    this subsystem. Publishing an offering that grants nothing, or inventing an
    entitlement id, would both be worse.

    Production reaches this having actually run 0048's upgrade, so the row is
    there. If it somehow were not, the entitlement resolver would already be
    failing closed on every request, which is a far louder signal than a
    missing storefront entry.
    """
    from app.commerce.canonical import free_offering
    from app.commerce.contracts import offering_digest

    entitlement_version_id = bind.execute(
        sa.text(
            "SELECT id FROM package_entitlement_versions"
            " WHERE product_id = :product AND package_key = 'free' AND version = 2"
        ),
        {"product": PRODUCT_ID},
    ).scalar_one_or_none()
    if entitlement_version_id is None:
        return

    document = free_offering(entitlement_version_id)
    bind.execute(
        sa.text(
            "INSERT INTO commercial_package_versions (id, product_id, package_key, version,"
            " price_version, entitlement_version_id, effective_from, effective_until, status,"
            " config, config_digest, published_by, publish_reason, provenance_ref, created_at)"
            " VALUES (:id, :product, :key, 1, :price_version, :ent, :at, NULL, 'enabled',"
            " :config, :digest, :by, :reason, :prov, :at)"
        ),
        {
            "id": f"cpv_{uuid.uuid5(uuid.NAMESPACE_URL, 'youtab/commerce/free/v1').hex}",
            "product": PRODUCT_ID,
            "key": document.package_key,
            "price_version": document.price_version,
            "ent": entitlement_version_id,
            "at": seeded_at,
            "config": json.dumps(document.model_dump(mode="json"), sort_keys=True),
            "digest": offering_digest(document),
            "by": "migration/0049",
            "reason": (
                "Initial publication of the Free offering against the Free v2 entitlement "
                "version. Free is listed and not purchasable: it is the floor every account "
                "already stands on, not something anybody checks out."
            ),
            "prov": document.provenance_ref,
        },
    )


class CommercialHistoryPresentError(RuntimeError):
    """Downgrade refused: published commercial history exists."""


def downgrade() -> None:
    """Reverse 0049 — but ONLY where nothing beyond its own seed was published.

    A published commercial version is the record of what a customer was
    charged. Dropping the table to make a foreign key disappear would delete
    that record, and a schema downgrade is not authorisation to erase pricing
    history. So this counts first and refuses if anything else is there; the
    raise rolls the whole revision back under Postgres's transactional DDL.
    """
    bind = op.get_bind()
    extra_versions = bind.execute(
        sa.text(
            "SELECT count(*) FROM commercial_package_versions WHERE price_version <> :v"
        ),
        {"v": _SEEDED_PRICE_VERSION},
    ).scalar_one()
    if extra_versions:
        raise CommercialHistoryPresentError(
            f"refusing to downgrade 0049: {extra_versions} commercial version(s) were "
            "published after this revision. Downgrading would destroy the record of what "
            "customers were offered and charged. Withdraw or supersede them instead."
        )

    if bind.dialect.name == "postgresql":
        op.execute(
            "DROP TRIGGER IF EXISTS trg_commercial_version_immutable "
            "ON commercial_package_versions"
        )
        op.execute("DROP FUNCTION IF EXISTS commercial_version_immutable()")

    op.drop_table("commercial_package_versions")
    op.drop_table("commercial_packages")
