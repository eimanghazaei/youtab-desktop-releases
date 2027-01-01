"""package entitlements: versioned entitlement documents + payment verification

Revision ID: 0047_package_entitlements
Revises: 0046_language_preferences

Two changes and one seed, all additive.

1. ``package_entitlement_versions`` — one row per published version of what a
   package allows. The partial unique index is the control: exactly one
   open-ended enabled version may exist per package and product, so "which
   entitlement is in force" can never be ambiguous at the database level.

2. Three nullable columns on ``subscriptions``. Nullable with no server default
   is deliberate and load-bearing: every existing row therefore has
   ``package_key IS NULL`` and ``payment_verified_at IS NULL``, which the
   resolver reads as "grants no paid package". That is the safe direction. A
   backfill setting ``package_key='pro'`` for every row whose ``status`` reads
   ``'active'`` would grant paid entitlements to rows that were never
   payment-verified — the exact defect this migration exists to make
   impossible — so no backfill is performed here.

3. The canonical Free v1 document. Seeded rather than assumed so that Free is a
   published, digest-checked version like any other, and so the resolver has
   exactly one code path for Free and Paid.

Downgrade drops what upgrade created and nothing else. No historical usage is
touched, because this revision creates none.
"""

import json
import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision = "0047_package_entitlements"
down_revision = "0046_language_preferences"
branch_labels = None
depends_on = None


# The seed is written from the same module the application resolves against, so
# the row and the code cannot describe different Free packages. Imported inside
# the function to keep migration import side effects out of alembic's discovery
# pass.
def _free_v1_seed() -> dict:
    from app.entitlements.free_v1 import (
        FREE_ENTITLEMENT_VERSION,
        FREE_PACKAGE_KEY,
        FREE_PRICING_POLICY_VERSION,
        FREE_V1_DIGEST,
        FREE_V1_DOCUMENT,
    )

    return {
        "id": f"pev_{uuid.uuid5(uuid.NAMESPACE_URL, 'youtab/entitlement/free/v1').hex}",
        "package_key": FREE_PACKAGE_KEY,
        "product_id": "youtab",
        "version": FREE_ENTITLEMENT_VERSION,
        "effective_from": datetime(2026, 8, 2, tzinfo=UTC),
        "effective_until": None,
        "status": "enabled",
        "config": FREE_V1_DOCUMENT.model_dump(mode="json"),
        "config_digest": FREE_V1_DIGEST,
        "pricing_policy_version": FREE_PRICING_POLICY_VERSION,
        "provenance_ref": "owner/free-plan-policy-v1-2026-08-02",
        "created_at": datetime(2026, 8, 2, tzinfo=UTC),
    }


def upgrade() -> None:
    op.create_table(
        "package_entitlement_versions",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("package_key", sa.String(length=32), nullable=False),
        sa.Column("product_id", sa.String(length=64), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("effective_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("effective_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="enabled"),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("config_digest", sa.String(length=64), nullable=False),
        sa.Column("pricing_policy_version", sa.String(length=64), nullable=False),
        sa.Column("provenance_ref", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "product_id", "package_key", "version", name="uq_package_entitlement_version"
        ),
        sa.CheckConstraint("version > 0", name="ck_package_entitlement_version_positive"),
        sa.CheckConstraint(
            "status IN ('enabled', 'retired')", name="ck_package_entitlement_status"
        ),
    )
    op.create_index(
        "ix_package_entitlement_versions_package_key",
        "package_entitlement_versions",
        ["package_key"],
    )
    op.create_index(
        "ix_package_entitlement_versions_product_id",
        "package_entitlement_versions",
        ["product_id"],
    )
    # One in-force version per package and product, enforced by the database.
    op.create_index(
        "uq_package_entitlement_single_active",
        "package_entitlement_versions",
        ["product_id", "package_key"],
        unique=True,
        sqlite_where=sa.text("effective_until IS NULL AND status = 'enabled'"),
        postgresql_where=sa.text("effective_until IS NULL AND status = 'enabled'"),
    )

    # Payment verification on the existing subscription record. NULL everywhere
    # after this migration, which resolves to Free — see the module docstring.
    op.add_column("subscriptions", sa.Column("package_key", sa.String(length=32), nullable=True))
    # `subscriptions` indexes org_id, product_id and plan_id; package_key is the
    # same kind of lookup key and gets the same treatment. Declared on the model
    # too — a model index without a migration is exactly the drift `alembic
    # check` exists to catch.
    op.create_index("ix_subscriptions_package_key", "subscriptions", ["package_key"])
    op.add_column(
        "subscriptions",
        sa.Column("payment_verified_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "subscriptions",
        sa.Column("payment_verification_ref", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "subscriptions",
        sa.Column("current_period_end", sa.DateTime(timezone=True), nullable=True),
    )

    seed = _free_v1_seed()
    bind = op.get_bind()
    bind.execute(
        sa.text(
            "INSERT INTO package_entitlement_versions "
            "(id, package_key, product_id, version, effective_from, effective_until, "
            " status, config, config_digest, pricing_policy_version, provenance_ref, created_at) "
            "VALUES (:id, :package_key, :product_id, :version, :effective_from, "
            " :effective_until, :status, :config, :config_digest, :pricing_policy_version, "
            " :provenance_ref, :created_at)"
        ),
        {**seed, "config": json.dumps(seed["config"], sort_keys=True)},
    )


def downgrade() -> None:
    op.drop_column("subscriptions", "current_period_end")
    op.drop_column("subscriptions", "payment_verification_ref")
    op.drop_column("subscriptions", "payment_verified_at")
    op.drop_index("ix_subscriptions_package_key", table_name="subscriptions")
    op.drop_column("subscriptions", "package_key")
    op.drop_index("uq_package_entitlement_single_active", table_name="package_entitlement_versions")
    op.drop_index(
        "ix_package_entitlement_versions_product_id", table_name="package_entitlement_versions"
    )
    op.drop_index(
        "ix_package_entitlement_versions_package_key", table_name="package_entitlement_versions"
    )
    op.drop_table("package_entitlement_versions")
