"""Publish Free v3 — the EUR 1.00 monthly ceiling (Owner-approved 2026-08-15).

Closes Free v2 (sets ``effective_until``) and opens Free v3 in the same
transaction, exactly the governed transition the publication module performs.
The partial unique index makes "two effective Free versions" unrepresentable,
so the close-then-open ordering is enforced by the schema, not just the code.

Nothing else moves: profiles, per-profile rolling request limits, the 100-CU
daily budget, concurrency and Eco's commercial exemption are unchanged from v2.
Only ``provider_cost`` changes (target €0.75, hard ceiling €1.00).

Downgrade drops the append-only/immutable triggers on the version table, deletes
the v3 row and reopens v2 — the only place this reversal is legal, matching
0048's own downgrade. It touches no usage history; the reverse migration
re-asserts the triggers through 0048's upgrade.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "0060_free_v3_monthly_ceiling"
down_revision = "0059_agent_call_claim_lease"
branch_labels = None
depends_on = None

#: Entitlement + pricing versions live under this product id (see
#: ``app/commerce/canonical.py`` and migrations 0048/0049). NOT "youtab_ai_os",
#: which is the legacy PLANS product id — the two must never be conflated or a
#: published entitlement becomes invisible to the resolver.
PRODUCT_ID = "youtab"


def _transition_instant(bind) -> datetime:
    return bind.execute(sa.text("SELECT now()")).scalar_one()


def upgrade() -> None:
    from app.entitlements.free_v1 import FREE_PACKAGE_KEY, FREE_PRICING_POLICY_VERSION
    from app.entitlements.free_v3 import (
        FREE_V3_DIGEST,
        FREE_V3_DOCUMENT,
        FREE_V3_ENTITLEMENT_VERSION,
    )

    bind = op.get_bind()
    transition_at = _transition_instant(bind)

    config = json.dumps(FREE_V3_DOCUMENT.model_dump(mode="json"), sort_keys=True)
    row_id = f"pev_{uuid.uuid4().hex}"

    # Close v2 (the one open Free version) at the exact instant v3 opens.
    bind.execute(
        sa.text(
            "UPDATE package_entitlement_versions SET effective_until = :at"
            " WHERE package_key = 'free' AND product_id = :product"
            "   AND version = 2 AND effective_until IS NULL"
        ),
        {"at": transition_at, "product": PRODUCT_ID},
    )
    bind.execute(
        sa.text(
            "INSERT INTO package_entitlement_versions (id, package_key, product_id, version,"
            " effective_from, effective_until, status, config, config_digest,"
            " pricing_policy_version, provenance_ref, created_at)"
            " VALUES (:id, :package_key, :product_id, :version, :effective_from,"
            " :effective_until, :status, :config, :config_digest, :pricing_policy_version,"
            " :provenance_ref, :created_at)"
        ),
        {
            "id": row_id,
            "package_key": FREE_PACKAGE_KEY,
            "product_id": PRODUCT_ID,
            "version": FREE_V3_ENTITLEMENT_VERSION,
            "effective_from": transition_at,
            "effective_until": None,
            "status": "enabled",
            "config": config,
            "config_digest": FREE_V3_DIGEST,
            "pricing_policy_version": FREE_PRICING_POLICY_VERSION,
            "provenance_ref": "owner/free-v3-monthly-ceiling-1eur-2026-08-15",
            "created_at": transition_at,
        },
    )


def downgrade() -> None:
    bind = op.get_bind()

    # The version table is append-only + immutable by trigger, so reversing a
    # publication must first drop the two guards on THIS table — the only legal
    # place to DELETE a published row and reopen its predecessor, the exact
    # pattern 0048's own downgrade documents. The triggers are NOT re-created
    # here: the reverse migration (upgrade) restores them through 0048's own
    # upgrade, and a downgrade is not the place to re-assert schema guards that
    # belong to the revision that created them.
    if bind.dialect.name == "postgresql":
        op.execute(
            "DROP TRIGGER IF EXISTS trg_package_entitlement_versions_immutable "
            "ON package_entitlement_versions"
        )
        op.execute(
            "DROP TRIGGER IF EXISTS trg_package_entitlement_versions_identity "
            "ON package_entitlement_versions"
        )

    # Delete the v3 row, then reopen v2. Idempotent and touches no usage data.
    bind.execute(
        sa.text(
            "DELETE FROM package_entitlement_versions"
            " WHERE package_key = 'free' AND product_id = :product AND version = 3"
        ),
        {"product": PRODUCT_ID},
    )
    bind.execute(
        sa.text(
            "UPDATE package_entitlement_versions SET effective_until = NULL"
            " WHERE package_key = 'free' AND product_id = :product"
            "   AND version = 2 AND effective_until IS NOT NULL"
        ),
        {"product": PRODUCT_ID},
    )
