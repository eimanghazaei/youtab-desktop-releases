"""Phase B.3.c.1 — per-user ``permissions`` column on ``users``.

Adds a JSON-array column ``permissions`` to the ``users`` table so a
super_admin can grant a fine-grained capability list to any admin they
create (e.g. an admin that can only *read* users vs one who can also
suspend/delete).

The role field on ``users`` stays as-is (coarse-grained identity gate
enforced by ``require_role`` / ``require_any_role``). The new column
adds a **capability layer** enforced by the new
``require_permission(perm)`` FastAPI dep in ``app.auth.dependencies``.
Both gates run in front of destructive endpoints:

    role_check          (identity — who you are)
        AND
    permission_check    (capability — what you can do)
        AND
    step_up_check       (fresh verification — proof of presence)

**Column shape**::

    permissions  JSON  NOT NULL  DEFAULT '[]'

The JSON payload is a plain list of permission strings drawn from
``app.auth.permissions_catalog.PERMISSIONS``. Examples:

    []                                                # no capabilities
    ["users:read"]                                    # read-only
    ["users:read", "users:create", "users:update"]    # full user mgr
    ["orgs:read", "billing:read"]                     # observer

Validation of each string against the catalog happens at the service
layer (:func:`app.auth.db_users.create_user`) — the DB stores whatever
list was set, so upgrading the catalog does not require a data-fix
migration on existing rows.

**super_admin bypass.** Rows with ``role='super_admin'`` ignore the
column entirely: the dep short-circuits to allow. This means bootstrap
rows and legacy super_admins keep working without a permissions
backfill (they inherit ``[]`` on migration, which is fine because
their check never reads it).

**No CHECK constraint on JSON contents.** SQLite JSON support is
uneven and Postgres CHECKs over JSON are awkward; validation belongs
in the service layer anyway (that layer already runs on both dialects
during tests).

**Portability.** Uses ``sa.JSON`` which maps to ``jsonb`` on Postgres
and ``TEXT`` (with JSON accessors) on SQLite. Existing 0038 columns
use ``sa.String`` / ``sa.DateTime(timezone=True)`` only, so this is
the first JSON column on ``users`` — same pattern as
``managed_number_models.capabilities`` (5.F.1.4.f).

**Backfill.** Existing rows get ``[]`` via ``server_default``. That
means every non-super-admin user starts with zero capabilities and
must be granted permissions by a super_admin before they can do
anything destructive. This is intentionally strict (deny-by-default,
OWASP A01).

**Downgrade.** Drops the column. Any grants are lost — deliberate, the
downgrade is a rollback path, not a data-preserving migration.

Revision ID: 0039_user_permissions
Revises: 0038_step_up_pending
Create Date: 2026-07-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0039_user_permissions"
down_revision = "0038_step_up_pending"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Add the column with a server-side default so backfill is atomic
    # and every existing row lands with an empty list. Deny-by-default
    # matches the OWASP A01 principle of least privilege.
    op.add_column(
        "users",
        sa.Column(
            "permissions",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
    )


def downgrade() -> None:
    # Defensive drop — matches the 0038 pattern where a partially
    # applied migration must still yield a clean rollback path in CI.
    op.drop_column("users", "permissions")
