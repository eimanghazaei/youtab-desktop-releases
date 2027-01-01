"""users: drop legacy single-column UNIQUE(username) — Phase 5.0 follow-up.

The Phase 0 ``users.users_username_key`` UNIQUE constraint was on the
``username`` column alone — which is wrong for a multi-tenant platform.
Phase 5.0 added the correct ``ix_users_org_username`` UNIQUE on
``(org_id, username)``. This migration drops the legacy single-column
UNIQUE, which was crashing ``ensure_bootstrap_admin`` because creating
a `_platform` admin named "admin" collided with the org_youtab admin
named "admin".

Revision ID: 0013_drop_legacy_users_username_key
Revises: 0012_db_users_production_auth
Create Date: 2026-05-12
"""
from __future__ import annotations

from alembic import op

revision = "0013_drop_legacy_users_username_key"
down_revision = "0012_db_users_production_auth"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ``IF EXISTS`` — idempotent on environments where the constraint was
    # already dropped manually during the Phase 5.0 bring-up.
    op.execute("ALTER TABLE users DROP CONSTRAINT IF EXISTS users_username_key")


def downgrade() -> None:
    # Restoring the single-column UNIQUE would break Phase 5.0
    # multi-tenant uniqueness; this is intentionally a one-way migration.
    pass
