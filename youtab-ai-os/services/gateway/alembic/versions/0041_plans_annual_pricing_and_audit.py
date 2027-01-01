"""Owner-tier pricing: annual price + who-last-changed audit on ``plans``.

Adds three nullable columns to the existing ``plans`` table so a
super_admin can price both monthly and annual billing periods without
a data-fix migration on existing rows, and so every price change is
traceable at the row level in addition to the ``auth_audit_log``
event trail.

Columns:

* ``price_annual`` (Integer, nullable) — annual price in the SAME
  unit the existing ``price_monthly`` uses (see
  ``app/db/plan_models.py``). Null means "annual not offered for
  this plan".
* ``last_price_change_at`` (TIMESTAMP, nullable) — when the price
  was last flipped. Null on rows that haven't been touched since
  this migration landed.
* ``last_price_change_by`` (String(255), nullable) — user_id of the
  super_admin who flipped the price. No FK — audit continuity must
  survive user deletion (same rule the kill switch model uses).

Downgrade drops all three columns. Safe on empty rows (existing
production plans just lose their audit-continuity metadata; monthly
price stays as-is).

Revision ID: 0041_plans_pricing_audit
Revises: 0040_platform_kill_switch
Create Date: 2026-07-11
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0041_plans_pricing_audit"
down_revision = "0040_platform_kill_switch"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "plans",
        sa.Column("price_annual", sa.Integer(), nullable=True),
    )
    op.add_column(
        "plans",
        sa.Column("last_price_change_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "plans",
        sa.Column("last_price_change_by", sa.String(length=255), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("plans", "last_price_change_by")
    op.drop_column("plans", "last_price_change_at")
    op.drop_column("plans", "price_annual")
