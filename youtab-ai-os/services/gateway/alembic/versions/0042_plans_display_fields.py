"""Owner-tier plan management: display fields for the public price page.

Extends ``plans`` with everything the public /price page needs to
render dynamically from the DB instead of hardcoded HTML. Adds:

* ``original_price_monthly`` / ``original_price_annual`` — the
  strikethrough "was" price shown on the marketing tier card.
  Nullable — rows without an original price render only the current
  price (no discount marker).
* ``display_name`` — the short marketing label (``PRO``, ``UNLIMITE``).
  Falls back to ``name`` when null so old rows keep rendering.
* ``features`` (JSON) — list of feature bullets for the ``<ul>`` in
  the tier card. Stored as JSON array of strings.
* ``cta_label`` / ``cta_link`` — button text + target URL on the
  tier card.
* ``period_label`` — the small unit next to the price (``/mo``,
  ``/seat``, ``/month``).
* ``display_order`` — sort order on the public page (ascending).
* ``highlighted`` — the "pop" class on the marketing card. Boolean
  with server-default false so existing rows come out unmarked.

All new columns are nullable (except ``highlighted``, which
server-defaults to false) so existing production rows require no
data fix.

Revision ID: 0042_plans_display_fields
Revises: 0041_plans_pricing_audit
Create Date: 2026-07-11
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0042_plans_display_fields"
down_revision = "0041_plans_pricing_audit"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("plans", sa.Column("original_price_monthly", sa.Integer(), nullable=True))
    op.add_column("plans", sa.Column("original_price_annual", sa.Integer(), nullable=True))
    op.add_column("plans", sa.Column("display_name", sa.String(length=64), nullable=True))
    op.add_column("plans", sa.Column("features", sa.JSON(), nullable=True))
    op.add_column("plans", sa.Column("cta_label", sa.String(length=64), nullable=True))
    op.add_column("plans", sa.Column("cta_link", sa.String(length=255), nullable=True))
    op.add_column("plans", sa.Column("period_label", sa.String(length=32), nullable=True))
    op.add_column("plans", sa.Column("display_order", sa.Integer(), nullable=True))
    op.add_column(
        "plans",
        sa.Column(
            "highlighted",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )


def downgrade() -> None:
    op.drop_column("plans", "highlighted")
    op.drop_column("plans", "display_order")
    op.drop_column("plans", "period_label")
    op.drop_column("plans", "cta_link")
    op.drop_column("plans", "cta_label")
    op.drop_column("plans", "features")
    op.drop_column("plans", "display_name")
    op.drop_column("plans", "original_price_annual")
    op.drop_column("plans", "original_price_monthly")
