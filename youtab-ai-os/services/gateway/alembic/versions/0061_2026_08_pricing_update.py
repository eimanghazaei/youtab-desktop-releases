"""2026-08 pricing update: numeric prices + new promo prices.

Two changes, cohesive because the new prices need both:

1. ``price_monthly`` / ``price_annual`` / ``original_price_monthly`` /
   ``original_price_annual`` are widened from ``Integer`` to
   ``Numeric(10, 2)``. The 2026-08 promo prices include decimals (29.99,
   299.99) which an Integer column cannot hold. Existing integer values
   (18, 25, 48, 60) widen losslessly to X.00. All four price columns are
   widened so the ORM/schema float contract stays in sync with the DB.
2. New 2026-08 promotional prices:
   * ``pro_ai_os``        — 25 → 15 EUR/mo    (original stays 25)
   * ``team_ai_os``       — 60 → 29.99 EUR/mo (original stays 59.99)
   * ``unlimited_ai_os``  — 799 → 299.99 EUR/mo (original stays 799)

Rules honoured:

* The "was" strikethrough price (``original_price_monthly``) is
  preserved — a plan that already had one keeps it; a plan that had
  none receives the documented list price as its original.
* ``sa.cast(..., Numeric(10, 2))`` on every write keeps the values
  exact (no float rounding drift).
* Idempotent: only rows that exist are updated; running twice is a no-op
  for the original-price guard and re-asserts the same new prices.
* Mirrors what the superadmin pricing editor writes (same columns); the
  editor's own audit trail records operator changes going forward.

Revision ID: 0061_2026_08_pricing_update
Revises: 0060_free_v3_monthly_ceiling
Create Date: 2026-08-15
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0061_2026_08_pricing_update"
down_revision = "0060_free_v3_monthly_ceiling"
branch_labels = None
depends_on = None

# (plan_id, new_price, original_price_to_ensure)
PRICE_UPDATES: list[tuple[str, str, str | None]] = [
    ("pro_ai_os", "15", "25"),
    ("team_ai_os", "29.99", "59.99"),
    ("unlimited_ai_os", "299.99", "799"),
]


def upgrade() -> None:
    bind = op.get_bind()

    # 1. Widen the price columns to hold decimal promo prices. All four
    #    price columns are widened so the ORM/schema float contract and the
    #    DB type stay in sync (annual prices can carry cents too).
    for col in ("price_monthly", "price_annual", "original_price_monthly", "original_price_annual"):
        op.alter_column(
            "plans",
            col,
            existing_type=sa.Integer(),
            type_=sa.Numeric(10, 2),
            existing_nullable=True,
        )

    # 2. Apply the new prices.
    plans = sa.table(
        "plans",
        sa.column("id", sa.String),
        sa.column("price_monthly", sa.Numeric(10, 2)),
        sa.column("original_price_monthly", sa.Numeric(10, 2)),
    )
    for plan_id, new_price, original in PRICE_UPDATES:
        bind.execute(
            plans.update()
            .where(plans.c.id == plan_id)
            .values(price_monthly=sa.cast(new_price, sa.Numeric(10, 2)))
        )
        if original is not None:
            bind.execute(
                plans.update()
                .where(plans.c.id == plan_id, plans.c.original_price_monthly.is_(None))
                .values(original_price_monthly=sa.cast(original, sa.Numeric(10, 2)))
            )


def downgrade() -> None:
    """Roll back prices, but keep the widened column types.

    The previous live prices (pro 18, team 48) came from the production DB,
    not from code, so downgrade cannot faithfully restore them for rows that
    were re-priced. It restores the documented list prices instead; operators
    who need the exact prior values restore from the pre-migration backup the
    deploy pipeline takes. The columns stay Numeric(10, 2) — narrowing back
    to Integer would silently truncate the 29.99/299.99 values on any row
    that kept them.
    """
    bind = op.get_bind()
    plans = sa.table(
        "plans",
        sa.column("id", sa.String),
        sa.column("price_monthly", sa.Numeric(10, 2)),
    )
    list_prices: dict[str, str] = {
        "pro_ai_os": "25",
        "team_ai_os": "59.99",
        "unlimited_ai_os": "799",
    }
    for plan_id, price in list_prices.items():
        bind.execute(
            plans.update()
            .where(plans.c.id == plan_id)
            .values(price_monthly=sa.cast(price, sa.Numeric(10, 2)))
        )
