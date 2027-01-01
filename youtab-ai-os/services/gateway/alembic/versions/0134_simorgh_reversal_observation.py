"""Retain bounded cumulative PSP reversal observations on frozen purchases.

Revision ID: 0134_simorgh_reversal_observation
Revises: 0133_simorgh_api_invoice
"""

import sqlalchemy as sa
from alembic import op

revision = "0134_simorgh_reversal_observation"
down_revision = "0133_simorgh_api_invoice"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("simorgh_api_purchases", sa.Column(
        "refunded_minor", sa.BigInteger(), nullable=False, server_default="0",
    ))
    op.add_column("simorgh_api_purchases", sa.Column(
        "charged_back_minor", sa.BigInteger(), nullable=False, server_default="0",
    ))
    op.add_column("simorgh_api_purchases", sa.Column(
        "reversal_observed_at", sa.DateTime(timezone=True), nullable=True,
    ))
    op.create_check_constraint(
        "ck_simorgh_purchase_reversal_bounds", "simorgh_api_purchases",
        "refunded_minor >= 0 AND charged_back_minor >= 0 "
        "AND refunded_minor + charged_back_minor <= gross_minor",
    )
    op.execute("""
        CREATE OR REPLACE FUNCTION simorgh_purchase_frozen() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF (to_jsonb(NEW) - 'state' - 'provider_payment_id' - 'paid_at'
                  - 'refunded_minor' - 'charged_back_minor' - 'reversal_observed_at')
               IS DISTINCT FROM
               (to_jsonb(OLD) - 'state' - 'provider_payment_id' - 'paid_at'
                  - 'refunded_minor' - 'charged_back_minor' - 'reversal_observed_at')
               OR (OLD.state = 'refunded' AND NEW.state <> 'refunded')
               OR NEW.refunded_minor < OLD.refunded_minor
               OR NEW.charged_back_minor < OLD.charged_back_minor
               OR (NEW.state <> 'refunded' AND (NEW.refunded_minor > 0
                    OR NEW.charged_back_minor > 0 OR NEW.reversal_observed_at IS NOT NULL))
               OR ((NEW.refunded_minor > OLD.refunded_minor
                    OR NEW.charged_back_minor > OLD.charged_back_minor)
                    AND (NEW.reversal_observed_at IS NULL
                         OR (OLD.reversal_observed_at IS NOT NULL
                             AND NEW.reversal_observed_at <= OLD.reversal_observed_at)))
               OR (OLD.reversal_observed_at IS NOT NULL
                   AND (NEW.reversal_observed_at IS NULL
                        OR NEW.reversal_observed_at < OLD.reversal_observed_at)) THEN
                RAISE EXCEPTION 'Simorgh purchase authority or reversal evidence is immutable';
            END IF;
            RETURN NEW;
        END;
        $$
    """)


def downgrade() -> None:
    if op.get_bind().execute(sa.text(
        "SELECT 1 FROM simorgh_api_purchases WHERE refunded_minor > 0 "
        "OR charged_back_minor > 0 OR reversal_observed_at IS NOT NULL LIMIT 1"
    )).first():
        raise RuntimeError("verified reversal observations must not be erased")
    op.execute("""
        CREATE OR REPLACE FUNCTION simorgh_purchase_frozen() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF (to_jsonb(NEW) - 'state' - 'provider_payment_id' - 'paid_at')
               IS DISTINCT FROM
               (to_jsonb(OLD) - 'state' - 'provider_payment_id' - 'paid_at') THEN
                RAISE EXCEPTION 'Simorgh purchase authority is immutable';
            END IF;
            RETURN NEW;
        END;
        $$
    """)
    op.drop_constraint("ck_simorgh_purchase_reversal_bounds", "simorgh_api_purchases")
    op.drop_column("simorgh_api_purchases", "reversal_observed_at")
    op.drop_column("simorgh_api_purchases", "charged_back_minor")
    op.drop_column("simorgh_api_purchases", "refunded_minor")
