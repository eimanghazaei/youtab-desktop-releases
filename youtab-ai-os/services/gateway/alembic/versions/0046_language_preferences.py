"""language preferences: explicit user-profile and thread language

Revision ID: 0046_language_preferences
Revises: 0045_voice_call_idempotency

Both columns are nullable with NO server default, and that is deliberate.

NULL means "the user never chose", which is a different fact from "the user
chose English". The resolver treats NULL as absent and falls through to the
next precedence rule, so an existing account keeps mirroring the language it
writes in. Backfilling every row to 'en-US' would silently convert millions of
non-decisions into explicit English preferences and pin Persian speakers to
English answers — the opposite of the policy, which makes English the
*fallback*, not a cap.

New accounts therefore also start NULL and resolve to English via the platform
fallback; no write is needed to get the required default.
"""

import sqlalchemy as sa
from alembic import op

revision = "0046_language_preferences"
down_revision = "0045_voice_call_idempotency"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # BCP 47 codes are short ("en-US", "fa-IR"); 16 matches the existing
    # oauth_accounts.locale_at_link column so the two agree in width.
    op.add_column(
        "users",
        sa.Column("language", sa.String(length=16), nullable=True),
    )
    op.add_column(
        "youtab_chat_thread",
        sa.Column("language", sa.String(length=16), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("youtab_chat_thread", "language")
    op.drop_column("users", "language")
