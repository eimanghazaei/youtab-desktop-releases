"""voice calls: per-call agent instructions written by the user

``voice_calls.message`` is the opening line — the first thing the agent
says. There has never been a place for the rest of the brief: what the
call is for, what to ask, how to answer what the other side asks back.
That behaviour came only from the tenant-wide agent persona, so two
calls placed by the same user for completely different purposes were
given identical instructions.

This column carries the per-call brief. It is appended to the persona
rather than replacing it, so "you are Youtab, a real person on a phone
call" survives and the brief adds the purpose.

Nullable with no default: NULL means the user wrote no brief, which is
different from an empty one, and existing rows must keep meaning
"persona only".

Revision ID: 0050_voice_call_instructions
Revises: 0049_commercial_catalogue

Rebased onto 0049_commercial_catalogue
--------------------------------------
Authored as 0049 while `feat/usage-ledger-and-reservation` was still an
open branch, on the then-current head 0047_package_entitlements. That
branch has since merged (#205), bringing 0048_usage_ledger_and_pricing
and 0049_commercial_catalogue with it, so this revision now chains off
the new head instead.

The merge note this replaces said the second branch to land re-points
its own down_revision. This is that branch, and this is that re-point.
Nothing else moves: the revision only adds one nullable column and
touches no table the ledger or the catalogue owns.
"""

import sqlalchemy as sa
from alembic import op

revision = "0050_voice_call_instructions"
down_revision = "0049_commercial_catalogue"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "voice_calls",
        sa.Column("call_instructions", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("voice_calls", "call_instructions")
