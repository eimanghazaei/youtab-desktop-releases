"""Platform kill switch — global read-only mode for the platform.

When ``armed=true``, the ``KillSwitchMiddleware`` returns
``503 kill_switch_active`` for every mutating request (POST / PUT /
PATCH / DELETE) except for a narrow allow-list that the operator needs
in order to unblock (auth, step-up, the kill switch endpoints
themselves, health, metrics).

Design decisions enforced at the DB layer:

* **Single-row table.** ``id`` is a small int and ``ck_single_row``
  restricts it to exactly ``1``. Prevents accidental duplication and
  makes ``SELECT ... FOR UPDATE`` on the singleton straightforward.
* **Armed row must be audited.** ``ck_armed_audited`` requires
  ``armed_at`` and ``armed_by`` to be populated when ``armed=true`` so
  we never end up in a state where the platform is frozen but nobody
  knows who did it.
* **Optimistic concurrency.** ``version`` increments on every flip;
  the routes read+CAS+increment inside a transaction so two simultaneous
  arm/disarm requests can't clobber each other.

The row is seeded (id=1, armed=false, version=0) inside ``upgrade()``
so the middleware never has to handle "row missing" as a state.

Revision ID: 0040_platform_kill_switch
Revises: 0039_user_permissions
Create Date: 2026-07-11
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0040_platform_kill_switch"
down_revision = "0039_user_permissions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "platform_kill_switch",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "armed",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("armed_at", sa.DateTime(timezone=True), nullable=True),
        # user_id of the super_admin who flipped it. Kept as a plain
        # String to match the rest of the schema (no FK — we never want
        # audit-trail integrity to depend on the referenced user still
        # existing).
        sa.Column("armed_by", sa.String(length=255), nullable=True),
        # Username at time of flip — preserves audit continuity even if
        # the user row is later suspended or hard-deleted (GDPR Art. 17).
        sa.Column("armed_by_username", sa.String(length=255), nullable=True),
        # Free-form operator note ("we saw a token leak in commit X").
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
            onupdate=sa.func.now(),
        ),
        # Optimistic-concurrency counter — every flip bumps it by one.
        sa.Column(
            "version",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        # Force singleton: only row id=1 is legal.
        sa.CheckConstraint("id = 1", name="ck_kill_switch_single_row"),
        # Armed state must be fully audited.
        sa.CheckConstraint(
            "(armed = false) OR "
            "(armed_at IS NOT NULL AND armed_by IS NOT NULL)",
            name="ck_kill_switch_armed_audited",
        ),
    )

    # Seed the singleton row so the middleware / routes never observe
    # "row missing" as a distinct state — the only two states are
    # armed=false (default) and armed=true.
    op.execute(
        "INSERT INTO platform_kill_switch "
        "(id, armed, version) VALUES (1, false, 0)"
    )


def downgrade() -> None:
    # Defensive: CI's migration-dry-run job stamps head after a partial
    # Base.metadata.create_all() bootstrap. If ``kill_switch_models`` is
    # ever missing from the CI import list (see .github/workflows/ci.yml),
    # the create_all step won't have created this table, but the
    # subsequent downgrade will still try to drop it. ``IF EXISTS`` makes
    # that path a safe no-op instead of a hard failure. In production
    # the upgrade always creates the table first, so this is equivalent
    # to the plain ``DROP TABLE`` there.
    op.execute("DROP TABLE IF EXISTS platform_kill_switch")
