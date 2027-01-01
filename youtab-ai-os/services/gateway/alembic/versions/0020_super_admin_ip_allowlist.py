"""Phase 5.F.1.4.b — super_admin_ip_allowlist table.

Per-super_admin IP allow-list with CIDR support (IPv4 + IPv6) for
gating privileged MFA recovery endpoints (Phase 5.F.1.2 + 5.F.1.3).
See ``docs/progress/PHASE_05_F_1_4_b_DESIGN.md`` for the full design,
threat model, and bootstrap/break-glass procedure.

Design highlights enforced at the DB layer:

* CHECK constraint on the ``status`` enum
  (``active``/``disabled``/``expired``).
* CHECK constraint on ``cidr_family`` (``ipv4``/``ipv6``).
* CHECK constraint that ``disabled`` rows have both ``disabled_at``
  and ``disabled_by_user_id`` populated (audit trail integrity).
* ``expires_at_overdue`` flag for the last-entry sweep protection
  invariant (§5 #9 of the design doc) — when lazy expiration would
  retire a user's last active entry, the sweep flips this flag
  instead of changing status.

**SQL safety (5.F migration lesson re-applied):** uses SQLAlchemy
``CheckConstraint`` objects exclusively. No raw ``op.execute()`` with
embedded quotes anywhere.

Revision ID: 0020_super_admin_ip_allowlist
Revises: 0019_mfa_recovery_requests
Create Date: 2026-05-14
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0020_super_admin_ip_allowlist"
down_revision = "0019_mfa_recovery_requests"
branch_labels = None
depends_on = None


# Mirrored in app.db.admin_ip_allowlist_models.STATUS_VALUES. Update
# both in lockstep with a paired migration.
_STATUS_VALUES = ("active", "disabled", "expired")
_FAMILY_VALUES = ("ipv4", "ipv6")


def upgrade() -> None:
    op.create_table(
        "super_admin_ip_allowlist",
        sa.Column("id", sa.String(), primary_key=True),
        # The super_admin this entry belongs to.
        sa.Column("user_id", sa.String(), nullable=False, index=True),
        # CIDR string ('192.168.1.0/24' or '2001:db8::/32'). Validated
        # at the application layer via ipaddress.ip_network() before
        # insert.
        sa.Column("cidr", sa.String(length=64), nullable=False),
        # Derived at write time from the CIDR — speeds up family-scoped
        # scans without needing a function index.
        sa.Column("cidr_family", sa.String(length=8), nullable=False),
        sa.Column("label", sa.String(length=128), nullable=False),
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
            server_default="active",
        ),
        sa.Column(
            "created_by_user_id", sa.String(), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        # Optional auto-expiry timestamp.
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        # Updated by the matcher on successful match.
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        # Phase 5.F.1.4.b §5 #9 (operator requirement 2026-05-14):
        # When lazy-expiration sweep would retire a user's LAST active
        # entry, the sweep flips this flag instead of changing status.
        # The entry continues to match for allow-list purposes. To
        # actually retire it, the operator must call DELETE with
        # acknowledge_lockout=true.
        sa.Column(
            "expires_at_overdue",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("disabled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "disabled_by_user_id", sa.String(), nullable=True
        ),
        sa.Column("disabled_reason", sa.Text(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
            onupdate=sa.func.now(),
        ),
        # ---- CHECK constraints — Phase 5.F.1.4.b §5 ----
        sa.CheckConstraint(
            "status IN ("
            + ", ".join(f"'{s}'" for s in _STATUS_VALUES)
            + ")",
            name="ck_admin_ip_allowlist_status_enum",
        ),
        sa.CheckConstraint(
            "cidr_family IN ("
            + ", ".join(f"'{f}'" for f in _FAMILY_VALUES)
            + ")",
            name="ck_admin_ip_allowlist_family_enum",
        ),
        # Disabled rows must record who/when (audit-trail integrity,
        # §5 #6).
        sa.CheckConstraint(
            "(status != 'disabled') OR "
            "(disabled_at IS NOT NULL AND disabled_by_user_id IS NOT NULL)",
            name="ck_admin_ip_allowlist_disabled_audited",
        ),
    )

    # ---- Indexes ----
    # Hot path: matcher fetches a user's active rows.
    op.create_index(
        "ix_admin_ip_allowlist_user_status",
        "super_admin_ip_allowlist",
        ["user_id", "status"],
    )
    # Lazy-expiration sweep + future cleanup jobs.
    op.create_index(
        "ix_admin_ip_allowlist_status_expires",
        "super_admin_ip_allowlist",
        ["status", "expires_at"],
    )
    # Who's been adding entries.
    op.create_index(
        "ix_admin_ip_allowlist_creator_time",
        "super_admin_ip_allowlist",
        ["created_by_user_id", "created_at"],
    )
    # Small optimisation: filter by family without scanning the cidr text.
    op.create_index(
        "ix_admin_ip_allowlist_family",
        "super_admin_ip_allowlist",
        ["cidr_family"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_admin_ip_allowlist_family",
        table_name="super_admin_ip_allowlist",
    )
    op.drop_index(
        "ix_admin_ip_allowlist_creator_time",
        table_name="super_admin_ip_allowlist",
    )
    op.drop_index(
        "ix_admin_ip_allowlist_status_expires",
        table_name="super_admin_ip_allowlist",
    )
    op.drop_index(
        "ix_admin_ip_allowlist_user_status",
        table_name="super_admin_ip_allowlist",
    )
    op.drop_table("super_admin_ip_allowlist")
