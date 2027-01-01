"""Phase B.1 — oauth_accounts table (Google + Apple linkage).

Introduces per-user OAuth provider linkage for the Phase 5.AUTH public
sign-in flow (ADR-0016 email + OAuth-only auth). One row per
(user, provider) link. Multiple providers per user supported. Same
OAuth account cannot link to two different Youtab users concurrently
(partial UNIQUE on active rows only — see §UNIQUE below).

Provider set (§CHECK constraint):
* ``google``  — OpenID Connect via Google Identity
* ``apple``   — Sign in with Apple

Additional providers (Microsoft, GitHub) require:
1. Extend the ``_PROVIDER_VALUES`` tuple below
2. Ship a companion migration that drops+recreates the CHECK constraint
   with the extended list (mirror pattern from 0033/0034/0035)

**Lifecycle**::

    Row inserted at OAuth callback (state validated + tokens exchanged).
    -> ``revoked=false``, ``last_verified_at`` updated on every OAuth
       login.
    -> User unlinks via Settings > Security -> ``revoked=true``,
       ``revoked_at`` set, ``revoked_by_user_id`` recorded, row retained
       for audit (Phase 5.0 pattern).
    -> Re-link permitted: since the partial UNIQUE only covers
       ``revoked=false`` rows, the same provider_user_id may re-appear
       under a different user_id after being revoked.

OWASP mapping:
* A02 — no OAuth access/refresh tokens persisted at rest. Only the
        provider's stable subject identifier (``provider_user_id``,
        the OIDC ``sub`` claim) is stored. Login flow re-fetches
        userinfo on each auth via short-lived provider tokens which
        are discarded at end of request.
* A04 — provider is a closed enum (CHECK constraint); revocation
        preserves audit trail (CHECK constraint requires timestamps
        + actor on revoked rows).
* A07 — partial UNIQUE prevents same-account takeover across Youtab
        accounts while an active link exists.
* A09 — soft-delete + revoked_by_user_id + revoked_reason preserved
        for auth_audit_log correlation.

**Tenant isolation.** Every query MUST filter on ``org_id``. The
column is denormalized from ``users.org_id`` at insert time to speed
up per-tenant scans without a join.

**Ordering of columns intentional** — audit-trail metadata grouped at
tail, immutable identifiers at head.

**Downgrade caveat.** Any oauth_accounts rows present at downgrade
are lost. Deliberate: if we've shipped OAuth to prod and then roll
back the table, the linkage semantics disappear and users would
otherwise think they still had Google/Apple sign-in. Fail-loud by
data loss is preferable to silent behavioural drift.

**SQL safety:** uses only ``op.create_table`` + ``op.create_index``
+ ``op.create_check_constraint`` + ``sa.CheckConstraint`` inline. No
raw ``op.execute()``.

Revision ID: 0036_oauth_accounts
Revises: 0035_mfa_recovery_portable
Create Date: 2026-07-04
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text


revision = "0036_oauth_accounts"
down_revision = "0035_mfa_recovery_portable"
branch_labels = None
depends_on = None


# Mirrored in app.auth.oauth_models.PROVIDER_VALUES. Update both in
# lockstep with a paired migration if new providers are added (mirror
# 0033 pattern for CHECK-constraint extensions).
_PROVIDER_VALUES: tuple[str, ...] = ("google", "apple")


def upgrade() -> None:
    op.create_table(
        "oauth_accounts",
        # ---- Immutable identifiers -----------------------------------
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(),
            sa.ForeignKey("users.id"),
            nullable=False,
            index=True,
        ),
        # Denormalized from users.org_id at insert time for tenant-
        # scoped scans without join. Any drift is a bug — application
        # layer MUST NOT allow user org_id to mutate while linked
        # OAuth accounts exist.
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        # Provider enum. CHECK-constrained below.
        sa.Column("provider", sa.String(length=32), nullable=False),
        # OIDC 'sub' claim — the provider's stable subject identifier.
        # Never a mutable identifier (email is mutable, sub is not).
        sa.Column(
            "provider_user_id", sa.String(length=255), nullable=False
        ),
        # ---- Snapshot of provider profile at link time --------------
        # Email observed at link time. May diverge from users.email
        # over time — do NOT rely on this for auth decisions; it is
        # audit metadata only.
        sa.Column("email_at_link", sa.String(length=320), nullable=False),
        sa.Column("display_name_at_link", sa.String(length=128), nullable=True),
        sa.Column(
            "provider_avatar_url", sa.String(length=2048), nullable=True
        ),
        sa.Column("locale_at_link", sa.String(length=16), nullable=True),
        # ---- Lifecycle timestamps -----------------------------------
        sa.Column(
            "linked_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        # Updated on every successful OAuth login using this account.
        sa.Column(
            "last_verified_at", sa.DateTime(timezone=True), nullable=True
        ),
        # ---- Soft-delete + audit trail ------------------------------
        sa.Column(
            "revoked",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_by_user_id", sa.String(), nullable=True),
        sa.Column("revoked_reason", sa.String(length=256), nullable=True),
        # ---- CHECK constraints --------------------------------------
        sa.CheckConstraint(
            "provider IN ("
            + ", ".join(f"'{p}'" for p in _PROVIDER_VALUES)
            + ")",
            name="ck_oauth_accounts_provider_enum",
        ),
        # Audit-trail integrity: revoked rows must carry timestamp +
        # actor. Mirror of 0020 super_admin_ip_allowlist §5 #6 pattern.
        sa.CheckConstraint(
            "(revoked = false) OR "
            "(revoked_at IS NOT NULL AND revoked_by_user_id IS NOT NULL)",
            name="ck_oauth_accounts_revoked_audited",
        ),
    )

    # ---- Indexes ----------------------------------------------------
    # Hot path: "does user X have provider Y linked and active?"
    op.create_index(
        "ix_oauth_accounts_user_provider",
        "oauth_accounts",
        ["user_id", "provider"],
    )
    # Inverse lookup on the OAuth callback: "which Youtab user
    # corresponds to this provider_user_id?" Used by the OAuth login
    # flow before deciding to auto-create-user vs auto-link vs
    # already-linked-to-different-user (409 conflict).
    op.create_index(
        "ix_oauth_accounts_provider_sub",
        "oauth_accounts",
        ["provider", "provider_user_id"],
    )
    # Tenant-scoped scans.
    op.create_index(
        "ix_oauth_accounts_org_user",
        "oauth_accounts",
        ["org_id", "user_id"],
    )
    # Cleanup + audit: recent revocations.
    op.create_index(
        "ix_oauth_accounts_revoked_time",
        "oauth_accounts",
        ["revoked", "revoked_at"],
    )

    # Partial UNIQUE — same OAuth account (provider + sub) cannot be
    # actively linked to two Youtab users at once. Revoked rows are
    # excluded so re-linking a previously-unlinked account under a
    # different user is permitted (audit history preserved on the
    # old row).
    #
    # Portability discipline (Phase F #19, per 0034/0035 lesson):
    # both dialect-specific WHERE companions supplied so SQLite tests
    # match PostgreSQL production semantics. Same fix pattern as 0035.
    op.create_index(
        "uq_oauth_accounts_active_provider_sub",
        "oauth_accounts",
        ["provider", "provider_user_id"],
        unique=True,
        postgresql_where=text("revoked = false"),
        sqlite_where=text("revoked = 0"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_oauth_accounts_active_provider_sub",
        table_name="oauth_accounts",
    )
    op.drop_index(
        "ix_oauth_accounts_revoked_time",
        table_name="oauth_accounts",
    )
    op.drop_index(
        "ix_oauth_accounts_org_user",
        table_name="oauth_accounts",
    )
    op.drop_index(
        "ix_oauth_accounts_provider_sub",
        table_name="oauth_accounts",
    )
    op.drop_index(
        "ix_oauth_accounts_user_provider",
        table_name="oauth_accounts",
    )
    op.drop_table("oauth_accounts")
