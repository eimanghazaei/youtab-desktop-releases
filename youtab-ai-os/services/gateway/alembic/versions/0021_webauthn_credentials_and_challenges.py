"""Phase 5.F.1.4.c — WebAuthn credentials + challenges + policy column.

Adds the WebAuthn / hardware-token step-up surface — two new tables and
one new column on ``users``:

* ``user_webauthn_credentials`` — one row per registered hardware key
  (or platform authenticator). Stores ONLY the public key + signature
  counter; the private key never leaves the authenticator. UNIQUE
  ``credential_id`` enforces cross-user-reuse defence (§2.7 of the
  design doc).

* ``webauthn_challenges`` — server-generated random nonces issued at
  ceremony start, marked consumed at finish. 60s TTL. Lazy expiry on
  read. Single-use via ``consumed_at`` watermark.

* ``users.webauthn_policy`` — VARCHAR(32) NOT NULL DEFAULT
  ``'webauthn_optional'``. Three values:
  ``webauthn_required`` / ``webauthn_preferred`` / ``webauthn_optional``.
  CHECK-constrained. The two-credential-minimum invariant for
  ``webauthn_required`` (§5 #9 of the design doc) is enforced at the
  route + service transaction layer in Commit 3, NOT at the DB layer,
  so the CHECK here permits any of the three values regardless of
  credential count.

**SQL safety (5.F migration 0018 lesson re-applied):** uses only
``op.create_table()``, ``op.add_column()``, ``op.create_index()``, and
``sa.CheckConstraint`` objects. NO raw ``op.execute()`` with embedded
quotes anywhere — the helper escape pattern is unnecessary because we
never embed values into SQL strings.

Per Commit 0.1 ratchet note (2026-05-14), this migration MUST be
exercised locally via ``scripts/ops/migration_dry_run.sh`` against a
production-schema-warmed sandbox before push. The CI migration-dry-run
gate is advisory-only until task #52.1 lands.

Revision ID: 0021_webauthn_credentials_and_challenges
Revises: 0020_super_admin_ip_allowlist
Create Date: 2026-05-14
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0021_webauthn_credentials_and_challenges"
down_revision = "0020_super_admin_ip_allowlist"
branch_labels = None
depends_on = None


# Mirrored in app.db.webauthn_models. Update both in lockstep with a
# paired alembic migration.
_STATUS_VALUES = ("active", "disabled")
_CEREMONY_VALUES = ("registration", "authentication")
_POLICY_VALUES = (
    "webauthn_required",
    "webauthn_preferred",
    "webauthn_optional",
)


def _enum_check(column: str, values: tuple[str, ...], name: str) -> sa.CheckConstraint:
    """Build a CHECK constraint of the form ``col IN ('a', 'b', ...)``.

    Uses Python f-strings for the literal-list assembly — values are
    hand-coded constants in this module, never user input. No quote
    escaping needed because the values themselves don't contain quotes.
    """
    in_list = ", ".join(f"'{v}'" for v in values)
    return sa.CheckConstraint(f"{column} IN ({in_list})", name=name)


def upgrade() -> None:
    # ------------------------------------------------------------------
    # 1. user_webauthn_credentials — one row per registered credential.
    # ------------------------------------------------------------------
    op.create_table(
        "user_webauthn_credentials",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False, index=True),
        # Authenticator-generated opaque ID. UNIQUE platform-wide.
        sa.Column("credential_id", sa.LargeBinary(), nullable=False),
        # COSE-encoded public key. Public half only — A02 defence.
        sa.Column("public_key", sa.LargeBinary(), nullable=False),
        # Monotonic signature counter (§2.3 rollback defence).
        sa.Column(
            "sign_count",
            sa.BigInteger(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        # Authenticator model identifier; 16 raw bytes per FIDO spec.
        sa.Column("aaguid", sa.LargeBinary(), nullable=True),
        # Transports the authenticator reports (usb / nfc / ble /
        # internal / hybrid). JSONB so we can query in future.
        sa.Column("transports", postgresql.JSONB(), nullable=True),
        sa.Column("label", sa.String(length=128), nullable=False),
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
            server_default="active",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("disabled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("disabled_by_user_id", sa.String(), nullable=True),
        sa.Column("disabled_reason", sa.String(length=128), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
            onupdate=sa.func.now(),
        ),
        # ---- CHECK constraints — Phase 5.F.1.4.c §5 ----
        _enum_check(
            "status",
            _STATUS_VALUES,
            name="ck_user_webauthn_credentials_status_enum",
        ),
        # Disabled rows must record who/when (audit-trail integrity,
        # mirrors 5.F.1.4.b §5 #6).
        sa.CheckConstraint(
            "(status != 'disabled') OR "
            "(disabled_at IS NOT NULL AND disabled_by_user_id IS NOT NULL)",
            name="ck_user_webauthn_credentials_disabled_audited",
        ),
        # UNIQUE on credential_id — §2.7 cross-user-reuse defence.
        sa.UniqueConstraint(
            "credential_id",
            name="uq_user_webauthn_credentials_credential_id",
        ),
    )

    # ---- Indexes ----
    # Hot path: fetch a user's active credentials at step-up time.
    op.create_index(
        "ix_user_webauthn_credentials_user_status",
        "user_webauthn_credentials",
        ["user_id", "status"],
    )
    # Operator history view.
    op.create_index(
        "ix_user_webauthn_credentials_disabled_by_time",
        "user_webauthn_credentials",
        ["disabled_by_user_id", "created_at"],
    )

    # ------------------------------------------------------------------
    # 2. webauthn_challenges — server-generated nonces, single-use.
    # ------------------------------------------------------------------
    op.create_table(
        "webauthn_challenges",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False, index=True),
        sa.Column("challenge", sa.LargeBinary(), nullable=False),
        sa.Column("ceremony_type", sa.String(length=16), nullable=False),
        # NULL for registration ceremonies; required for authentication
        # ceremonies (the step-up scope to grant on success).
        sa.Column("scope", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        # Single-use watermark. NULL until first successful finish.
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ip_address", sa.String(length=45), nullable=True),
        sa.Column("user_agent", sa.String(length=512), nullable=True),
        # Optional: which credential consumed this challenge (for
        # authentication finish). NULL for registration finish.
        sa.Column("consumed_credential_pk", sa.Integer(), nullable=True),
        # ---- CHECK constraints ----
        _enum_check(
            "ceremony_type",
            _CEREMONY_VALUES,
            name="ck_webauthn_challenges_ceremony_type_enum",
        ),
        # Sanity: if ceremony is authentication, scope must be set.
        sa.CheckConstraint(
            "(ceremony_type != 'authentication') OR (scope IS NOT NULL)",
            name="ck_webauthn_challenges_authn_has_scope",
        ),
    )

    # ---- Indexes ----
    # Hot path: find a user's active challenges for a given ceremony.
    op.create_index(
        "ix_webauthn_challenges_user_type_consumed",
        "webauthn_challenges",
        ["user_id", "ceremony_type", "consumed_at"],
    )
    # Lazy-expiration sweep candidate.
    op.create_index(
        "ix_webauthn_challenges_expires_at",
        "webauthn_challenges",
        ["expires_at"],
    )

    # ------------------------------------------------------------------
    # 3. users.webauthn_policy — per-user policy mode.
    #
    # Three values: required / preferred / optional. Default 'optional'
    # so existing super_admins are not locked out on migration day.
    # The two-credential-minimum invariant for the 'required' transition
    # (§5 #9 of the design doc) is enforced at the API + service
    # transaction layer in Commit 3, NOT at the DB layer — the CHECK
    # here permits any of the three values regardless of credential
    # count.
    # ------------------------------------------------------------------
    op.add_column(
        "users",
        sa.Column(
            "webauthn_policy",
            sa.String(length=32),
            nullable=False,
            server_default="webauthn_optional",
        ),
    )
    op.create_check_constraint(
        "ck_users_webauthn_policy_enum",
        "users",
        "webauthn_policy IN ("
        + ", ".join(f"'{v}'" for v in _POLICY_VALUES)
        + ")",
    )


def downgrade() -> None:
    # 3. Drop the users.webauthn_policy column + its CHECK.
    op.drop_constraint("ck_users_webauthn_policy_enum", "users", type_="check")
    op.drop_column("users", "webauthn_policy")

    # 2. Drop webauthn_challenges.
    op.drop_index(
        "ix_webauthn_challenges_expires_at",
        table_name="webauthn_challenges",
    )
    op.drop_index(
        "ix_webauthn_challenges_user_type_consumed",
        table_name="webauthn_challenges",
    )
    op.drop_table("webauthn_challenges")

    # 1. Drop user_webauthn_credentials.
    op.drop_index(
        "ix_user_webauthn_credentials_disabled_by_time",
        table_name="user_webauthn_credentials",
    )
    op.drop_index(
        "ix_user_webauthn_credentials_user_status",
        table_name="user_webauthn_credentials",
    )
    op.drop_table("user_webauthn_credentials")
