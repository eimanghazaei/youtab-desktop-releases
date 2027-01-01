"""Phase B.1 — ORM for ``oauth_accounts`` (Google + Apple linkage).

Companion to migration ``0036_oauth_accounts``. Registered with
``Base.metadata`` so ``create_all`` produces the table when the CI
migration-dry-run job bootstraps the schema before stamp+downgrade
round-trip.

Provider enum + PROVIDER_VALUES mirror the migration's
``_PROVIDER_VALUES`` tuple. Update both in lockstep with a paired
alembic migration (0033/0034/0035 pattern).

See ``alembic/versions/0036_oauth_accounts.py`` for the authoritative
schema, CHECK constraint semantics, lifecycle notes, and OWASP
mapping. This module contains only the ORM shape needed for
``Base.metadata.create_all`` fidelity + service-layer typing.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    String,
    false,
    func,
    text,
)

# Mirror of migration 0036_oauth_accounts._PROVIDER_VALUES.
PROVIDER_GOOGLE: str = "google"
PROVIDER_APPLE: str = "apple"

PROVIDER_VALUES: frozenset[str] = frozenset({PROVIDER_GOOGLE, PROVIDER_APPLE})


class OauthAccount(Base):
    """Per-user OAuth provider linkage (Google + Apple).

    One row per active (user, provider) link. Multiple providers per
    user supported. Soft-delete via ``revoked=true`` preserves audit
    history. Partial UNIQUE on (provider, provider_user_id) WHERE
    revoked=false prevents concurrent double-linking of a single OAuth
    account to two Youtab users.
    """

    __tablename__ = "oauth_accounts"

    # ---- Immutable identifiers -----------------------------------
    id = Column(String, primary_key=True)
    user_id = Column(
        String,
        ForeignKey("users.id"),
        nullable=False,
        index=True,
    )
    org_id = Column(String, nullable=False, index=True)

    provider = Column(String(32), nullable=False)
    provider_user_id = Column(String(255), nullable=False)

    # ---- Snapshot of provider profile at link time --------------
    email_at_link = Column(String(320), nullable=False)
    display_name_at_link = Column(String(128), nullable=True)
    provider_avatar_url = Column(String(2048), nullable=True)
    locale_at_link = Column(String(16), nullable=True)

    # ---- Lifecycle timestamps -----------------------------------
    linked_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    last_verified_at = Column(DateTime(timezone=True), nullable=True)

    # ---- Soft-delete + audit trail ------------------------------
    revoked = Column(
        Boolean,
        nullable=False,
        default=False,
        server_default=false(),
    )
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    revoked_by_user_id = Column(String, nullable=True)
    revoked_reason = Column(String(256), nullable=True)

    __table_args__ = (
        # CHECK: provider enum. Text mirrors migration exactly.
        CheckConstraint(
            "provider IN ('google', 'apple')",
            name="ck_oauth_accounts_provider_enum",
        ),
        # CHECK: revoked rows must have audit timestamp + actor.
        # Mirror of 0020 super_admin_ip_allowlist audit-integrity pattern.
        CheckConstraint(
            "(revoked = false) OR " "(revoked_at IS NOT NULL AND revoked_by_user_id IS NOT NULL)",
            name="ck_oauth_accounts_revoked_audited",
        ),
        # Composite indexes mirror migration.
        Index(
            "ix_oauth_accounts_user_provider",
            "user_id",
            "provider",
        ),
        Index(
            "ix_oauth_accounts_provider_sub",
            "provider",
            "provider_user_id",
        ),
        Index(
            "ix_oauth_accounts_org_user",
            "org_id",
            "user_id",
        ),
        Index(
            "ix_oauth_accounts_revoked_time",
            "revoked",
            "revoked_at",
        ),
        # Partial UNIQUE — same OAuth account cannot be actively linked
        # to two Youtab users. Both dialect-specific WHERE companions
        # supplied per Phase F #19 (0034/0035 pattern).
        Index(
            "uq_oauth_accounts_active_provider_sub",
            "provider",
            "provider_user_id",
            unique=True,
            postgresql_where=text("revoked = false"),
            sqlite_where=text("revoked = 0"),
        ),
    )
