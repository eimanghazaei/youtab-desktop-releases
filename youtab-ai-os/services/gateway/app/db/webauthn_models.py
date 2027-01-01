"""Phase 5.F.1.4.c — ORM for WebAuthn credentials + challenges.

Two tables backing the hardware-token step-up flow:

* ``user_webauthn_credentials`` — public-key + signature-counter
  per credential, multi-credential per user (cap of 5 enforced at the
  route layer in Commit 3). Soft-delete via ``status='disabled'`` to
  preserve audit trail.
* ``webauthn_challenges`` — server-generated random nonces issued at
  ceremony start, consumed once at finish. 60s TTL. Lazy expiry at
  read time + single-use enforcement via ``consumed_at`` watermark.

Status / ceremony-type enum values are mirrored from migration
``0021_webauthn_credentials_and_challenges``. Update both in lockstep
with a paired alembic migration.

This module is Commit 1 (infrastructure-only) of 5.F.1.4.c — no
route wiring, no service module yet, no behavior change to the live
gateway. The two-credential minimum for ``webauthn_required`` policy
(§5 #9 of the design doc) lives in the route + service layer in
Commit 3, NOT here.

See ``docs/progress/PHASE_05_F_1_4_c_DESIGN.md`` for the full design,
threat model, and acceptance criteria.
"""
from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Index,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

from app.db.database import Base


# ---------------------------------------------------------------------------
# Credential status enum (mirrored in migration 0021)
# ---------------------------------------------------------------------------

STATUS_ACTIVE: str = "active"
STATUS_DISABLED: str = "disabled"

STATUS_VALUES: frozenset[str] = frozenset({STATUS_ACTIVE, STATUS_DISABLED})

# Terminal states — no transition out is allowed by the service layer
# (Commit 2). Re-enabling a disabled credential is intentionally NOT
# supported; the user must register a new one instead.
TERMINAL_STATUSES: frozenset[str] = frozenset({STATUS_DISABLED})


# ---------------------------------------------------------------------------
# Ceremony-type enum for webauthn_challenges (mirrored in migration 0021)
# ---------------------------------------------------------------------------

CEREMONY_REGISTRATION: str = "registration"
CEREMONY_AUTHENTICATION: str = "authentication"

CEREMONY_VALUES: frozenset[str] = frozenset(
    {CEREMONY_REGISTRATION, CEREMONY_AUTHENTICATION}
)


# ---------------------------------------------------------------------------
# Per-user WebAuthn policy mode (mirrored in users.webauthn_policy CHECK
# constraint in migration 0021). The actual users.webauthn_policy column
# is added to the users table via the migration; the ORM attribute on
# the User class is added in Commit 3 alongside the route-layer
# enforcement of §5 #9 (two-credential minimum for `required` mode).
# ---------------------------------------------------------------------------

POLICY_REQUIRED: str = "webauthn_required"
POLICY_PREFERRED: str = "webauthn_preferred"
POLICY_OPTIONAL: str = "webauthn_optional"

POLICY_VALUES: frozenset[str] = frozenset(
    {POLICY_REQUIRED, POLICY_PREFERRED, POLICY_OPTIONAL}
)

# Default for new super_admin users — TOTP and WebAuthn both work,
# user picks. Operator promotes individual users to `required` after
# they have registered ≥2 active credentials (invariant §5 #9
# enforced in Commit 3).
POLICY_DEFAULT: str = POLICY_OPTIONAL


# ---------------------------------------------------------------------------
# Multi-credential cap (route-layer enforced in Commit 3, recorded here
# for cross-reference). Matches Google / GitHub / Microsoft norms; the
# practical 5-credential ceiling covers primary + travel + phone + safe
# + 1 rotation slot.
# ---------------------------------------------------------------------------

MAX_ACTIVE_CREDENTIALS_PER_USER: int = 5


# ---------------------------------------------------------------------------
# Challenge TTL (route + service layer enforced in Commits 2/3). 60s
# is the standard WebAuthn ceremony budget — enough for a slow human +
# slow USB enumeration, short enough to defang most replay windows.
# ---------------------------------------------------------------------------

CHALLENGE_TTL_SECONDS: int = 60


class UserWebauthnCredential(Base):
    """One row per registered hardware credential for a user.

    Multiple credentials per user are supported up to
    ``MAX_ACTIVE_CREDENTIALS_PER_USER`` (route-layer enforced in
    Commit 3). The ``credential_id`` column is UNIQUE platform-wide —
    a hardware key cannot be re-bound to a different user without
    first being explicitly deleted, and the audit log catches that.

    Soft-delete via ``status='disabled'`` to preserve audit trail.
    Once disabled, never re-enabled — the user registers a new
    credential instead.
    """

    __tablename__ = "user_webauthn_credentials"

    id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)

    # Authenticator's credential ID — opaque byte string. UNIQUE
    # platform-wide; see §2.7 of the design doc (cross-user reuse
    # defence).
    credential_id = Column(LargeBinary, nullable=False)

    # COSE-encoded public key. Server stores ONLY the public half;
    # the private key never leaves the authenticator. This is the
    # whole point of WebAuthn vs TOTP (A02 defence).
    public_key = Column(LargeBinary, nullable=False)

    # Monotonic signature counter — §2.3 counter-rollback defence.
    # The service layer (Commit 2) rejects any successful assertion
    # whose presented counter is <= the stored counter, and marks
    # the credential as disabled with reason='counter_rollback'.
    sign_count = Column(BigInteger, nullable=False, default=0, server_default="0")

    # Authenticator model identifier (16 raw bytes per FIDO spec).
    # Used for diagnostics + future AAGUID allow-list (5.F.1.4.c.1).
    aaguid = Column(LargeBinary, nullable=True)

    # Supported transports as reported by the authenticator. JSONB on
    # Postgres (so PG can index / query in future — "show me my USB
    # keys"); generic JSON on other dialects (SQLite test DB) so the
    # ORM metadata compiles for create_all. Production schema is
    # unchanged: Postgres still gets JSONB; only non-Postgres dialects
    # see the JSON fallback. (Phase 6.7.2.6 — fixes 28 SQLite-test
    # CompileErrors caught by the 2026-05-23 maxfail-disabled survey.)
    transports = Column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )

    # Operator-facing label — 'YubiKey 5C', 'iPhone Touch ID', etc.
    label = Column(String(128), nullable=False)

    status = Column(
        String(16),
        nullable=False,
        default=STATUS_ACTIVE,
        server_default=STATUS_ACTIVE,
    )

    created_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_used_at = Column(DateTime(timezone=True), nullable=True)

    disabled_at = Column(DateTime(timezone=True), nullable=True)
    disabled_by_user_id = Column(String, nullable=True)
    disabled_reason = Column(String(128), nullable=True)
    notes = Column(Text, nullable=True)

    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    __table_args__ = (
        UniqueConstraint(
            "credential_id", name="uq_user_webauthn_credentials_credential_id"
        ),
        Index(
            "ix_user_webauthn_credentials_user_status",
            "user_id",
            "status",
        ),
        Index(
            "ix_user_webauthn_credentials_disabled_by_time",
            "disabled_by_user_id",
            "created_at",
        ),
    )


class WebauthnChallenge(Base):
    """Server-generated random nonce for a single WebAuthn ceremony.

    Issued at ``register/start`` or ``step-up/start``, consumed at the
    matching ``finish`` endpoint. ``consumed_at`` is the single-use
    watermark — once non-null, the row is dead and a replayed finish
    is rejected with ``webauthn_challenge_already_used``.

    Lazy expiry: rows past ``expires_at`` are flipped to consumed at
    read time by the service layer (Commit 2). 60s TTL covers a slow
    human + slow USB enumeration.
    """

    __tablename__ = "webauthn_challenges"

    id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)

    # 32 random bytes per WebAuthn spec.
    challenge = Column(LargeBinary, nullable=False)

    # 'registration' or 'authentication' — the kind of ceremony this
    # challenge was issued for. Service layer routes finish to the
    # right verifier based on this.
    ceremony_type = Column(String(16), nullable=False)

    # For 'authentication' ceremonies: the step-up scope the challenge
    # was issued for (e.g. 'super_admin_action'). NULL for
    # 'registration'. Matters because grant_step_up is called with
    # this scope on successful finish.
    scope = Column(String(64), nullable=True)

    created_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at = Column(DateTime(timezone=True), nullable=False)

    # NULL until first successful finish. Once set, the challenge is
    # dead — second finish attempt with the same row returns
    # webauthn_challenge_already_used.
    consumed_at = Column(DateTime(timezone=True), nullable=True)

    # Audit row joins.
    ip_address = Column(String(45), nullable=True)
    user_agent = Column(String(512), nullable=True)

    # Optional reference to the credential consumed (for finish on
    # authentication). NULL for registration finish.
    consumed_credential_pk = Column(Integer, nullable=True)

    __table_args__ = (
        Index(
            "ix_webauthn_challenges_user_type_consumed",
            "user_id",
            "ceremony_type",
            "consumed_at",
        ),
        Index("ix_webauthn_challenges_expires_at", "expires_at"),
    )
