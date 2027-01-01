"""Phase B.1 — ORM for ``oauth_flow_state`` (OAuth session + handoff).

Companion to migration ``0043_oauth_flow_state``. Registered with
``Base.metadata`` so ``create_all`` produces the table when the CI
migration-dry-run job bootstraps the schema before stamp + upgrade
round-trip.

See ``alembic/versions/0043_oauth_flow_state.py`` for the
authoritative schema, CHECK constraint semantics, lifecycle notes,
tenant-isolation rationale, and OWASP mapping. This module contains
only the ORM shape needed for ``Base.metadata.create_all`` fidelity
plus the constants the service layer imports.

Two "kinds" of rows share this table:

* ``session`` — created at ``GET /v1/auth/oauth/google/authorize``.
  15-minute TTL. Read at ``GET /v1/auth/oauth/google/callback``.
  Carries PKCE ``code_verifier``, expected ``nonce``, HMAC-signed
  ``state``.
* ``handoff`` — created at successful callback tail. 60-second TTL.
  Consumed once at ``POST /v1/auth/oauth/complete``. Carries the
  freshly-minted access + refresh tokens.

Both kinds carry a ``lookup_hash`` (SHA-256 of the plaintext token /
code — plaintext is NEVER persisted) and a ``browser_bind`` (SHA-256
of the ``yt_oauth_session`` cookie value) so the entire flow is
locked to one browser tab.

Payload is Fernet-encrypted at rest. See ``app.auth.oauth_service``
for the HKDF derivation of the encryption key from
``OAUTH_MASTER_SIGNING_KEY``.

Provider enum + ``STATE_KIND_VALUES`` mirror the migration's
``_STATE_KIND_VALUES`` tuple. Update BOTH in lockstep with a paired
alembic migration (0033 / 0034 / 0035 pattern) if a new kind is added.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Index,
    String,
    Text,
    func,
    text,
)

# Mirror of ``0043_oauth_flow_state._STATE_KIND_VALUES``.
STATE_KIND_SESSION: str = "session"
STATE_KIND_HANDOFF: str = "handoff"

STATE_KIND_VALUES: frozenset[str] = frozenset({STATE_KIND_SESSION, STATE_KIND_HANDOFF})


class OauthFlowState(Base):
    """Server-side state store for the Google OAuth authorize → callback
    → complete flow.

    One row per active flow artefact. Two artefacts per successful
    login: one ``session`` row (created at authorize, read at
    callback, reaped by TTL) and one ``handoff`` row (created at
    callback, consumed at complete, retained for audit until TTL).

    Every row is bound to a specific browser tab via
    ``browser_bind`` — the SHA-256 hash of the httpOnly cookie set at
    authorize time. This defeats session fixation, cross-user replay,
    and CSRF on ``/oauth/complete``.

    ``payload_encrypted`` is Fernet-encrypted JSON. The service layer
    (see ``app.auth.oauth_service``) is the ONLY module authorised to
    encrypt / decrypt. Routes never touch the plaintext payload.

    Deliberately NO ``org_id`` column — OAuth flow state is pre-auth
    ephemeral; the tenant becomes known only after ``sub`` resolution
    on callback (snapshotted into the handoff payload).
    """

    __tablename__ = "oauth_flow_state"

    # ---- Immutable identifiers -----------------------------------
    id = Column(String, primary_key=True)

    # 'session' | 'handoff' (CHECK-constrained; mirror STATE_KIND_VALUES).
    state_kind = Column(String(16), nullable=False)

    # SHA-256 hex (64 chars) of the plaintext session id / handoff
    # code. The plaintext is returned to the client (via cookie for
    # sessions, via URL param for handoffs) but NEVER persisted.
    # Constant-time lookup by hash mirrors user_sessions.refresh_token_hash.
    lookup_hash = Column(String(64), nullable=False)

    # ---- Browser binding ----------------------------------------
    # SHA-256 hex of the ``yt_oauth_session`` httpOnly cookie value.
    # Set at authorize, verified at callback, verified at complete.
    # Every browser gets a fresh binding. Cross-browser replay = reject.
    browser_bind = Column(String(64), nullable=False)

    # SHA-256 hex of ``User-Agent + Accept-Language`` snapshot at
    # authorize time. Cheap sanity check against trivial cross-device
    # replay. Nullable on handoff rows (cookie is the real gate;
    # UA may reasonably change mid-session in mobile app-switch).
    browser_fingerprint = Column(String(64), nullable=True)

    # ---- Audit metadata -----------------------------------------
    # SHA-256 hex of the initiating request IP. AUDIT ONLY — not
    # enforced (mobile networks legitimately switch IPs mid-flow;
    # enforcement would produce a torrent of false positives).
    ip_hash = Column(String(64), nullable=True)

    # ---- Payload (Fernet-encrypted at rest) ---------------------
    # For session_kind: {"code_verifier": str, "nonce": str,
    #                    "state": str, "initiating_ip": str,
    #                    "user_agent_snapshot": str}
    # For handoff_kind: {"access_token": str, "refresh_token": str,
    #                    "user_id": str, "org_id": str, "role": str,
    #                    "email": str, "full_name": str,
    #                    "is_new_user": bool}
    # Encryption key derived via HKDF-SHA256 from OAUTH_MASTER_SIGNING_KEY
    # with info=b"oauth-payload-encryption-v1". Never store plaintext.
    payload_encrypted = Column(Text, nullable=False)

    # ---- Lifecycle timestamps -----------------------------------
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # Enforced by lookup filter (WHERE expires_at > NOW()) — NOT by a
    # background reaper. Reaper runs opportunistically for cleanup.
    expires_at = Column(DateTime(timezone=True), nullable=False)

    # Set atomically on POST /oauth/complete for handoff rows.
    # NULL on session rows (session is stateless, bulk-reaped by TTL).
    consumed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        # State kind enum. Text mirrors migration exactly.
        CheckConstraint(
            "state_kind IN ('session', 'handoff')",
            name="ck_oauth_flow_state_kind",
        ),
        # expires_at must strictly follow created_at.
        CheckConstraint(
            "expires_at > created_at",
            name="ck_oauth_flow_state_expiry_forward",
        ),
        # Consumption shape enforced at DB layer: session rows never
        # consumed; handoff rows either unconsumed or timestamp >=
        # created_at. Application bugs cannot silently corrupt state.
        CheckConstraint(
            "("
            "  (state_kind = 'session' AND consumed_at IS NULL)"
            "  OR "
            "  (state_kind = 'handoff' AND "
            "   (consumed_at IS NULL OR consumed_at >= created_at))"
            ")",
            name="ck_oauth_flow_state_consumption_shape",
        ),
        # Reaper index.
        Index(
            "ix_oauth_flow_state_expires",
            "expires_at",
        ),
        # Audit / metrics.
        Index(
            "ix_oauth_flow_state_kind_created",
            "state_kind",
            "created_at",
        ),
        # Partial UNIQUE — one active lookup_hash per state_kind.
        # Prevents race in double-consume attacks. Combined with
        # atomic UPDATE ... WHERE consumed_at IS NULL RETURNING in
        # the service, guarantees single-use at DB layer.
        #
        # Portability discipline (Phase F #19, 0034/0035 lesson):
        # BOTH dialect WHERE companions supplied so SQLite CI tests
        # match PostgreSQL production semantics.
        Index(
            "uq_oauth_flow_state_active_lookup",
            "state_kind",
            "lookup_hash",
            unique=True,
            postgresql_where=text("consumed_at IS NULL"),
            sqlite_where=text("consumed_at IS NULL"),
        ),
    )


__all__ = [
    "STATE_KIND_HANDOFF",
    "STATE_KIND_SESSION",
    "STATE_KIND_VALUES",
    "OauthFlowState",
]
