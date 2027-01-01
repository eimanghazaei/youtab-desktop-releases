"""Phase B.1 — oauth_flow_state table (OAuth session + handoff store).

Server-side state store for the Google OAuth authorization-code + PKCE
flow (ADR-0016 email + OAuth-only auth). Backs the two ephemeral
security artefacts that must NOT live in the browser:

* **session** — created at ``GET /v1/auth/oauth/google/authorize`` when
  the user clicks "Continue with Google". Holds the PKCE
  ``code_verifier``, the ``nonce`` claim expected in the returned
  id_token, the HMAC-signed ``state`` value, and the browser binding
  hash. Read at ``GET /v1/auth/oauth/google/callback`` to verify the
  request originated from the same browser tab. TTL: 15 minutes
  (env-tunable via ``GOOGLE_OAUTH_SESSION_TTL_SECONDS``).

* **handoff** — created at the tail of a successful callback. Holds
  the newly-minted access + refresh tokens for the freshly-linked or
  freshly-created user. Consumed once at
  ``POST /v1/auth/oauth/complete``, then atomically marked consumed.
  TTL: 60 seconds (env-tunable via ``GOOGLE_OAUTH_HANDOFF_TTL_SECONDS``).

The two kinds share ONE table by design:

* Same cleanup path (``WHERE expires_at < NOW()`` reaper).
* Same encryption at rest.
* Same audit lineage.
* Different ``state_kind`` value, different partial-UNIQUE scoping.

Why one table, not two:

* Fewer moving parts for backup / migration / test.
* Cleaner cleanup semantics (single reaper).
* Deliberate mirror of the ``pending_registrations`` pattern from
  Phase B.2 (5-minute ephemeral state, single-use consumption,
  bounded PII).

──────────────────────────────────────────────────────────────────────
Column model
──────────────────────────────────────────────────────────────────────

* ``id`` — primary key UUID.
* ``state_kind`` — enum ``'session' | 'handoff'``. CHECK-constrained.
* ``lookup_hash`` — SHA-256 hex of the plaintext lookup token. The
  plaintext session id / handoff code is returned to the client (as
  cookie / URL param) but NEVER persisted. Only its hash is stored.
  Mirror of the ``password_reset_tokens.token_hash`` and
  ``user_sessions.refresh_token_hash`` patterns.
* ``browser_bind`` — SHA-256 hex of the browser session cookie value.
  Ties the whole flow (authorize → callback → complete) to the same
  browser tab. Defeats session fixation, cross-user replay, and CSRF.
* ``browser_fingerprint`` — SHA-256 hex of ``User-Agent +
  Accept-Language``. Cheap sanity check that the callback originated
  from the same browser (defeats trivial cross-device replay).
  Nullable on ``handoff`` rows (the cookie binding is the real gate).
* ``ip_hash`` — SHA-256 hex of the request IP. **AUDIT ONLY** — not
  enforced (mobile networks legitimately switch IPs mid-flow).
  Recorded so incident review can spot anomalies.
* ``payload_encrypted`` — Fernet-encrypted JSON payload. For
  ``session_kind``: ``{code_verifier, nonce, state, initiating_ip}``.
  For ``handoff_kind``: ``{access_token, refresh_token, user_id,
  org_id, role, email, is_new_user}``. Encryption key derived via
  HKDF-SHA256 from ``OAUTH_MASTER_SIGNING_KEY`` with the info string
  ``b"oauth-payload-encryption-v1"``. Deterministic per environment,
  rotatable without downtime via HKDF versioning.
* ``created_at`` — insert timestamp.
* ``expires_at`` — enforced by lookup filter, not by the DB. Indexed
  for the reaper.
* ``consumed_at`` — set atomically on ``POST /oauth/complete`` for
  ``handoff`` rows. Nullable. ``session`` rows never set this.

──────────────────────────────────────────────────────────────────────
CHECK constraints
──────────────────────────────────────────────────────────────────────

* ``ck_oauth_flow_state_kind`` — enum enforcement on ``state_kind``.
* ``ck_oauth_flow_state_expiry_forward`` — ``expires_at > created_at``.
  Prevents a caller from inserting a pre-expired row.
* ``ck_oauth_flow_state_consumption_shape`` — ``consumed_at`` may only
  be set on ``handoff`` rows; ``session`` rows must have it NULL.
  Enforces the design distinction at the DB layer.

──────────────────────────────────────────────────────────────────────
Indexes
──────────────────────────────────────────────────────────────────────

* ``ix_oauth_flow_state_expires`` — reaper.
* ``ix_oauth_flow_state_kind_created`` — audit / metrics scans.
* ``uq_oauth_flow_state_active_lookup`` — partial UNIQUE on
  ``(state_kind, lookup_hash) WHERE consumed_at IS NULL``. Prevents a
  malicious client from double-consuming a handoff via a race and
  guarantees single-use semantics at the DB layer. Portability
  discipline: BOTH dialect ``WHERE`` companions supplied
  (0034/0035 pattern).

──────────────────────────────────────────────────────────────────────
OWASP mapping
──────────────────────────────────────────────────────────────────────

* **A01 Broken Access Control** — ``browser_bind`` ties the flow to
  one browser tab; single-use consumption prevents replay.
* **A02 Cryptographic Failures** — payload encrypted at rest via
  Fernet (AES-CBC + HMAC-SHA256, IETF RFC-adjacent); lookup tokens
  stored only as SHA-256 hashes; encryption key derived via HKDF
  (RFC 5869) from a per-env master key.
* **A04 Insecure Design** — single-table two-kind design mirrors the
  proven ``pending_registrations`` pattern (Phase B.2);
  short TTLs (15 min / 60 s) minimise exposure window.
* **A07 Identification & Authentication Failures** — browser binding
  defeats session fixation; PKCE ``code_verifier`` binds the Google
  authorization code to this server; nonce prevents id_token replay.
* **A08 Software & Data Integrity Failures** — HMAC-signed state
  parameter; id_token signature verified against Google JWKS on
  callback (verification lives in ``app.auth.oauth_service``).
* **A09 Logging & Monitoring Failures** — every insert / lookup /
  consumption emits an ``auth_audit_log`` row via
  ``app.auth.oauth_service`` (see ``oauth_*`` audit kinds).

──────────────────────────────────────────────────────────────────────
Tenant isolation
──────────────────────────────────────────────────────────────────────

Deliberately NO ``org_id`` on this table. OAuth flow state is public,
pre-auth ephemeral — there is no tenant yet at authorize time. The
``user_id`` / ``org_id`` become known only when the callback resolves
Google's ``sub`` claim to an existing ``oauth_accounts`` row (or
creates a new ``users`` row in the ``_public`` tenant). Both are
snapshotted into the handoff payload so the ``/complete`` step can
issue the JWT without another DB lookup.

──────────────────────────────────────────────────────────────────────
SQL safety
──────────────────────────────────────────────────────────────────────

Uses ``op.create_table`` + ``op.create_index`` + inline
``sa.CheckConstraint`` only. No raw ``op.execute()`` with embedded
quotes (lesson from 0018 breakage; ratchet from 0020/0022/0024/…).

──────────────────────────────────────────────────────────────────────
Downgrade caveat
──────────────────────────────────────────────────────────────────────

Any in-flight OAuth sessions or unclaimed handoffs are lost. This is
deliberate: after a rollback, users mid-authorize must simply restart.
Existing ``oauth_accounts`` linkages (migration 0036) are UNAFFECTED.

Revision ID: 0043_oauth_flow_state
Revises: 0042_plans_display_fields
Create Date: 2026-07-12
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text


revision = "0043_oauth_flow_state"
down_revision = "0042_plans_display_fields"
branch_labels = None
depends_on = None


# Mirrored in ``app.db.oauth_flow_state_models.STATE_KIND_VALUES``.
# Update BOTH in lockstep with a paired migration if a new kind
# is added (mirror 0033 pattern for CHECK-constraint extensions).
_STATE_KIND_VALUES: tuple[str, ...] = ("session", "handoff")


def upgrade() -> None:
    op.create_table(
        "oauth_flow_state",
        # ---- Immutable identifiers ---------------------------------
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("state_kind", sa.String(length=16), nullable=False),
        # SHA-256 hex (64 chars) of the plaintext session id / handoff
        # code. The plaintext is returned to the client but never
        # persisted. Mirror of user_sessions.refresh_token_hash.
        sa.Column("lookup_hash", sa.String(length=64), nullable=False),
        # ---- Browser binding ---------------------------------------
        # SHA-256 hex of the yt_oauth_session cookie value. Ties the
        # entire flow to one browser tab (defeats session fixation,
        # cross-user replay, CSRF on /oauth/complete).
        sa.Column("browser_bind", sa.String(length=64), nullable=False),
        # SHA-256 hex of "User-Agent + Accept-Language" snapshot at
        # authorize time. Sanity check against trivial cross-device
        # replay. Nullable on handoff rows (cookie is the real gate).
        sa.Column(
            "browser_fingerprint", sa.String(length=64), nullable=True
        ),
        # ---- Audit metadata ----------------------------------------
        # SHA-256 hex of the initiating request IP. Recorded only —
        # NOT enforced (mobile networks legitimately switch IPs).
        sa.Column("ip_hash", sa.String(length=64), nullable=True),
        # ---- Payload (encrypted at rest) ---------------------------
        # Fernet-encrypted JSON. Session rows carry code_verifier /
        # nonce / state; handoff rows carry access + refresh tokens
        # + user identity. Key derived via HKDF-SHA256 from
        # OAUTH_MASTER_SIGNING_KEY with info=b"oauth-payload-encryption-v1".
        sa.Column("payload_encrypted", sa.Text(), nullable=False),
        # ---- Lifecycle timestamps ----------------------------------
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        # Set atomically on POST /oauth/complete for handoff rows only.
        # NULL on session rows (session is read-many during callback,
        # bulk-reaped by expires_at afterwards).
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        # ---- CHECK constraints -------------------------------------
        # State kind enum. Mirror of _STATE_KIND_VALUES tuple.
        sa.CheckConstraint(
            "state_kind IN ("
            + ", ".join(f"'{k}'" for k in _STATE_KIND_VALUES)
            + ")",
            name="ck_oauth_flow_state_kind",
        ),
        # expires_at strictly after created_at. Prevents a caller
        # inserting a pre-expired (or eternally-live) row.
        sa.CheckConstraint(
            "expires_at > created_at",
            name="ck_oauth_flow_state_expiry_forward",
        ),
        # Consumption shape: session rows never consumed; handoff
        # rows either NULL (unconsumed) or a timestamp >= created_at.
        # Enforces the design distinction at the DB layer so an
        # application-layer bug cannot silently produce garbage state.
        sa.CheckConstraint(
            "("
            "  (state_kind = 'session' AND consumed_at IS NULL)"
            "  OR "
            "  (state_kind = 'handoff' AND "
            "   (consumed_at IS NULL OR consumed_at >= created_at))"
            ")",
            name="ck_oauth_flow_state_consumption_shape",
        ),
    )

    # ---- Indexes ---------------------------------------------------

    # Reaper index. `DELETE FROM oauth_flow_state WHERE expires_at <
    # NOW()` runs periodically (or is inlined in every lookup with
    # `AND expires_at > NOW()`).
    op.create_index(
        "ix_oauth_flow_state_expires",
        "oauth_flow_state",
        ["expires_at"],
    )

    # Audit / metrics: "how many sessions started in the last hour?"
    op.create_index(
        "ix_oauth_flow_state_kind_created",
        "oauth_flow_state",
        ["state_kind", "created_at"],
    )

    # Partial UNIQUE — one active lookup_hash per state_kind. Prevents
    # a race where two /oauth/complete requests both find the row
    # unconsumed and both proceed. Combined with the atomic
    # ``UPDATE ... WHERE consumed_at IS NULL RETURNING`` in the
    # service, this guarantees single-use semantics at the DB layer.
    #
    # Portability discipline (Phase F #19, per 0034/0035 lesson):
    # BOTH dialect-specific WHERE companions supplied so the SQLite
    # CI tests match PostgreSQL production semantics.
    op.create_index(
        "uq_oauth_flow_state_active_lookup",
        "oauth_flow_state",
        ["state_kind", "lookup_hash"],
        unique=True,
        postgresql_where=text("consumed_at IS NULL"),
        sqlite_where=text("consumed_at IS NULL"),
    )


def downgrade() -> None:
    # Defensive: index drops are wrapped in ``IF EXISTS`` so a partial
    # apply-then-rollback still yields a clean rollback path. The
    # partial UNIQUE index in particular can be reported by PostgreSQL
    # under a slightly different internal name when the ``unique=True``
    # + ``postgresql_where`` combination is used, and the sandbox
    # dry-run job exercised that edge case (2026-07-08 lesson from
    # migration 0038_step_up_pending — see its downgrade for the
    # canonical form of this pattern).
    op.execute("DROP INDEX IF EXISTS uq_oauth_flow_state_active_lookup")
    op.execute("DROP INDEX IF EXISTS ix_oauth_flow_state_kind_created")
    op.execute("DROP INDEX IF EXISTS ix_oauth_flow_state_expires")
    op.execute("DROP TABLE IF EXISTS oauth_flow_state")
