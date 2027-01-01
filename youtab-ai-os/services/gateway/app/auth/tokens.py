"""JWT access + refresh token issue and decode (Phase 5.0).

Two distinct token types with very different lifetimes and use sites:

- **Access token** (short-lived, ~15 min). Carried in
  ``Authorization: Bearer <token>`` on every API call. Stateless: not
  in the DB. Revoke-by-rotation: if a session is revoked, the access
  token still works until it expires, but no new one can be obtained.
- **Refresh token** (long-lived, ~30 days). Stored *as a hash* in the
  ``user_sessions`` table. Used only against ``/auth/refresh`` to mint
  a new access token. Revocable per-session (logout, password change,
  admin revoke).

Both tokens are signed with ``JWT_SECRET`` using HS256. Operators can
move to RS256 + KMS-managed keys by overriding ``JWT_ALGORITHM`` and
providing ``JWT_PRIVATE_KEY`` / ``JWT_PUBLIC_KEY`` — Phase 8 work.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import jwt
from app.auth.config import ALGORITHM, SECRET_KEY
from jwt import PyJWTError as JWTError

# `or`, not the two-argument getenv default. These are declared in the compose
# `environment:` block — they have to be, or they never reach the container no
# matter what .env says — and a declared-but-unset variable arrives as the
# empty string, not as absent. `int(os.getenv(name, "15"))` would then be
# `int("")`, which raises at import and takes the gateway down on boot. The
# mail settings had exactly this shape.
ACCESS_TOKEN_TTL_MINUTES = int(os.getenv("ACCESS_TOKEN_TTL_MINUTES") or "15")

#: How long a session survives with nobody using it. Thirty days, unchanged.
#:
#: This is the number a person actually feels, and the access token above is
#: not: the client exchanges that one silently, so a signed-in customer never
#: sees it expire. What ends a session is going away and not coming back.
#:
#: The window slides. `sessions.rotate` mints a new session on every refresh,
#: so each visit buys another full thirty days from that moment — sign in once
#: and stay signed in, as long as you keep turning up.
REFRESH_TOKEN_TTL_DAYS = int(os.getenv("REFRESH_TOKEN_TTL_DAYS") or "30")

# The Gateway is the existing Youtab account-token issuer.  A resource token
# uses that same signing authority but has a distinct type, audience and scope.
INFERENCE_SCOPE = "inference:invoke"
INFERENCE_CLIENT_ID = "youtab-desktop"
INFERENCE_KEY_ID = "youtab-gateway-current"


def _now() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# Access tokens (stateless JWT)
# ---------------------------------------------------------------------------


def create_access_token(
    *, user_id: str, username: str, role: str, tenant_id: str,
    session_id: str | None = None,
) -> tuple[str, datetime]:
    """Mint a short-lived access JWT.

    Returns ``(token, expires_at)``. The token payload includes the
    minimum identity the rest of the API needs — no email, no PII.
    """
    expires_at = _now() + timedelta(minutes=ACCESS_TOKEN_TTL_MINUTES)
    payload = {
        "sub": user_id,
        "username": username,
        "role": role,
        "tenant_id": tenant_id,
        "type": "access",
        "iat": int(_now().timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": uuid.uuid4().hex,
    }
    if session_id is not None:
        payload["sid"] = session_id
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM), expires_at


def decode_access_token(token: str) -> dict:
    """Decode + verify an access JWT. Raises ``jose.JWTError`` on invalid.

    Refuses any token whose ``type`` is not ``access`` — protects
    against refresh-token-as-access misuse.
    """
    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    if payload.get("type") != "access":
        raise ValueError("not an access token")
    return payload


MANAGED_READ_TYPE = "simorgh-managed-read"
MANAGED_READ_AUDIENCE = "youtab:chat:financial-read"
MANAGED_READ_OPERATIONS = frozenset({"organization.decisions", "finance.reconcile"})


def create_managed_read_token(*, scope, session_id: str, thread_id: str, original: str,
                              expires_in: int) -> str:
    now = int(_now().timestamp())
    return jwt.encode({
        "type": MANAGED_READ_TYPE, "aud": MANAGED_READ_AUDIENCE,
        "iat": now, "exp": now + min(300, expires_in),
        "sub": scope.user_id, "sid": session_id, "tenant_id": scope.tenant_id,
        "workspace_id": scope.workspace_id, "thread_id": thread_id,
        "generation": scope.membership_generation, "version": scope.authorization_version,
        "epoch": scope.workspace_epoch,
        "request_sha256": hashlib.sha256(original.encode()).hexdigest(),
    }, SECRET_KEY, algorithm=ALGORITHM)


def decode_managed_read_token(token: str) -> dict:
    claims = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM], audience=MANAGED_READ_AUDIENCE,
                        options={"require": ["iat", "exp", "sub", "sid", "aud"]})
    if claims.get("type") != MANAGED_READ_TYPE:
        raise ValueError("not a managed read token")
    return claims


def inference_resource_identifiers() -> tuple[str, str]:
    """Return the configured issuer and the exact Gateway inference audience.

    ``PUBLIC_BASE_URL`` is already the deployment's canonical public Gateway
    origin.  Missing or malformed configuration must not mint a token for a
    guessed host.
    """
    base = (os.getenv("PUBLIC_BASE_URL") or "").rstrip("/")
    parsed = urlsplit(base)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("PUBLIC_BASE_URL must be a canonical HTTPS origin")
    return base, f"{base}/v1/inference"


def create_inference_access_token(
    *,
    user_id: str,
    tenant_id: str,
    organization_id: str | None,
    workspace_id: str,
    session_id: str,
) -> tuple[str, datetime]:
    """Mint one short-lived inference credential with the existing JWT signer."""
    issuer, audience = inference_resource_identifiers()
    issued_at = int(_now().timestamp())
    expires_at = datetime.fromtimestamp(issued_at + ACCESS_TOKEN_TTL_MINUTES * 60, tz=UTC)
    payload = {
        "iss": issuer,
        "aud": audience,
        "sub": user_id,
        "principal_type": "user",
        "tenant_id": tenant_id,
        "organization_id": organization_id,
        "workspace_id": workspace_id,
        "client_id": INFERENCE_CLIENT_ID,
        "sid": session_id,
        "jti": uuid.uuid4().hex,
        "scope": INFERENCE_SCOPE,
        "iat": issued_at,
        "nbf": issued_at,
        "exp": int(expires_at.timestamp()),
        "type": "inference_access",
    }
    return (
        jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM, headers={"kid": INFERENCE_KEY_ID}),
        expires_at,
    )


def decode_inference_access_token(token: str) -> dict:
    """Verify the dedicated resource-token profile before any DB authority check."""
    issuer, audience = inference_resource_identifiers()
    header = jwt.get_unverified_header(token)
    if header.get("alg") != ALGORITHM or header.get("kid") != INFERENCE_KEY_ID:
        raise JWTError("invalid inference signing header")
    payload = jwt.decode(
        token,
        SECRET_KEY,
        algorithms=[ALGORITHM],
        issuer=issuer,
        audience=audience,
    )
    required = {
        "iss",
        "aud",
        "sub",
        "principal_type",
        "tenant_id",
        "organization_id",
        "workspace_id",
        "client_id",
        "sid",
        "jti",
        "scope",
        "iat",
        "nbf",
        "exp",
    }
    if not required.issubset(payload):
        raise JWTError("missing inference claim")
    if (
        payload.get("iss") != issuer
        or payload.get("aud") != audience
        or payload.get("type") != "inference_access"
        or payload.get("principal_type") != "user"
        or payload.get("client_id") != INFERENCE_CLIENT_ID
        or payload.get("scope") != INFERENCE_SCOPE
        or any(
            not isinstance(payload.get(key), str) or not payload[key]
            for key in (
                "sub",
                "tenant_id",
                "workspace_id",
                "sid",
                "jti",
            )
        )
        or not all(isinstance(payload.get(key), int) for key in ("iat", "nbf", "exp"))
        or payload["iat"] > payload["nbf"]
        or payload["nbf"] >= payload["exp"]
    ):
        raise JWTError("invalid inference claim")
    organization_id = payload["organization_id"]
    if organization_id is not None and (
        not isinstance(organization_id, str) or not organization_id
    ):
        raise JWTError("invalid organization claim")
    return payload


# ---------------------------------------------------------------------------
# Refresh tokens (opaque + hashed in DB)
# ---------------------------------------------------------------------------


def generate_refresh_token() -> tuple[str, str, datetime]:
    """Mint a refresh token + its SHA-256 hash + its expiry.

    The plaintext token is returned to the client *once*. Only the hash
    is persisted, so a DB read alone can't yield a usable refresh token.
    """
    raw = secrets.token_urlsafe(64)
    token_hash = hash_refresh_token(raw)
    expires_at = _now() + timedelta(days=REFRESH_TOKEN_TTL_DAYS)
    return raw, token_hash, expires_at


def hash_refresh_token(raw: str) -> str:
    """SHA-256 hash of the refresh token. Constant-time lookup in DB."""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
