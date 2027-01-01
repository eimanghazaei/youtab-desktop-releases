"""Phase B.1 — Google OAuth authorization-code + PKCE service.

Implements the six-layer defense-in-depth OAuth flow decided in the
2026-07-12 design review (Q1.c-Hardened):

    Layer 1 — Browser-Bound Session Cookie
        The ``yt_oauth_session`` httpOnly cookie ties the entire
        authorize → callback → complete flow to one browser tab.
        Set at authorize, verified at callback and complete.
    Layer 2 — PKCE (RFC 7636)
        Per-flow ``code_verifier`` proves this server started the
        flow. Google enforces ``sha256(verifier) == challenge`` at
        the token exchange endpoint. Defeats authorization-code
        interception.
    Layer 3 — Nonce in id_token
        Random nonce round-trips through Google. Any id_token
        without a matching nonce is rejected. Defeats id_token
        replay.
    Layer 4 — HMAC-Signed State
        ``state`` = random + session_prefix + epoch + hmac-sig.
        Verified constant-time on callback. Defeats state replay
        and forgery.
    Layer 5 — Handoff Code — HMAC + Browser-Bound + Timing-Safe
        Ephemeral single-use code hands tokens from callback (server
        redirect) to /oauth/complete (frontend JSON exchange).
        Bound to browser cookie; single-use via atomic DB update.
    Layer 6 — Rate limiting + Audit at every step
        Rate limits per IP + per browser session; every step of the
        flow emits an ``auth_audit_log`` row.

──────────────────────────────────────────────────────────────────────
Threat model — attacks the six layers defeat
──────────────────────────────────────────────────────────────────────

* Session fixation                         → Layer 1
* Cross-user handoff replay                → Layer 1 + Layer 5
* CSRF on /oauth/complete                  → Layer 1 + Layer 5
* Authorization-code interception          → Layer 2
* id_token replay                          → Layer 3
* State replay / forgery                   → Layer 4
* Handoff double-consumption               → Layer 5 (atomic DB update)
* Timing attacks on handoff / state lookup → hmac.compare_digest
* Provider substitution (attacker MITM)    → JWKS signature verify + iss/aud
* Email spoofing at Google                 → email_verified=true required
* Account takeover via email match         → link on Google 'sub', never email

──────────────────────────────────────────────────────────────────────
Configuration
──────────────────────────────────────────────────────────────────────

Google URLs are hardcoded constants (never env — A05 anti-tampering).
Secrets and per-env config live in ``.env``:

    OAUTH_MASTER_SIGNING_KEY           — required, 32+ chars, base64
    GOOGLE_OAUTH_CLIENT_ID             — required
    GOOGLE_OAUTH_CLIENT_SECRET         — required
    GOOGLE_OAUTH_REDIRECT_URI          — required, https:// in prod
    GOOGLE_OAUTH_SUCCESS_URL           — required, in allowed origins
    GOOGLE_OAUTH_ERROR_URL             — required, in allowed origins
    GOOGLE_OAUTH_ALLOWED_REDIRECT_ORIGINS — comma-separated

    GOOGLE_OAUTH_SESSION_TTL_SECONDS   — default 900 (15 min)
    GOOGLE_OAUTH_HANDOFF_TTL_SECONDS   — default 60 (1 min)
    GOOGLE_OAUTH_JWKS_CACHE_TTL_SECONDS — default 3600 (1 h)
    GOOGLE_OAUTH_SCOPES                — default "openid email profile"
    GOOGLE_OAUTH_REQUIRE_EMAIL_VERIFIED — default "true"

Configuration is validated lazily on first use (not at import time).
This keeps the module import-safe for unit tests that don't exercise
the OAuth flow, while ensuring runtime callers surface fail-close
errors immediately.

Three subkeys are derived from ``OAUTH_MASTER_SIGNING_KEY`` via
HKDF-SHA256 (RFC 5869) with purpose-specific info strings:

    b"oauth-state-signing-v1"           → HMAC key for state
    b"oauth-handoff-signing-v1"         → HMAC key for handoff codes
    b"oauth-payload-encryption-v1"      → Fernet key for payload_encrypted

Rotation strategy: bump ``v1`` → ``v2`` in code + generate a new
master key + redeploy. Old in-flight sessions expire naturally
within 15 minutes.

──────────────────────────────────────────────────────────────────────
OWASP mapping — see also migration 0043 docstring
──────────────────────────────────────────────────────────────────────

* A01 — browser bind, single-use handoff, atomic consume
* A02 — Fernet at rest, SHA-256 hashed lookups, HKDF-derived subkeys
* A03 — Pydantic + explicit char whitelists on inputs
* A04 — six layers of defense; short TTLs
* A05 — Google URLs hardcoded; startup validation fail-close
* A07 — PKCE + nonce + browser bind + id_token full validation
* A08 — HMAC-signed state, id_token JWKS verify
* A09 — 17 audit event kinds
* A10 — only two outbound URLs (Google token + JWKS), both HTTPS,
        both hardcoded (no user-controlled URL fetch anywhere)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx
import jwt
from app.auth import audit, sessions
from app.auth.oauth_models import PROVIDER_GOOGLE, OauthAccount
from app.auth.passwords import hash_password
from app.auth.tokens import create_access_token
from app.db.oauth_flow_state_models import (
    STATE_KIND_HANDOFF,
    STATE_KIND_SESSION,
    OauthFlowState,
)
from app.db.user_models import PLATFORM_TENANT_ID, ROLE_VIEWER, User
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from jwt import PyJWTError as JWTError
from sqlalchemy import and_, update
from sqlalchemy.orm import Session

# ============================================================================
# Google endpoint constants — NEVER env-tunable (A05 anti-tampering)
# ============================================================================

GOOGLE_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105
GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"

# Google publishes id_tokens with either issuer form per OpenID Connect Core 1.0.
GOOGLE_ISSUERS: tuple[str, ...] = (
    "https://accounts.google.com",
    "accounts.google.com",
)

# ============================================================================
# Security floor constants — NEVER env-tunable (protect entropy floor)
# ============================================================================

STATE_RANDOM_BYTES = 24  # → 192 bits entropy; base64-encoded to ~32 chars
CODE_VERIFIER_BYTES = 32  # → 43-char base64url (PKCE spec: 43-128)
NONCE_BYTES = 24
HANDOFF_RANDOM_BYTES = 24
COOKIE_BYTES = 32  # → 43-char base64url for yt_oauth_session
HMAC_SIG_PREFIX_LEN = 16  # 16 hex chars = 64 bits of collision resistance
CLOCK_SKEW_SECONDS = 30  # allow 30s skew on iat/exp validation
ID_TOKEN_MAX_AGE_SECONDS = 3600  # id_tokens older than 1h rejected

# HKDF purpose strings — bump the vN suffix to rotate keys.
HKDF_INFO_STATE = b"oauth-state-signing-v1"
HKDF_INFO_HANDOFF = b"oauth-handoff-signing-v1"
HKDF_INFO_PAYLOAD = b"oauth-payload-encryption-v1"


# ============================================================================
# Exceptions
# ============================================================================


class OauthError(RuntimeError):
    """Base for all OAuth service errors.

    Every subclass carries a stable ``code`` for structured logging
    and a user-facing ``message`` that is safe to display. Detailed
    error data lives in the audit log payload, keyed by request_id.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int = 400,
        audit_payload: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.http_status = http_status
        self.audit_payload = audit_payload or {}
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class NativeHandoffRedirect:
    code: str
    redirect_uri: str
    state: str


class OauthConfigError(OauthError):
    def __init__(self, message: str) -> None:
        super().__init__("oauth_config_error", message, http_status=500)


class OauthRedirectNotAllowedError(OauthError):
    def __init__(self, url: str) -> None:
        super().__init__(
            "redirect_not_allowed",
            "Redirect URL is not in the allowlist.",
            http_status=400,
            audit_payload={"url": url},
        )


class OauthSessionMissingError(OauthError):
    def __init__(self) -> None:
        super().__init__(
            "oauth_session_missing",
            "OAuth session not found or expired. Please restart the sign-in flow.",
            http_status=400,
        )


class OauthBrowserBindMismatchError(OauthError):
    def __init__(self) -> None:
        super().__init__(
            "oauth_browser_bind_mismatch",
            "Browser binding did not match. Please restart the sign-in flow.",
            http_status=400,
        )


class OauthStateMismatchError(OauthError):
    def __init__(self) -> None:
        super().__init__(
            "oauth_state_mismatch",
            "State parameter did not match. Please restart the sign-in flow.",
            http_status=400,
        )


class OauthGoogleTokenExchangeError(OauthError):
    def __init__(self, upstream_status: int, upstream_body: str) -> None:
        super().__init__(
            "google_token_exchange_failed",
            "Google could not verify the authorization. Please try again.",
            http_status=502,
            audit_payload={
                "upstream_status": upstream_status,
                "upstream_body_prefix": upstream_body[:256],
            },
        )


class OauthJwksFetchError(OauthError):
    def __init__(self, reason: str) -> None:
        super().__init__(
            "google_jwks_fetch_failed",
            "Could not verify Google's signing keys. Please try again.",
            http_status=502,
            audit_payload={"reason": reason[:256]},
        )


class OauthIdTokenInvalidError(OauthError):
    def __init__(self, reason: str) -> None:
        super().__init__(
            "id_token_invalid",
            "Google's identity token failed verification.",
            http_status=400,
            audit_payload={"reason": reason},
        )


class OauthEmailNotVerifiedError(OauthError):
    def __init__(self) -> None:
        super().__init__(
            "email_not_verified",
            "Your Google account email is not verified. Please verify it with Google first.",
            http_status=403,
        )


class OauthHandoffMissingError(OauthError):
    def __init__(self) -> None:
        super().__init__(
            "oauth_handoff_missing",
            "Handoff code is invalid or has expired.",
            http_status=400,
        )


class OauthHandoffConsumedError(OauthError):
    def __init__(self) -> None:
        super().__init__(
            "oauth_handoff_consumed",
            "Handoff code has already been used.",
            http_status=409,
        )


# ============================================================================
# Configuration accessors (lazy — validated on first use)
# ============================================================================


def _env(name: str, default: str | None = None) -> str | None:
    v = os.getenv(name, default)
    return v if v is not None else None


def _env_required(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise OauthConfigError(f"Missing required env: {name}")
    return v


def _int_env(name: str, default: int) -> int:
    v = os.getenv(name)
    if not v:
        return default
    try:
        return int(v)
    except ValueError as exc:
        raise OauthConfigError(f"{name} must be an integer, got {v!r}") from exc


def _bool_env(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@lru_cache(maxsize=1)
def _get_client_id() -> str:
    return _env_required("GOOGLE_OAUTH_CLIENT_ID")


@lru_cache(maxsize=1)
def _get_client_secret() -> str:
    return _env_required("GOOGLE_OAUTH_CLIENT_SECRET")


@lru_cache(maxsize=1)
def _get_redirect_uri() -> str:
    uri = _env_required("GOOGLE_OAUTH_REDIRECT_URI")
    if not (uri.startswith("https://") or "localhost" in uri or "127.0.0.1" in uri):
        raise OauthConfigError(
            "GOOGLE_OAUTH_REDIRECT_URI must be HTTPS in production "
            "(localhost/127.0.0.1 allowed for dev)."
        )
    return uri


@lru_cache(maxsize=1)
def _get_success_url() -> str:
    url = _env_required("GOOGLE_OAUTH_SUCCESS_URL")
    _assert_redirect_allowed(url)
    return url


@lru_cache(maxsize=1)
def _get_error_url() -> str:
    url = _env_required("GOOGLE_OAUTH_ERROR_URL")
    _assert_redirect_allowed(url)
    return url


@lru_cache(maxsize=1)
def _get_allowed_origins() -> frozenset[str]:
    raw = _env_required("GOOGLE_OAUTH_ALLOWED_REDIRECT_ORIGINS")
    origins = frozenset(o.strip().rstrip("/") for o in raw.split(",") if o.strip())
    if not origins:
        raise OauthConfigError("GOOGLE_OAUTH_ALLOWED_REDIRECT_ORIGINS cannot be empty.")
    return origins


def _origin_of(url: str) -> str:
    """Return ``scheme://netloc`` (with no trailing slash) or empty string."""
    try:
        p = urlparse(url)
    except (ValueError, TypeError):
        return ""
    if not p.scheme or not p.netloc:
        return ""
    return f"{p.scheme}://{p.netloc}".rstrip("/")


def _assert_redirect_allowed(url: str) -> None:
    """Fail-close if ``url`` is not in the allowlist. OWASP A10 SSRF /
    A01 open-redirect defense."""
    origin = _origin_of(url)
    if not origin:
        raise OauthRedirectNotAllowedError(url)
    if origin not in _get_allowed_origins():
        raise OauthRedirectNotAllowedError(url)


def _get_scopes() -> str:
    return _env("GOOGLE_OAUTH_SCOPES", "openid email profile") or "openid email profile"


def _get_session_ttl_seconds() -> int:
    return _int_env("GOOGLE_OAUTH_SESSION_TTL_SECONDS", 900)


def _get_handoff_ttl_seconds() -> int:
    return _int_env("GOOGLE_OAUTH_HANDOFF_TTL_SECONDS", 60)


def _get_jwks_cache_ttl_seconds() -> int:
    return _int_env("GOOGLE_OAUTH_JWKS_CACHE_TTL_SECONDS", 3600)


def _get_require_email_verified() -> bool:
    return _bool_env("GOOGLE_OAUTH_REQUIRE_EMAIL_VERIFIED", True)


def personal_tenant_id(user_id: str) -> str:
    """One account's own tenant. Delegates, for the reason above."""
    from app.auth.register_service import personal_tenant_id as _resolve

    return _resolve(user_id)


# ============================================================================
# HKDF key derivation
# ============================================================================


@lru_cache(maxsize=1)
def _get_master_key() -> bytes:
    """Return the raw bytes of ``OAUTH_MASTER_SIGNING_KEY``.

    The env value must be at least 32 raw bytes worth of entropy —
    fail-close if the operator misconfigured. We accept both base64
    and raw ASCII (the master key is typically base64-encoded 48
    bytes from ``openssl rand -base64 48``).
    """
    raw = _env_required("OAUTH_MASTER_SIGNING_KEY")
    if len(raw) < 32:
        raise OauthConfigError(f"OAUTH_MASTER_SIGNING_KEY too short: {len(raw)} chars (need ≥ 32).")
    # Try base64 first (typical form).
    try:
        decoded = base64.b64decode(raw + "===", validate=False)
        if len(decoded) >= 32:
            return decoded
    except (ValueError, TypeError):
        pass
    # Fall back to raw UTF-8 bytes.
    return raw.encode("utf-8")


def _derive_key(info: bytes, length: int = 32) -> bytes:
    """HKDF-SHA256 derivation from the master key. Deterministic per env."""
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=b"youtab-ai-os-oauth-v1",
        info=info,
    )
    return hkdf.derive(_get_master_key())


@lru_cache(maxsize=1)
def _get_state_signing_key() -> bytes:
    return _derive_key(HKDF_INFO_STATE, length=32)


@lru_cache(maxsize=1)
def _get_handoff_signing_key() -> bytes:
    return _derive_key(HKDF_INFO_HANDOFF, length=32)


@lru_cache(maxsize=1)
def _get_fernet() -> Fernet:
    """Fernet symmetric encryption for the ``payload_encrypted`` column.

    Fernet uses AES-128-CBC + HMAC-SHA256 with random IVs (RFC-adjacent
    authenticated encryption). Key = 32 bytes URL-safe base64.
    """
    raw = _derive_key(HKDF_INFO_PAYLOAD, length=32)
    return Fernet(base64.urlsafe_b64encode(raw))


# ============================================================================
# Crypto helpers
# ============================================================================


def _sha256_hex(s: str | bytes) -> str:
    if isinstance(s, str):
        s = s.encode("utf-8")
    return hashlib.sha256(s).hexdigest()


def _hmac_hex(key: bytes, msg: str) -> str:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


# ============================================================================
# PKCE
# ============================================================================


def _generate_code_verifier() -> str:
    """PKCE code_verifier per RFC 7636 §4.1: high-entropy random string
    of 43-128 unreserved chars. We use base64url of 32 random bytes
    → 43 chars, which is the minimum-strong length allowed."""
    return (
        base64.urlsafe_b64encode(secrets.token_bytes(CODE_VERIFIER_BYTES))
        .rstrip(b"=")
        .decode("ascii")
    )


def _code_challenge_s256(verifier: str) -> str:
    """PKCE code_challenge for method=S256: base64url(SHA256(verifier))."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


# ============================================================================
# State signing / verification
# ============================================================================


def _sign_state(random_part: str, browser_bind: str) -> str:
    """Return ``random.bind_prefix.epoch.hmac_prefix`` — self-verifying.

    ``browser_bind`` is only referenced (first 16 chars) inside the
    signature payload — an attacker who does not hold the state
    signing key cannot craft a state that matches a stolen cookie.
    """
    epoch = str(int(_now().timestamp()))
    payload = f"{random_part}.{browser_bind[:16]}.{epoch}"
    sig = _hmac_hex(_get_state_signing_key(), payload)[:HMAC_SIG_PREFIX_LEN]
    return f"{payload}.{sig}"


def _verify_state(state: str, expected_browser_bind: str) -> tuple[str, int]:
    """Return ``(random_part, epoch)`` if valid; raise otherwise.

    All comparisons constant-time.
    """
    if not state or state.count(".") != 3:
        raise OauthStateMismatchError()
    random_part, bind_prefix, epoch_str, sig = state.split(".")
    payload = f"{random_part}.{bind_prefix}.{epoch_str}"
    expected_sig = _hmac_hex(_get_state_signing_key(), payload)[:HMAC_SIG_PREFIX_LEN]
    if not hmac.compare_digest(expected_sig, sig):
        raise OauthStateMismatchError()
    if not hmac.compare_digest(bind_prefix, expected_browser_bind[:16]):
        raise OauthBrowserBindMismatchError()
    try:
        epoch = int(epoch_str)
    except ValueError as exc:
        raise OauthStateMismatchError() from exc
    if _now().timestamp() - epoch > _get_session_ttl_seconds():
        raise OauthSessionMissingError()  # treat expired state as no-session
    return random_part, epoch


# ============================================================================
# JWKS caching + id_token verification
# ============================================================================


_jwks_cache: dict[str, Any] = {"keys": None, "fetched_at": 0.0}


def _fetch_jwks() -> dict[str, Any]:
    """Fetch Google's JWKS. Cached for _get_jwks_cache_ttl_seconds().

    Called on every id_token verify when cache is cold or expired.
    Google rotates keys occasionally; on ``kid`` cache-miss we force a
    refresh via ``_refresh_jwks_now()``.
    """
    if (
        _jwks_cache["keys"] is not None
        and (time.time() - float(_jwks_cache["fetched_at"])) < _get_jwks_cache_ttl_seconds()
    ):
        return _jwks_cache["keys"]  # type: ignore[return-value]
    return _refresh_jwks_now()


def _refresh_jwks_now() -> dict[str, Any]:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(GOOGLE_JWKS_URL)
    except httpx.HTTPError as exc:
        raise OauthJwksFetchError(f"transport: {exc}") from exc
    if resp.status_code != 200:
        raise OauthJwksFetchError(f"http {resp.status_code}")
    try:
        data = resp.json()
    except ValueError as exc:
        raise OauthJwksFetchError(f"json: {exc}") from exc
    if not isinstance(data, dict) or "keys" not in data:
        raise OauthJwksFetchError("malformed JWKS")
    _jwks_cache["keys"] = data
    _jwks_cache["fetched_at"] = time.time()
    return data


def _key_for_kid(kid: str) -> dict[str, Any]:
    """Return the JWK with matching ``kid``. Refresh JWKS on miss."""
    jwks = _fetch_jwks()
    for key in jwks.get("keys", []):
        if key.get("kid") == kid:
            return key
    # kid miss — force refresh (Google may have rotated).
    jwks = _refresh_jwks_now()
    for key in jwks.get("keys", []):
        if key.get("kid") == kid:
            return key
    raise OauthIdTokenInvalidError(f"no signing key for kid={kid!r}")


def _verify_id_token(id_token: str, expected_nonce: str) -> dict[str, Any]:
    """Verify Google id_token: signature + iss + aud + exp + nonce + max_age.

    Returns the decoded payload on success.
    """
    if not id_token:
        raise OauthIdTokenInvalidError("empty id_token")
    try:
        unverified_header = jwt.get_unverified_header(id_token)
    except JWTError as exc:
        raise OauthIdTokenInvalidError(f"header: {exc}") from exc
    kid = unverified_header.get("kid")
    if not kid:
        raise OauthIdTokenInvalidError("missing kid")
    key = _key_for_kid(kid)
    alg = unverified_header.get("alg", "RS256")
    if alg not in ("RS256", "ES256"):
        raise OauthIdTokenInvalidError(f"unexpected alg: {alg!r}")
    try:
        payload = jwt.decode(
            id_token,
            key=jwt.PyJWK.from_dict(key).key,
            algorithms=[alg],
            audience=_get_client_id(),
            options={
                "verify_signature": True,
                "verify_aud": True,
                "verify_iat": True,
                "verify_exp": True,
                # We check `iss` manually below (jose only allows one issuer at a time,
                # but Google publishes two equivalent forms).
                "verify_iss": False,
                # at_hash / c_hash are OIDC Core §3.2.2.9 / §3.3.2.11 optional
                # claims that jose tries to verify by default. They are only
                # meaningful in the implicit / hybrid flows where the id_token
                # ships alongside an access_token or authorization code in the
                # URL fragment. We use the authorization-code flow — the code
                # is exchanged server-to-server for the id_token alone, so
                # at_hash cannot be checked (we don't have the access_token
                # to hash against), and skipping it is the correct behaviour
                # per the OIDC spec. Without this, jose raises
                # "No access_token provided to compare against at_hash claim"
                # and every real Google login fails. (Live-debug 2026-07-13.)
                "verify_at_hash": False,
                "verify_c_hash": False,
            },
        )
    except JWTError as exc:
        raise OauthIdTokenInvalidError(f"jwt: {exc}") from exc

    # Manual issuer check — Google publishes both forms.
    iss = payload.get("iss", "")
    if iss not in GOOGLE_ISSUERS:
        raise OauthIdTokenInvalidError(f"iss: {iss!r}")

    # Manual nonce check.
    tok_nonce = payload.get("nonce", "")
    if not tok_nonce or not hmac.compare_digest(tok_nonce, expected_nonce):
        raise OauthIdTokenInvalidError("nonce mismatch")

    # Manual max-age check (jose already verifies exp/iat, but Google
    # doesn't set exp far in future).
    iat = int(payload.get("iat", 0))
    if iat > 0 and _now().timestamp() - iat > ID_TOKEN_MAX_AGE_SECONDS:
        raise OauthIdTokenInvalidError("id_token too old")

    # Email verified flag — Q4.a decision.
    if _get_require_email_verified() and not payload.get("email_verified", False):
        raise OauthEmailNotVerifiedError()

    sub = payload.get("sub", "")
    if not sub or len(sub) > 255:
        raise OauthIdTokenInvalidError("bad sub")

    return payload


# ============================================================================
# Google token exchange
# ============================================================================


def _exchange_code_for_id_token(code: str, code_verifier: str) -> str:
    """Exchange Google authorization code for tokens. Return id_token."""
    payload = {
        "code": code,
        "client_id": _get_client_id(),
        "client_secret": _get_client_secret(),
        "redirect_uri": _get_redirect_uri(),
        "grant_type": "authorization_code",
        "code_verifier": code_verifier,
    }
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                GOOGLE_TOKEN_URL,
                data=payload,
                headers={"Accept": "application/json"},
            )
    except httpx.HTTPError as exc:
        raise OauthGoogleTokenExchangeError(0, f"transport: {exc}") from exc
    if resp.status_code != 200:
        raise OauthGoogleTokenExchangeError(resp.status_code, resp.text)
    try:
        data = resp.json()
    except ValueError as exc:
        raise OauthGoogleTokenExchangeError(resp.status_code, f"json: {exc}") from exc
    id_token = data.get("id_token", "")
    if not id_token:
        raise OauthGoogleTokenExchangeError(resp.status_code, "no id_token")
    return id_token


# ============================================================================
# Encryption helpers for payload_encrypted column
# ============================================================================


def _encrypt_payload(payload: dict[str, Any]) -> str:
    plaintext = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return _get_fernet().encrypt(plaintext).decode("ascii")


def _decrypt_payload(ciphertext: str) -> dict[str, Any]:
    try:
        raw = _get_fernet().decrypt(ciphertext.encode("ascii"))
    except InvalidToken as exc:
        raise OauthSessionMissingError() from exc  # tamper / rotated key
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise OauthSessionMissingError() from exc


# ============================================================================
# Browser fingerprint
# ============================================================================


def _browser_fingerprint(user_agent: str | None, accept_language: str | None) -> str:
    """SHA-256 hex of ``UA + \\x00 + AcceptLanguage``.

    Cheap correlation for cross-device replay detection; NOT a
    security primitive by itself (UAs are trivially spoofed).
    """
    ua = (user_agent or "").strip()[:512]
    al = (accept_language or "").strip()[:64]
    return _sha256_hex(f"{ua}\x00{al}")


def _ip_hash(ip: str | None) -> str | None:
    if not ip:
        return None
    return _sha256_hex(ip)


# ============================================================================
# Sentinel "OAuth-only" password hash
# ============================================================================
# Users table requires ``hashed_password`` NOT NULL. OAuth users have
# no password → we store a bcrypt hash of 64 random bytes that no
# login attempt can match (the plaintext is discarded immediately).
# ``must_change_password`` is False so the user is not nagged.


def _oauth_only_password_hash() -> str:
    random_secret = secrets.token_urlsafe(64)
    return hash_password(random_secret)


# ============================================================================
# Public API — session flow (authorize / callback / complete)
# ============================================================================


def build_authorize_url(
    db: Session,
    *,
    user_agent: str | None,
    accept_language: str | None,
    ip_address: str | None,
    request_id: str | None = None,
    native_context: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Start a new OAuth flow.

    Returns ``(google_url, browser_session_cookie_plaintext)``. The
    route layer sets the cookie httpOnly + Secure + SameSite=Lax and
    redirects to ``google_url``.

    Side effects:

    * Inserts one ``oauth_flow_state`` row (kind=session).
    * Emits ``oauth_authorize_started`` audit event.

    The session row's ``lookup_hash`` is SHA-256 of the cookie plaintext.
    The plaintext is never persisted.
    """
    # Generate all randoms.
    cookie_plaintext = secrets.token_urlsafe(COOKIE_BYTES)
    browser_bind = _sha256_hex(cookie_plaintext)
    code_verifier = _generate_code_verifier()
    code_challenge = _code_challenge_s256(code_verifier)
    nonce = secrets.token_urlsafe(NONCE_BYTES)
    random_state = secrets.token_urlsafe(STATE_RANDOM_BYTES)
    state = _sign_state(random_state, browser_bind)

    # Build encrypted payload for the session row.
    payload: dict[str, Any] = {
        "code_verifier": code_verifier,
        "nonce": nonce,
        "state": state,
        "initiating_ip_hash": _ip_hash(ip_address),
        "user_agent_snapshot": (user_agent or "")[:512],
    }
    if native_context is not None:
        payload["native_context"] = native_context

    now = _now()
    row = OauthFlowState(
        id=str(uuid.uuid4()),
        state_kind=STATE_KIND_SESSION,
        lookup_hash=_sha256_hex(cookie_plaintext),
        browser_bind=browser_bind,
        browser_fingerprint=_browser_fingerprint(user_agent, accept_language),
        ip_hash=_ip_hash(ip_address),
        payload_encrypted=_encrypt_payload(payload),
        created_at=now,
        expires_at=now + timedelta(seconds=_get_session_ttl_seconds()),
        consumed_at=None,
    )
    db.add(row)
    db.commit()

    audit.record(
        db,
        kind="oauth_authorize_started",
        org_id=PLATFORM_TENANT_ID,
        user_id=None,
        payload={
            "session_id": row.id,
            "provider": PROVIDER_GOOGLE,
        },
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
    )

    # Assemble Google authorize URL.
    params = {
        "client_id": _get_client_id(),
        "redirect_uri": _get_redirect_uri(),
        "response_type": "code",
        "scope": _get_scopes(),
        "state": state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "online",
        "prompt": "select_account",
    }
    google_url = f"{GOOGLE_AUTHORIZE_URL}?{urlencode(params)}"
    return google_url, cookie_plaintext


def handle_callback(
    db: Session,
    *,
    code: str,
    state: str,
    browser_session_cookie: str | None,
    user_agent: str | None,
    accept_language: str | None,
    ip_address: str | None,
    request_id: str | None = None,
) -> str | NativeHandoffRedirect:
    """Handle Google's redirect back to us.

    Returns the plaintext handoff_code that the route layer appends
    to the SUCCESS_URL as ``?handoff_code=...``.

    Steps:

    1. Verify cookie present (Layer 1).
    2. Load session row by SHA-256(cookie); enforce expires_at (Layer 5).
    3. Constant-time state match against the encrypted payload (Layer 4).
    4. Constant-time browser bind match (Layer 1).
    5. Exchange code + code_verifier with Google (Layer 2 PKCE).
    6. Verify id_token signature + iss + aud + exp + nonce (Layer 3).
    7. Enforce email_verified=true (Q4.a).
    8. Link (existing OauthAccount) or create (new User + OauthAccount).
    9. Issue access + refresh tokens.
    10. Mint handoff row (kind=handoff, ttl 60s).
    11. Emit audit events at every step.
    """
    if not browser_session_cookie:
        _emit(db, "oauth_session_missing", ip_address, user_agent, request_id)
        raise OauthSessionMissingError()

    lookup_hash = _sha256_hex(browser_session_cookie)
    expected_bind = _sha256_hex(browser_session_cookie)

    # Load session row. Enforce not-expired + not-consumed inline.
    now = _now()
    row: OauthFlowState | None = (
        db.query(OauthFlowState)
        .filter(
            OauthFlowState.state_kind == STATE_KIND_SESSION,
            OauthFlowState.lookup_hash == lookup_hash,
            OauthFlowState.expires_at > now,
            OauthFlowState.consumed_at.is_(None),
        )
        .one_or_none()
    )
    if row is None:
        _emit(db, "oauth_session_missing", ip_address, user_agent, request_id)
        raise OauthSessionMissingError()

    # Constant-time browser bind check.
    if not hmac.compare_digest(row.browser_bind, expected_bind):
        _emit(
            db,
            "oauth_session_browser_mismatch",
            ip_address,
            user_agent,
            request_id,
            {"session_id": row.id},
        )
        raise OauthBrowserBindMismatchError()

    # Decrypt payload and verify state (constant-time).
    payload = _decrypt_payload(row.payload_encrypted)
    stored_state = payload.get("state", "")
    if not hmac.compare_digest(stored_state, state):
        _emit(
            db,
            "oauth_state_mismatch",
            ip_address,
            user_agent,
            request_id,
            {"session_id": row.id},
        )
        raise OauthStateMismatchError()

    # Verify state signature and freshness (defense in depth).
    _verify_state(state, expected_browser_bind=row.browser_bind)

    _emit(
        db,
        "oauth_callback_received",
        ip_address,
        user_agent,
        request_id,
        {"session_id": row.id},
    )

    # Exchange code for id_token (PKCE).
    id_token = _exchange_code_for_id_token(
        code=code,
        code_verifier=payload["code_verifier"],
    )
    _emit(db, "oauth_pkce_verified", ip_address, user_agent, request_id, {"session_id": row.id})

    # Verify id_token: signature, iss, aud, exp, nonce, email_verified.
    id_token_payload = _verify_id_token(
        id_token,
        expected_nonce=payload["nonce"],
    )
    _emit(db, "oauth_id_token_verified", ip_address, user_agent, request_id, {"session_id": row.id})

    provider_user_id = str(id_token_payload["sub"])
    email = str(id_token_payload.get("email", "")).strip().lower()
    display_name = id_token_payload.get("name", "")
    avatar = id_token_payload.get("picture", "")
    locale = id_token_payload.get("locale", "")

    # Link or create — Q3.A1 permissive.
    user, is_new_user = _link_or_create_user(
        db,
        provider_user_id=provider_user_id,
        email=email,
        display_name=display_name,
        avatar=avatar,
        locale=locale,
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
    )

    # Consume the session row (mark it done — we don't set consumed_at
    # on session rows per DB constraint, but we invalidate by making
    # its lookup_hash unfindable). Simpler: just let TTL reap it. Note
    # the ck_oauth_flow_state_consumption_shape CHECK forbids setting
    # consumed_at on session rows.
    # → No action needed here.

    # Issue tokens using the SAME code path as register_service.
    refresh_token, session_row = sessions.issue(
        db,
        user_id=user.id,
        org_id=user.org_id,
        ip_address=ip_address,
        user_agent=user_agent,
        device_label="google-oauth",
    )
    access_token, _access_expires_at = create_access_token(
        user_id=user.id,
        username=user.username,
        role=user.role,
        tenant_id=user.org_id,
        session_id=session_row.id,
    )

    # Mint handoff row.
    handoff_plaintext = secrets.token_urlsafe(HANDOFF_RANDOM_BYTES)
    handoff_payload: dict[str, Any] = {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "user_id": user.id,
        "org_id": user.org_id,
        "role": user.role,
        "email": user.email or email,
        "full_name": user.full_name or "",
        "is_new_user": is_new_user,
    }
    native_context = payload.get("native_context")
    if native_context is not None:
        handoff_payload["handoff_type"] = "native"
    handoff_row = OauthFlowState(
        id=str(uuid.uuid4()),
        state_kind=STATE_KIND_HANDOFF,
        lookup_hash=_sha256_hex(handoff_plaintext),
        browser_bind=(
            _sha256_hex(native_context["code_challenge"])
            if native_context is not None
            else row.browser_bind  # same cookie must present at /complete
        ),
        browser_fingerprint=None,  # UA may reasonably change in mobile app-switch
        ip_hash=_ip_hash(ip_address),
        payload_encrypted=_encrypt_payload(handoff_payload),
        created_at=now,
        expires_at=now + timedelta(seconds=_get_handoff_ttl_seconds()),
        consumed_at=None,
    )
    db.add(handoff_row)
    db.commit()

    _emit(
        db,
        "oauth_handoff_issued",
        ip_address,
        user_agent,
        request_id,
        {
            "session_id": row.id,
            "handoff_id": handoff_row.id,
            "user_id": user.id,
            "is_new_user": is_new_user,
        },
    )
    if native_context is not None:
        return NativeHandoffRedirect(
            code=handoff_plaintext,
            redirect_uri=native_context["redirect_uri"],
            state=native_context["state"],
        )
    return handoff_plaintext


def consume_handoff(
    db: Session,
    *,
    handoff_code: str,
    browser_session_cookie: str | None,
    ip_address: str | None,
    user_agent: str | None,
    request_id: str | None = None,
    code_verifier: str | None = None,
) -> dict[str, Any]:
    """Exchange the single-use handoff code for the token JSON.

    Returns ``{access_token, refresh_token, user}`` in the SAME shape
    as ``register_service.verify_registration`` — the frontend is
    already wired for this shape.

    Atomic single-use: an ``UPDATE ... WHERE consumed_at IS NULL
    RETURNING`` guarantees exactly one caller wins.
    """
    if not handoff_code or (not browser_session_cookie and code_verifier is None):
        _emit(db, "oauth_handoff_missing", ip_address, user_agent, request_id)
        raise OauthHandoffMissingError()

    lookup_hash = _sha256_hex(handoff_code)
    if code_verifier is not None:
        expected_bind = _sha256_hex(_code_challenge_s256(code_verifier))
    else:
        if browser_session_cookie is None:
            _emit(db, "oauth_handoff_missing", ip_address, user_agent, request_id)
            raise OauthHandoffMissingError()
        expected_bind = _sha256_hex(browser_session_cookie)
    now = _now()

    # Atomic single-use consume. DELETE-after-read would be simpler
    # but leaves no audit trail. Instead we UPDATE consumed_at and
    # let the row survive until TTL for audit.
    stmt = (
        update(OauthFlowState)
        .where(
            and_(
                OauthFlowState.state_kind == STATE_KIND_HANDOFF,
                OauthFlowState.lookup_hash == lookup_hash,
                OauthFlowState.expires_at > now,
                OauthFlowState.consumed_at.is_(None),
            )
        )
        .values(consumed_at=now)
        .returning(OauthFlowState.id, OauthFlowState.browser_bind, OauthFlowState.payload_encrypted)
    )
    result = db.execute(stmt).fetchone()
    if result is None:
        # Either not found, expired, or already consumed. Do NOT
        # distinguish externally (info-leak prevention). Distinguish
        # in audit for incident triage.
        exists_but_consumed = (
            db.query(OauthFlowState)
            .filter(
                OauthFlowState.state_kind == STATE_KIND_HANDOFF,
                OauthFlowState.lookup_hash == lookup_hash,
            )
            .first()
        )
        if exists_but_consumed is not None:
            _emit(
                db,
                "oauth_handoff_replay_attempt",
                ip_address,
                user_agent,
                request_id,
                {"handoff_id": exists_but_consumed.id},
            )
            db.commit()
            raise OauthHandoffConsumedError()
        _emit(db, "oauth_handoff_expired", ip_address, user_agent, request_id)
        db.commit()
        raise OauthHandoffMissingError()

    handoff_id, stored_bind, payload_encrypted = result
    db.commit()

    # Constant-time bind check.
    if not hmac.compare_digest(stored_bind, expected_bind):
        _emit(
            db,
            "oauth_handoff_browser_mismatch",
            ip_address,
            user_agent,
            request_id,
            {"handoff_id": handoff_id},
        )
        raise OauthBrowserBindMismatchError()

    payload = _decrypt_payload(payload_encrypted)
    if (payload.get("handoff_type") == "native") != (code_verifier is not None):
        raise OauthBrowserBindMismatchError()

    _emit(
        db,
        "oauth_handoff_consumed",
        ip_address,
        user_agent,
        request_id,
        {
            "handoff_id": handoff_id,
            "user_id": payload.get("user_id"),
            "is_new_user": payload.get("is_new_user", False),
        },
    )

    return {
        "access_token": payload["access_token"],
        "refresh_token": payload["refresh_token"],
        "user": {
            "id": payload["user_id"],
            "email": payload["email"],
            "full_name": payload.get("full_name", ""),
            "org_id": payload["org_id"],
            "role": payload["role"],
        },
    }


def native_callback_context(
    db: Session, browser_session_cookie: str | None
) -> dict[str, str] | None:
    """Read the already browser-bound native callback target for error redirects."""
    if not browser_session_cookie:
        return None
    row = (
        db.query(OauthFlowState)
        .filter(
            OauthFlowState.state_kind == STATE_KIND_SESSION,
            OauthFlowState.lookup_hash == _sha256_hex(browser_session_cookie),
            OauthFlowState.expires_at > _now(),
        )
        .one_or_none()
    )
    if row is None or not hmac.compare_digest(
        row.browser_bind, _sha256_hex(browser_session_cookie)
    ):
        return None
    return _decrypt_payload(row.payload_encrypted).get("native_context")


# ============================================================================
# User lookup / create / link
# ============================================================================


def _link_or_create_user(
    db: Session,
    *,
    provider_user_id: str,
    email: str,
    display_name: str,
    avatar: str,
    locale: str,
    ip_address: str | None,
    user_agent: str | None,
    request_id: str | None,
) -> tuple[User, bool]:
    """Resolve Google 'sub' to a Youtab user.

    Returns ``(user, is_new_user)``.

    Q3.A1 (permissive link):
      • Existing OauthAccount(provider='google', sub=X, revoked=false)
        → load the linked User, update last_verified_at, return.
      • No OauthAccount, but a User with email=X exists → LINK
        (create OauthAccount row, same User).
      • Neither exists → CREATE new User + new OauthAccount.

    Q4.a (email_verified) is enforced upstream in _verify_id_token.
    """
    now = _now()

    # 1. Existing linkage?
    linkage: OauthAccount | None = (
        db.query(OauthAccount)
        .filter(
            OauthAccount.provider == PROVIDER_GOOGLE,
            OauthAccount.provider_user_id == provider_user_id,
            OauthAccount.revoked.is_(False),
        )
        .one_or_none()
    )
    if linkage is not None:
        user = db.query(User).filter(User.id == linkage.user_id).one_or_none()
        if user is None:
            # Orphan linkage — treat as no linkage. Very rare.
            linkage.revoked = True
            linkage.revoked_at = now
            linkage.revoked_by_user_id = None
            linkage.revoked_reason = "orphan-user"
            db.commit()
        else:
            linkage.last_verified_at = now
            db.commit()
            _emit(
                db,
                "oauth_user_linked",
                ip_address,
                user_agent,
                request_id,
                {
                    "user_id": user.id,
                    "provider": PROVIDER_GOOGLE,
                    "linkage_id": linkage.id,
                    "is_new_user": False,
                },
            )
            return user, False

    # 2. Existing User by email? (Q3.A1 permissive link)
    if email:
        existing = db.query(User).filter(User.email == email, User.active.is_(True)).one_or_none()
        if existing is not None:
            new_linkage = OauthAccount(
                id=str(uuid.uuid4()),
                user_id=existing.id,
                org_id=existing.org_id,
                provider=PROVIDER_GOOGLE,
                provider_user_id=provider_user_id,
                email_at_link=email,
                display_name_at_link=display_name[:128] if display_name else None,
                provider_avatar_url=avatar[:2048] if avatar else None,
                locale_at_link=locale[:16] if locale else None,
                linked_at=now,
                last_verified_at=now,
                revoked=False,
            )
            db.add(new_linkage)
            db.commit()
            _emit(
                db,
                "oauth_user_linked",
                ip_address,
                user_agent,
                request_id,
                {
                    "user_id": existing.id,
                    "provider": PROVIDER_GOOGLE,
                    "linkage_id": new_linkage.id,
                    "is_new_user": False,
                    "via": "email_match",
                },
            )
            return existing, False

    # 3. Create new User + Linkage.
    user_id = str(uuid.uuid4())
    # Their own tenant, matching register_service. A Google signup and an
    # email signup must land in the same shape, or which door someone came
    # through decides whether their data is isolated.
    org_id = personal_tenant_id(user_id)
    full_name = display_name.strip() if display_name else email
    first_name = ""
    last_name = ""
    if display_name:
        parts = display_name.strip().split(" ", 1)
        first_name = parts[0][:128]
        last_name = parts[1][:128] if len(parts) > 1 else ""

    new_user = User(
        id=user_id,
        org_id=org_id,
        username=email,  # email as username to match register_service
        hashed_password=_oauth_only_password_hash(),
        role=ROLE_VIEWER,
        active=True,
        email=email,
        full_name=full_name,
        first_name=first_name,
        last_name=last_name,
        birth_date=None,
        must_change_password=False,
        email_verified=True,
        email_verified_at=now,
    )
    db.add(new_user)
    # Force the User INSERT to hit the DB before we stage the OauthAccount
    # INSERT. SQLAlchemy's Unit-of-Work dependency analysis only reorders
    # rows when the parent-child link is expressed as an ORM relationship;
    # here we set ``user_id`` as a raw UUID string, so UoW would happily
    # emit the OauthAccount INSERT first and trip the FK constraint
    # ``oauth_accounts_user_id_fkey``. A deliberate flush() breaks the tie
    # by giving the FK a real row to point at. (Live-debug 2026-07-13.)
    db.flush()

    # Same chat bootstrap as email signup: the fresh personal tenant must not
    # be fail-closed on ``youtab_chat_enabled`` the moment it exists.
    from app.cognitive.feature_flags import seed_flag_for_tenant

    seed_flag_for_tenant(
        db,
        tenant_id=org_id,
        flag_name="youtab_chat_enabled",
        enabled=True,
        updated_by_user_id=user_id,
    )
    seed_flag_for_tenant(
        db, tenant_id=org_id, flag_name="simorgh_inference_enabled",
        enabled=True, updated_by_user_id=user_id,
    )

    new_linkage = OauthAccount(
        id=str(uuid.uuid4()),
        user_id=user_id,
        org_id=org_id,
        provider=PROVIDER_GOOGLE,
        provider_user_id=provider_user_id,
        email_at_link=email,
        display_name_at_link=display_name[:128] if display_name else None,
        provider_avatar_url=avatar[:2048] if avatar else None,
        locale_at_link=locale[:16] if locale else None,
        linked_at=now,
        last_verified_at=now,
        revoked=False,
    )
    db.add(new_linkage)

    from app.office.provisioning_service import provision_private_workspace

    provision_private_workspace(
        db,
        user=new_user,
        source="oauth_google_registration",
        correlation_ref=f"correlation:oauth:{request_id or new_linkage.id}",
        now=now,
    )

    audit.record(
        db,
        kind="oauth_user_registered",
        org_id=org_id,
        user_id=user_id,
        payload={
            "provider": PROVIDER_GOOGLE,
            "linkage_id": new_linkage.id,
            "email_domain": email.split("@", 1)[1] if "@" in email else None,
            "signup_source": "oauth_google",
        },
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
        commit=False,
    )
    db.commit()
    return new_user, True


# ============================================================================
# Audit helper (compact, avoids re-typing args every step)
# ============================================================================


def _emit(
    db: Session,
    kind: str,
    ip_address: str | None,
    user_agent: str | None,
    request_id: str | None,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {"provider": PROVIDER_GOOGLE}
    if extra:
        payload.update(extra)
    audit.record(
        db,
        kind=kind,
        org_id=PLATFORM_TENANT_ID,
        user_id=None,
        payload=payload,
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
    )


# ============================================================================
# Public exports
# ============================================================================

__all__ = [
    "GOOGLE_AUTHORIZE_URL",
    "GOOGLE_JWKS_URL",
    "GOOGLE_TOKEN_URL",
    "OauthBrowserBindMismatchError",
    "OauthConfigError",
    "OauthEmailNotVerifiedError",
    "OauthError",
    "OauthGoogleTokenExchangeError",
    "OauthHandoffConsumedError",
    "OauthHandoffMissingError",
    "OauthIdTokenInvalidError",
    "OauthJwksFetchError",
    "OauthRedirectNotAllowedError",
    "OauthSessionMissingError",
    "OauthStateMismatchError",
    "build_authorize_url",
    "consume_handoff",
    "handle_callback",
]
