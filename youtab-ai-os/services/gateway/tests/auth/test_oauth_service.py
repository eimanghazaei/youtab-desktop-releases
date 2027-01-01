"""Unit tests for ``app.auth.oauth_service`` — Google OAuth flow.

Test strategy (matches project pattern):

* **In-memory SQLite** — matches ``test_audit_log_service`` and
  ``test_email_log_service``. Full schema via ``Base.metadata.create_all``.
* **Zero real network** — every ``httpx`` call to Google (token
  exchange + JWKS) is mocked via ``unittest.mock.patch``.
* **Fake RSA keypair** — generate a test key, publish the public JWK
  via the mocked JWKS endpoint, sign test id_tokens with the private
  key. The service verifies signatures for real.
* **Env vars per test** — ``monkeypatch.setenv`` + explicit ``lru_cache``
  clear so tests don't leak config into each other.

Coverage matrix (20 tests):

* Crypto primitives:
    - test_hkdf_derivation_deterministic
    - test_hkdf_subkeys_independent
    - test_fernet_roundtrip
    - test_state_sign_verify_roundtrip
    - test_state_verify_rejects_forged_sig
    - test_state_verify_rejects_wrong_bind
    - test_pkce_code_verifier_length
    - test_pkce_challenge_matches_verifier

* Config:
    - test_config_missing_master_key_raises

* Session flow:
    - test_build_authorize_url_creates_session
    - test_build_authorize_url_encodes_all_params

* Callback flow:
    - test_callback_creates_new_user
    - test_callback_links_existing_email_user_permissive
    - test_callback_reuses_existing_oauth_account
    - test_callback_rejects_missing_cookie
    - test_callback_rejects_wrong_cookie
    - test_callback_rejects_email_not_verified
    - test_callback_rejects_id_token_bad_nonce

* Handoff flow:
    - test_consume_handoff_success
    - test_consume_handoff_double_consume_rejected
    - test_consume_handoff_wrong_cookie_rejected
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import uuid
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import jwt
import pytest
from app.auth.oauth_models import PROVIDER_GOOGLE, OauthAccount
from app.db.database import Base
from app.db.model_registry import register_all_models

# NOTE: Import ordering matters — we let register the ORM models in
# ``Base.metadata`` before we import ``oauth_service`` (which touches
# env config on first call via lru_cache).
from app.db.oauth_flow_state_models import (
    STATE_KIND_HANDOFF,
    STATE_KIND_SESSION,
    OauthFlowState,
)
from app.db.user_models import User
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# ============================================================================
# Fixtures
# ============================================================================


def _clear_oauth_service_caches() -> None:
    """Reset ``functools.lru_cache`` on every config accessor so a test's
    ``monkeypatch.setenv`` actually takes effect. Missing this = tests
    leak config to each other."""
    from app.auth import oauth_service

    for fn_name in (
        "_get_client_id",
        "_get_client_secret",
        "_get_redirect_uri",
        "_get_success_url",
        "_get_error_url",
        "_get_allowed_origins",
        "_get_master_key",
        "_get_state_signing_key",
        "_get_handoff_signing_key",
        "_get_fernet",
    ):
        fn = getattr(oauth_service, fn_name, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()
    # Reset in-memory JWKS cache.
    oauth_service._jwks_cache["keys"] = None
    oauth_service._jwks_cache["fetched_at"] = 0.0


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure a valid OAuth env for the test. Callers can override
    individual keys with additional monkeypatch.setenv calls."""
    monkeypatch.setenv(
        "OAUTH_MASTER_SIGNING_KEY",
        "DfvaBWh5OnOmkk6oMkYdV3ytZFiGrRm70sL2Bv/SV1QML5jnrkN1Wh7BjTaE7KD2",
    )
    monkeypatch.setenv(
        "GOOGLE_OAUTH_CLIENT_ID",
        "test-client-id.apps.googleusercontent.com",
    )
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv(
        "GOOGLE_OAUTH_REDIRECT_URI",
        "http://localhost:8000/v1/auth/oauth/google/callback",
    )
    monkeypatch.setenv("GOOGLE_OAUTH_SUCCESS_URL", "http://localhost:3000/pc/oauth-complete")
    monkeypatch.setenv("GOOGLE_OAUTH_ERROR_URL", "http://localhost:3000/pc/oauth-error")
    monkeypatch.setenv(
        "GOOGLE_OAUTH_ALLOWED_REDIRECT_ORIGINS",
        "http://localhost:3000,http://localhost:8000",
    )
    monkeypatch.setenv("GOOGLE_OAUTH_SESSION_TTL_SECONDS", "900")
    monkeypatch.setenv("GOOGLE_OAUTH_HANDOFF_TTL_SECONDS", "60")
    monkeypatch.setenv("SIGNUP_PUBLIC_TENANT_ID", "_public")
    _clear_oauth_service_caches()
    yield
    _clear_oauth_service_caches()


@pytest.fixture
def db(env) -> Session:
    """Fresh SQLite DB with the canonical schema — no partial-registry green."""
    engine = create_engine("sqlite:///:memory:")
    # OAuth signup provisions feature flags and a private workspace. Importing
    # only the models named by this test made the fixture silently incomplete
    # whenever that production transaction gained another required table.
    register_all_models()
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False)
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def rsa_keypair():
    """Generate a fake RSA-2048 keypair. Public JWK is injected into
    the oauth_service JWKS cache so id_token signatures verify."""
    from app.auth import oauth_service

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    # Extract modulus + exponent → JWK.
    numbers = public_key.public_numbers()

    def _int_to_b64url(x: int) -> str:
        byte_len = (x.bit_length() + 7) // 8
        return base64.urlsafe_b64encode(x.to_bytes(byte_len, "big")).rstrip(b"=").decode("ascii")

    kid = "test-kid-1"
    public_jwk = {
        "kty": "RSA",
        "alg": "RS256",
        "use": "sig",
        "kid": kid,
        "n": _int_to_b64url(numbers.n),
        "e": _int_to_b64url(numbers.e),
    }

    # Prime the JWKS cache directly.
    oauth_service._jwks_cache["keys"] = {"keys": [public_jwk]}
    oauth_service._jwks_cache["fetched_at"] = 1_000_000_000_000.0  # never expire

    # Also serialise the private key for jose to sign with.
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")

    return {
        "kid": kid,
        "public_jwk": public_jwk,
        "private_pem": private_pem,
    }


def _sign_id_token(
    keypair: dict,
    *,
    sub: str = "google-user-123",
    email: str = "test@example.com",
    email_verified: bool = True,
    nonce: str = "test-nonce",
    aud: str | None = None,
    iss: str = "https://accounts.google.com",
    name: str = "Test User",
    picture: str = "https://example.com/avatar.jpg",
    exp_delta_seconds: int = 3600,
    iat_delta_seconds: int = 0,
) -> str:
    """Sign a fake id_token with the test private key."""
    if aud is None:
        aud = "test-client-id.apps.googleusercontent.com"
    now = int(datetime.now(UTC).timestamp()) + iat_delta_seconds
    payload = {
        "iss": iss,
        "aud": aud,
        "sub": sub,
        "email": email,
        "email_verified": email_verified,
        "name": name,
        "picture": picture,
        "nonce": nonce,
        "iat": now,
        "exp": now + exp_delta_seconds,
    }
    return jwt.encode(
        payload,
        keypair["private_pem"],
        algorithm="RS256",
        headers={"kid": keypair["kid"]},
    )


# ============================================================================
# Crypto primitives
# ============================================================================


def test_hkdf_derivation_deterministic(env):
    from app.auth import oauth_service

    k1 = oauth_service._derive_key(b"purpose-a")
    k2 = oauth_service._derive_key(b"purpose-a")
    assert k1 == k2  # deterministic
    assert len(k1) == 32


def test_hkdf_subkeys_independent(env):
    from app.auth import oauth_service

    state_key = oauth_service._get_state_signing_key()
    handoff_key = oauth_service._get_handoff_signing_key()
    fernet = oauth_service._get_fernet()
    # Independence: different keys.
    assert state_key != handoff_key
    # Fernet is derived separately (packaged into Fernet class).
    assert fernet is not None


def test_fernet_roundtrip(env):
    from app.auth import oauth_service

    payload = {"secret": "hello", "n": 42, "list": [1, 2, 3]}
    ct = oauth_service._encrypt_payload(payload)
    pt = oauth_service._decrypt_payload(ct)
    assert pt == payload


def test_state_sign_verify_roundtrip(env):
    from app.auth import oauth_service

    browser_bind = oauth_service._sha256_hex("cookie-plaintext-example")
    random_part = secrets.token_urlsafe(24)
    state = oauth_service._sign_state(random_part, browser_bind)
    # Verify does not raise.
    random_back, epoch = oauth_service._verify_state(state, browser_bind)
    assert random_back == random_part
    assert epoch > 0


def test_state_verify_rejects_forged_sig(env):
    from app.auth import oauth_service

    browser_bind = oauth_service._sha256_hex("cookie")
    state = oauth_service._sign_state("randomxxx", browser_bind)
    # Tamper with the signature.
    tampered = state[:-4] + "0000"
    with pytest.raises(oauth_service.OauthStateMismatchError):
        oauth_service._verify_state(tampered, browser_bind)


def test_state_verify_rejects_wrong_bind(env):
    from app.auth import oauth_service

    bind_a = oauth_service._sha256_hex("cookie-A")
    bind_b = oauth_service._sha256_hex("cookie-B")
    state = oauth_service._sign_state("randomxxx", bind_a)
    with pytest.raises(oauth_service.OauthBrowserBindMismatchError):
        oauth_service._verify_state(state, bind_b)


def test_pkce_code_verifier_length(env):
    from app.auth import oauth_service

    v = oauth_service._generate_code_verifier()
    # PKCE spec §4.1: 43-128 unreserved chars.
    assert 43 <= len(v) <= 128


def test_pkce_challenge_matches_verifier(env):
    from app.auth import oauth_service

    v = "test-verifier-fixed-string-for-determinism"
    c = oauth_service._code_challenge_s256(v)
    # Verify manually per RFC 7636 §4.2: base64url(sha256(verifier))
    expected = (
        base64.urlsafe_b64encode(hashlib.sha256(v.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    assert c == expected


# ============================================================================
# Config validation
# ============================================================================


def test_config_missing_master_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing OAUTH_MASTER_SIGNING_KEY → OauthConfigError on first use."""
    monkeypatch.delenv("OAUTH_MASTER_SIGNING_KEY", raising=False)
    _clear_oauth_service_caches()
    from app.auth import oauth_service

    with pytest.raises(oauth_service.OauthConfigError):
        oauth_service._get_master_key()


# ============================================================================
# Session flow — build_authorize_url
# ============================================================================


def test_build_authorize_url_creates_session(db: Session) -> None:
    """build_authorize_url inserts one session row + returns cookie
    plaintext + Google URL."""
    from app.auth import oauth_service

    google_url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="TestUA/1.0",
        accept_language="en-US",
        ip_address="10.0.0.1",
        request_id="req-1",
    )
    # Row present.
    row = db.query(OauthFlowState).one()
    assert row.state_kind == STATE_KIND_SESSION
    assert row.consumed_at is None
    assert row.expires_at > row.created_at
    # Browser bind matches SHA256 of cookie.
    assert row.browser_bind == oauth_service._sha256_hex(cookie)
    # URL points at Google.
    assert google_url.startswith(oauth_service.GOOGLE_AUTHORIZE_URL)


def test_build_authorize_url_encodes_all_params(db: Session) -> None:
    from app.auth import oauth_service

    google_url, _cookie = oauth_service.build_authorize_url(
        db,
        user_agent="TestUA/1.0",
        accept_language="en-US",
        ip_address="10.0.0.1",
        request_id="req-x",
    )
    # Required params must all be present.
    for param in (
        "client_id=test-client-id",
        "response_type=code",
        "scope=",
        "state=",
        "nonce=",
        "code_challenge=",
        "code_challenge_method=S256",
    ):
        assert param in google_url


# ============================================================================
# Callback flow — happy paths (link vs create)
# ============================================================================


def _prime_google_token_exchange(id_token: str):
    """Return a MagicMock httpx.Client suitable for patch target
    ``httpx.Client`` (context manager). The mock returns 200 + JSON
    ``{"id_token": id_token}`` on ``.post`` and ignores ``.get`` (we
    prime JWKS via the fixture)."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"id_token": id_token, "token_type": "Bearer"}
    mock_response.text = "OK"
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client.post.return_value = mock_response
    return mock_client


def test_callback_creates_new_user(db: Session, rsa_keypair: dict) -> None:
    """New Google user (no existing OauthAccount, no email match) →
    new User + new OauthAccount + handoff row."""
    from app.auth import oauth_service

    # Start a session.
    _google_url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="TestUA/1.0",
        accept_language="en-US",
        ip_address="10.0.0.1",
        request_id="req-1",
    )
    session_row = db.query(OauthFlowState).one()
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)

    # Build a valid id_token for this session's nonce.
    id_token = _sign_id_token(
        rsa_keypair,
        sub="new-google-sub-001",
        email="alice@example.com",
        nonce=payload["nonce"],
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        handoff_code = oauth_service.handle_callback(
            db,
            code="google-authz-code-abc",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="TestUA/1.0",
            accept_language="en-US",
            ip_address="10.0.0.1",
            request_id="req-1",
        )

    # New user created.
    user = db.query(User).filter(User.email == "alice@example.com").one()
    assert user.role == "viewer"
    assert user.active is True
    assert user.email_verified is True

    # OauthAccount linkage created.
    linkage = (
        db.query(OauthAccount)
        .filter(
            OauthAccount.provider == PROVIDER_GOOGLE,
            OauthAccount.provider_user_id == "new-google-sub-001",
        )
        .one()
    )
    assert linkage.user_id == user.id
    assert linkage.revoked is False

    # Handoff row created, browser-bound, ready to consume.
    handoff_row = (
        db.query(OauthFlowState).filter(OauthFlowState.state_kind == STATE_KIND_HANDOFF).one()
    )
    assert handoff_row.lookup_hash == oauth_service._sha256_hex(handoff_code)
    assert handoff_row.browser_bind == session_row.browser_bind
    assert handoff_row.consumed_at is None


def test_callback_reuses_existing_oauth_account(db: Session, rsa_keypair: dict) -> None:
    """Existing OauthAccount(provider='google', sub=X) → link, no new user."""
    from app.auth import oauth_service

    # Seed a pre-existing user + OauthAccount.
    now = datetime.now(UTC)
    user = User(
        id=str(uuid.uuid4()),
        org_id="_public",
        username="bob@example.com",
        hashed_password="$2b$12$dummy" + "x" * 50,  # bcrypt-shaped garbage
        role="viewer",
        active=True,
        email="bob@example.com",
        full_name="Bob Old",
        email_verified=True,
    )
    linkage = OauthAccount(
        id=str(uuid.uuid4()),
        user_id=user.id,
        org_id="_public",
        provider=PROVIDER_GOOGLE,
        provider_user_id="existing-google-sub-002",
        email_at_link="bob@example.com",
        display_name_at_link="Bob Old",
        linked_at=now,
        revoked=False,
    )
    db.add_all([user, linkage])
    db.commit()

    # Start session + callback.
    _url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        request_id="r",
    )
    session_row = (
        db.query(OauthFlowState).filter(OauthFlowState.state_kind == STATE_KIND_SESSION).one()
    )
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)

    id_token = _sign_id_token(
        rsa_keypair,
        sub="existing-google-sub-002",
        email="bob-changed@example.com",  # email changed at Google
        nonce=payload["nonce"],
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        oauth_service.handle_callback(
            db,
            code="c",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )

    # Still exactly ONE user, ONE linkage.
    assert db.query(User).count() == 1
    assert db.query(OauthAccount).count() == 1

    # last_verified_at bumped.
    fresh_link = db.query(OauthAccount).one()
    assert fresh_link.last_verified_at is not None


def test_callback_links_existing_email_user_permissive(db: Session, rsa_keypair: dict) -> None:
    """Q3.A1 permissive: existing User with email X, no OauthAccount →
    Google login with same email creates OauthAccount + logs in as X."""
    from app.auth import oauth_service

    # Seed a password-only user (no OauthAccount).
    user = User(
        id=str(uuid.uuid4()),
        org_id="_public",
        username="carol@example.com",
        hashed_password="$2b$12$dummy" + "x" * 50,
        role="viewer",
        active=True,
        email="carol@example.com",
        full_name="Carol Password",
        email_verified=True,
    )
    db.add(user)
    db.commit()
    original_user_id = user.id

    _url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        request_id="r",
    )
    session_row = (
        db.query(OauthFlowState).filter(OauthFlowState.state_kind == STATE_KIND_SESSION).one()
    )
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)

    id_token = _sign_id_token(
        rsa_keypair,
        sub="carol-google-sub",
        email="carol@example.com",
        nonce=payload["nonce"],
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        oauth_service.handle_callback(
            db,
            code="c",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )

    # Same user (no new user created).
    assert db.query(User).count() == 1
    users = db.query(User).all()
    assert users[0].id == original_user_id
    # OauthAccount now linked.
    linkage = db.query(OauthAccount).one()
    assert linkage.user_id == original_user_id


# ============================================================================
# Callback flow — rejection paths (six-layer defense)
# ============================================================================


def test_callback_rejects_missing_cookie(db: Session, rsa_keypair: dict) -> None:
    from app.auth import oauth_service

    with pytest.raises(oauth_service.OauthSessionMissingError):
        oauth_service.handle_callback(
            db,
            code="c",
            state="s",
            browser_session_cookie=None,  # no cookie
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )


def test_callback_rejects_wrong_cookie(db: Session, rsa_keypair: dict) -> None:
    from app.auth import oauth_service

    _url, real_cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        request_id="r",
    )
    # Present a DIFFERENT cookie value.
    forged_cookie = secrets.token_urlsafe(32)
    assert forged_cookie != real_cookie
    with pytest.raises(oauth_service.OauthSessionMissingError):
        # We expect either SessionMissing (lookup by wrong hash fails)
        # or BrowserBindMismatch (rarer race). Either is safe.
        oauth_service.handle_callback(
            db,
            code="c",
            state="s",
            browser_session_cookie=forged_cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )


def test_callback_rejects_email_not_verified(db: Session, rsa_keypair: dict) -> None:
    """Q4.a: Google says email_verified=false → hard reject."""
    from app.auth import oauth_service

    _url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        request_id="r",
    )
    session_row = db.query(OauthFlowState).one()
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)

    id_token = _sign_id_token(
        rsa_keypair,
        sub="unverified-sub",
        email="danger@example.com",
        email_verified=False,  # <-- the key
        nonce=payload["nonce"],
    )
    with (
        patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)),
        pytest.raises(oauth_service.OauthEmailNotVerifiedError),
    ):
        oauth_service.handle_callback(
            db,
            code="c",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )

    # No user created.
    assert db.query(User).count() == 0


def test_callback_rejects_id_token_bad_nonce(db: Session, rsa_keypair: dict) -> None:
    """Layer 3: id_token with mismatched nonce → reject (replay defense)."""
    from app.auth import oauth_service

    _url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        request_id="r",
    )
    session_row = db.query(OauthFlowState).one()
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)

    id_token = _sign_id_token(
        rsa_keypair,
        sub="replay-sub",
        email="replay@example.com",
        nonce="ATTACKER-CONTROLLED-NONCE",  # not the one we stored
    )
    with (
        patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)),
        pytest.raises(oauth_service.OauthIdTokenInvalidError),
    ):
        oauth_service.handle_callback(
            db,
            code="c",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )


# ============================================================================
# Handoff flow — consume_handoff
# ============================================================================


def test_consume_handoff_success(db: Session, rsa_keypair: dict) -> None:
    """Happy path: callback → complete round-trip returns valid tokens."""
    from app.auth import oauth_service

    _url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        request_id="r",
    )
    session_row = db.query(OauthFlowState).one()
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)

    id_token = _sign_id_token(
        rsa_keypair,
        sub="happy-sub",
        email="happy@example.com",
        nonce=payload["nonce"],
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        handoff_code = oauth_service.handle_callback(
            db,
            code="c",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )

    result = oauth_service.consume_handoff(
        db,
        handoff_code=handoff_code,
        browser_session_cookie=cookie,
        ip_address="1.1.1.1",
        user_agent="UA",
        request_id="r",
    )
    assert "access_token" in result
    assert "refresh_token" in result
    assert result["user"]["email"] == "happy@example.com"
    assert result["user"]["role"] == "viewer"

    # Row now marked consumed.
    handoff_row = (
        db.query(OauthFlowState).filter(OauthFlowState.state_kind == STATE_KIND_HANDOFF).one()
    )
    assert handoff_row.consumed_at is not None


def test_consume_handoff_double_consume_rejected(db: Session, rsa_keypair: dict) -> None:
    """Layer 5: second consume attempt → OauthHandoffConsumedError."""
    from app.auth import oauth_service

    _url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        request_id="r",
    )
    session_row = db.query(OauthFlowState).one()
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)

    id_token = _sign_id_token(
        rsa_keypair,
        sub="dup-sub",
        email="dup@example.com",
        nonce=payload["nonce"],
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        handoff_code = oauth_service.handle_callback(
            db,
            code="c",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )

    # First consume succeeds.
    oauth_service.consume_handoff(
        db,
        handoff_code=handoff_code,
        browser_session_cookie=cookie,
        ip_address="1.1.1.1",
        user_agent="UA",
        request_id="r",
    )
    # Second consume rejected.
    with pytest.raises(oauth_service.OauthHandoffConsumedError):
        oauth_service.consume_handoff(
            db,
            handoff_code=handoff_code,
            browser_session_cookie=cookie,
            ip_address="1.1.1.1",
            user_agent="UA",
            request_id="r",
        )


def test_consume_handoff_wrong_cookie_rejected(db: Session, rsa_keypair: dict) -> None:
    """Layer 1 + Layer 5: valid handoff but wrong browser cookie → reject."""
    from app.auth import oauth_service

    _url, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        request_id="r",
    )
    session_row = db.query(OauthFlowState).one()
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)

    id_token = _sign_id_token(
        rsa_keypair,
        sub="wrongcookie-sub",
        email="wc@example.com",
        nonce=payload["nonce"],
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        handoff_code = oauth_service.handle_callback(
            db,
            code="c",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
            request_id="r",
        )

    forged_cookie = secrets.token_urlsafe(32)
    with pytest.raises(oauth_service.OauthBrowserBindMismatchError):
        oauth_service.consume_handoff(
            db,
            handoff_code=handoff_code,
            browser_session_cookie=forged_cookie,
            ip_address="1.1.1.1",
            user_agent="UA",
            request_id="r",
        )


def test_native_handoff_reuses_google_session_and_is_pkce_bound(
    db: Session, rsa_keypair: dict
) -> None:
    """The native code shares the Google flow and the atomic one-use handoff."""
    from app.auth import oauth_service

    verifier = secrets.token_urlsafe(32)
    challenge = oauth_service._code_challenge_s256(verifier)
    native = {
        "code_challenge": challenge,
        "redirect_uri": "http://127.0.0.1:49152/callback",
        "state": secrets.token_urlsafe(24),
    }
    _, cookie = oauth_service.build_authorize_url(
        db, user_agent="UA", accept_language="en", ip_address="1.1.1.1", native_context=native
    )
    assert oauth_service.native_callback_context(db, cookie) == native
    session_row = db.query(OauthFlowState).one()
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)
    id_token = _sign_id_token(
        rsa_keypair, sub="native-sub", email="native@example.com", nonce=payload["nonce"]
    )
    with pytest.raises(oauth_service.OauthStateMismatchError):
        oauth_service.handle_callback(
            db,
            code="google-code",
            state="wrong-state",
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
        )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        handoff = oauth_service.handle_callback(
            db,
            code="google-code",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
        )
    assert isinstance(handoff, oauth_service.NativeHandoffRedirect)
    assert handoff.redirect_uri == native["redirect_uri"]
    assert handoff.state == native["state"]

    with pytest.raises(oauth_service.OauthBrowserBindMismatchError):
        oauth_service.consume_handoff(
            db,
            handoff_code=handoff.code,
            browser_session_cookie=cookie,
            ip_address="1.1.1.1",
            user_agent="UA",
        )


def test_native_wrong_verifier_cannot_redeem_code(db: Session, rsa_keypair: dict) -> None:
    from app.auth import oauth_service

    verifier = secrets.token_urlsafe(32)
    _, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        native_context={
            "code_challenge": oauth_service._code_challenge_s256(verifier),
            "redirect_uri": "http://127.0.0.1:49152/callback",
            "state": secrets.token_urlsafe(24),
        },
    )
    payload = oauth_service._decrypt_payload(db.query(OauthFlowState).one().payload_encrypted)
    id_token = _sign_id_token(
        rsa_keypair, sub="native-success", email="native2@example.com", nonce=payload["nonce"]
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        handoff = oauth_service.handle_callback(
            db,
            code="google-code",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
        )
    with pytest.raises(oauth_service.OauthBrowserBindMismatchError):
        oauth_service.consume_handoff(
            db,
            handoff_code=handoff.code,
            browser_session_cookie=None,
            code_verifier=secrets.token_urlsafe(32),
            ip_address="1.1.1.1",
            user_agent="UA",
        )
    with pytest.raises(oauth_service.OauthHandoffConsumedError):
        oauth_service.consume_handoff(
            db,
            handoff_code=handoff.code,
            browser_session_cookie=None,
            code_verifier=verifier,
            ip_address="1.1.1.1",
            user_agent="UA",
        )


def test_native_routes_deliver_and_refresh_inference_token(
    db: Session, rsa_keypair: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from http.cookies import SimpleCookie
    from urllib.parse import parse_qs, urlsplit

    from app.auth import oauth_routes, oauth_service, routes, sessions, tokens
    from app.db.oauth_flow_state_models import STATE_KIND_SESSION
    from app.office.models import WorkspaceMembershipRecord
    from fastapi import HTTPException
    from starlette.requests import Request

    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    monkeypatch.setattr(oauth_routes, "SessionLocal", lambda: db)
    monkeypatch.setattr(routes, "SessionLocal", lambda: db)
    request = Request({"type": "http", "headers": [], "client": ("127.0.0.1", 12345)})
    verifier = secrets.token_urlsafe(32)
    state = secrets.token_urlsafe(24)
    response = asyncio.run(
        oauth_routes.native_authorize(
            request,
            code_challenge=oauth_service._code_challenge_s256(verifier),
            code_challenge_method="S256",
            redirect_uri="http://127.0.0.1:49152/callback",
            state=state,
        )
    )
    assert response.status_code == 302
    cookie = SimpleCookie()
    cookie.load(response.headers["set-cookie"])
    browser_cookie = cookie["yt_oauth_session"].value
    session_row = (
        db.query(OauthFlowState).filter(OauthFlowState.state_kind == STATE_KIND_SESSION).one()
    )
    payload = oauth_service._decrypt_payload(session_row.payload_encrypted)
    id_token = _sign_id_token(
        rsa_keypair, sub="native-route", email="native-route@example.com", nonce=payload["nonce"]
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        callback = asyncio.run(
            oauth_routes.google_callback(
                request,
                code="google-code",
                state=payload["state"],
                yt_oauth_session=browser_cookie,
            )
        )
    callback_url = urlsplit(callback.headers["location"])
    assert callback_url.netloc == "127.0.0.1:49152"
    query = parse_qs(callback_url.query)
    assert query["state"] == [state]
    result = asyncio.run(
        oauth_routes.native_token(
            oauth_routes.NativeTokenRequest(code=query["code"][0], code_verifier=verifier), request
        )
    )
    with pytest.raises(HTTPException) as replay:
        asyncio.run(
            oauth_routes.native_token(
                oauth_routes.NativeTokenRequest(code=query["code"][0], code_verifier=verifier),
                request,
            )
        )
    assert replay.value.status_code == 400
    assert result["workspace_id"]
    assert result["inference_access_token"] != result["access_token"]
    claims = tokens.decode_inference_access_token(result["inference_access_token"])
    assert claims["workspace_id"] == result["workspace_id"]
    assert claims["scope"] == "inference:invoke"
    assert sessions.verify(db, result["refresh_token"]) is not None
    from app.db.user_models import AuthAuditLog

    for row in db.query(AuthAuditLog).all():
        assert result["refresh_token"] not in row.payload
        assert result["inference_access_token"] not in row.payload

    rotated = asyncio.run(
        oauth_routes.native_refresh(
            oauth_routes.NativeRefreshRequest(
                refresh_token=result["refresh_token"], provider="google"
            ),
            request,
        )
    )
    assert rotated["inference_access_token"] != result["inference_access_token"]
    assert sessions.verify(db, result["refresh_token"]) is None
    assert sessions.verify(db, rotated["refresh_token"]) is not None

    membership = (
        db.query(WorkspaceMembershipRecord)
        .filter(WorkspaceMembershipRecord.workspace_id == result["workspace_id"])
        .one()
    )
    membership.state = "revoked"
    membership.revoked_at = datetime.now(UTC)
    membership.revoked_by_user_id = membership.user_id
    db.commit()
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            oauth_routes.native_refresh(
                oauth_routes.NativeRefreshRequest(refresh_token=rotated["refresh_token"]), request
            )
        )
    assert error.value.status_code == 403
    assert sessions.verify(db, rotated["refresh_token"]) is not None

    membership.state = "active"
    membership.revoked_at = None
    membership.revoked_by_user_id = None
    db.commit()
    active_session = sessions.verify(db, rotated["refresh_token"])
    sessions.revoke(db, active_session)
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            oauth_routes.native_refresh(
                oauth_routes.NativeRefreshRequest(refresh_token=rotated["refresh_token"]), request
            )
        )
    assert error.value.status_code == 401


def test_native_handoff_expiry_rejected(
    db: Session, rsa_keypair: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import timedelta

    from app.auth import oauth_service

    verifier = secrets.token_urlsafe(32)
    _, cookie = oauth_service.build_authorize_url(
        db,
        user_agent="UA",
        accept_language="en",
        ip_address="1.1.1.1",
        native_context={
            "code_challenge": oauth_service._code_challenge_s256(verifier),
            "redirect_uri": "http://127.0.0.1:49152/callback",
            "state": secrets.token_urlsafe(24),
        },
    )
    payload = oauth_service._decrypt_payload(db.query(OauthFlowState).one().payload_encrypted)
    id_token = _sign_id_token(
        rsa_keypair, sub="native-expiry", email="native-expiry@example.com", nonce=payload["nonce"]
    )
    with patch("httpx.Client", return_value=_prime_google_token_exchange(id_token)):
        handoff = oauth_service.handle_callback(
            db,
            code="google-code",
            state=payload["state"],
            browser_session_cookie=cookie,
            user_agent="UA",
            accept_language="en",
            ip_address="1.1.1.1",
        )
    monkeypatch.setattr(oauth_service, "_now", lambda: datetime.now(UTC) + timedelta(minutes=2))
    with pytest.raises(oauth_service.OauthHandoffConsumedError):
        oauth_service.consume_handoff(
            db,
            handoff_code=handoff.code,
            browser_session_cookie=None,
            code_verifier=verifier,
            ip_address="1.1.1.1",
            user_agent="UA",
        )


@pytest.mark.parametrize(
    "redirect_uri",
    [
        "https://evil.example/callback",
        "http://localhost:49152/callback",
        "http://127.0.0.1:49152/other",
    ],
)
def test_native_authorize_rejects_wrong_redirect(redirect_uri: str) -> None:
    import asyncio

    from app.auth import oauth_routes
    from fastapi import HTTPException
    from starlette.requests import Request

    request = Request({"type": "http", "headers": [], "client": ("127.0.0.1", 12345)})
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            oauth_routes.native_authorize(
                request,
                code_challenge="A" * 43,
                code_challenge_method="S256",
                redirect_uri=redirect_uri,
                state="B" * 32,
            )
        )
    assert error.value.status_code == 400


def test_native_wire_routes_registered() -> None:
    from app.auth.oauth_routes import native_router
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(native_router)
    client = TestClient(app)
    response = client.get(
        "/auth/native/authorize",
        params={
            "code_challenge": "A" * 43,
            "code_challenge_method": "S256",
            "redirect_uri": "https://evil.example/callback",
            "state": "B" * 32,
        },
    )
    assert response.status_code == 400
    assert client.post("/auth/native/token", json={"code": "short"}).status_code == 422
    assert client.post("/auth/native/refresh", json={}).status_code == 422
    assert (
        client.post(
            "/auth/native/refresh",
            json={"refresh_token": "unused", "workspace_id": "attacker-workspace"},
        ).status_code
        == 422
    )
