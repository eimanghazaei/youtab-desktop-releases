"""Phase 5.D — symmetric crypto + RFC 6238 TOTP primitives.

Two responsibilities, kept in one tight module:

1. **Fernet encryption** for TOTP secrets at rest.
   Key comes from the ``MFA_ENCRYPTION_KEY`` env var (32-byte
   urlsafe-b64). If unset, the gateway boots BUT MFA enrolment refuses
   with a clear ``mfa_misconfigured`` error — operators are forced to
   set the key intentionally (Operating Principle 2: security as
   architecture).

2. **RFC 6238 TOTP** computation. Hand-rolled (no third-party dep)
   because the algorithm is ~20 lines of Python and we want the
   crypto path readable. SHA-1 + 30-second step + 6 digits (the
   standard Google Authenticator / 1Password / Authy / Bitwarden
   defaults).

The provisioning URI follows the de-facto otpauth:// format that
every TOTP authenticator understands.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import struct
import time
import urllib.parse

from cryptography.fernet import Fernet, InvalidToken


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MfaCryptoConfigError(RuntimeError):
    """Operator-side misconfiguration."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


# ---------------------------------------------------------------------------
# Fernet key management
# ---------------------------------------------------------------------------


def _fernet() -> Fernet:
    key = os.getenv("MFA_ENCRYPTION_KEY")
    if not key:
        raise MfaCryptoConfigError(
            "mfa_misconfigured",
            "MFA_ENCRYPTION_KEY env var not set. Generate one with "
            "`python3 -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'` "
            "and add it to .env. NEVER rotate without re-encrypting existing secrets.",
        )
    try:
        return Fernet(key.encode() if isinstance(key, str) else key)
    except (ValueError, TypeError) as exc:
        raise MfaCryptoConfigError(
            "mfa_key_invalid",
            f"MFA_ENCRYPTION_KEY is not a valid 32-byte urlsafe-b64 Fernet key: {exc}",
        ) from exc


def encrypt_secret(plaintext_b32: str) -> str:
    """Encrypt the base32-encoded TOTP secret. Returns urlsafe-b64 token."""
    return _fernet().encrypt(plaintext_b32.encode("ascii")).decode("ascii")


def decrypt_secret(token: str) -> str:
    """Reverse of :func:`encrypt_secret`. Raises on tamper/corruption."""
    try:
        return _fernet().decrypt(token.encode("ascii")).decode("ascii")
    except InvalidToken as exc:
        raise MfaCryptoConfigError(
            "mfa_secret_decrypt_failed",
            "TOTP secret could not be decrypted — key may have changed.",
        ) from exc


# ---------------------------------------------------------------------------
# TOTP — RFC 6238
# ---------------------------------------------------------------------------


def generate_secret_b32(num_bytes: int = 20) -> str:
    """Cryptographically random TOTP secret, base32-encoded (no padding).

    20 bytes / 160 bits is the RFC 6238 minimum and the size every
    authenticator app expects. Returning base32 because that's what
    otpauth:// URIs require.
    """
    raw = os.urandom(num_bytes)
    return base64.b32encode(raw).decode("ascii").rstrip("=")


def _hotp(secret_b32: str, counter: int, digits: int = 6) -> str:
    """RFC 4226 HOTP — used as the inner primitive of TOTP."""
    # Pad base32 to multiple of 8 chars (some authenticators omit padding).
    padded = secret_b32 + "=" * ((-len(secret_b32)) % 8)
    key = base64.b32decode(padded, casefold=True)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = (
        ((digest[offset] & 0x7F) << 24)
        | ((digest[offset + 1] & 0xFF) << 16)
        | ((digest[offset + 2] & 0xFF) << 8)
        | (digest[offset + 3] & 0xFF)
    ) % (10 ** digits)
    return str(code_int).zfill(digits)


def now_totp(secret_b32: str, digits: int = 6, step: int = 30) -> str:
    """Current TOTP code. Useful for ad-hoc testing only — production
    paths should always *verify* against a submitted code via
    :func:`verify_totp`."""
    counter = int(time.time()) // step
    return _hotp(secret_b32, counter, digits)


def verify_totp(
    secret_b32: str,
    submitted: str,
    *,
    window: int = 1,
    digits: int = 6,
    step: int = 30,
) -> bool:
    """Verify a submitted code in constant time.

    ``window`` is the number of TIME STEPS on either side of "now" to
    accept (default 1 = ±30s — accounts for normal clock drift).
    Increase to 2 in dev if you're seeing drift, never beyond 4 in
    production.
    """
    if not submitted or not submitted.strip().isdigit():
        return False
    submitted = submitted.strip().zfill(digits)
    if len(submitted) != digits:
        return False
    current_counter = int(time.time()) // step
    for delta in range(-window, window + 1):
        candidate = _hotp(secret_b32, current_counter + delta, digits)
        if hmac.compare_digest(candidate, submitted):
            return True
    return False


# ---------------------------------------------------------------------------
# Provisioning URI (otpauth://) — what QR codes encode.
# ---------------------------------------------------------------------------


def provisioning_uri(
    *,
    secret_b32: str,
    account_label: str,
    issuer: str = "Youtab",
    digits: int = 6,
    period: int = 30,
    algorithm: str = "SHA1",
) -> str:
    """Build the otpauth:// URI a TOTP app reads from a QR code."""
    label = urllib.parse.quote(f"{issuer}:{account_label}")
    params = {
        "secret": secret_b32,
        "issuer": issuer,
        "algorithm": algorithm,
        "digits": str(digits),
        "period": str(period),
    }
    qs = "&".join(f"{k}={urllib.parse.quote(str(v))}" for k, v in params.items())
    return f"otpauth://totp/{label}?{qs}"


__all__ = [
    "MfaCryptoConfigError",
    "encrypt_secret",
    "decrypt_secret",
    "generate_secret_b32",
    "now_totp",
    "verify_totp",
    "provisioning_uri",
]
