"""Password hashing + policy (Phase 5.0).

Production password handling per OWASP A07 (Identification and
Authentication Failures):

- bcrypt cost factor 12 (industry standard; ~250 ms hash on modern CPU).
- ``hash_password`` returns the bcrypt string (includes salt).
- ``verify_password`` is constant-time.
- ``validate_policy`` enforces the platform-wide complexity rules.

The policy is intentionally enforceable at the API boundary so callers
get a clear 400 with the broken rule, rather than silently rehashing a
weak password. Operators who run an SSO-fronted deployment can set
``DISABLE_PASSWORD_POLICY=true`` to skip — but the bcrypt floor still
applies.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from passlib.context import CryptContext

# Cost factor: 12 rounds. Doubling = ~2x slower per attempt. 12 is the
# current OWASP recommendation that balances brute-force resistance with
# login latency for genuine users.
_BCRYPT_ROUNDS = int(os.getenv("BCRYPT_ROUNDS", "12"))

_pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
    bcrypt__rounds=_BCRYPT_ROUNDS,
)


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def hash_password(password: str) -> str:
    """Return a bcrypt-hashed password (includes salt + cost in the string)."""
    return _pwd_context.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    """Constant-time bcrypt verification. Returns ``False`` on any error."""
    if not password or not hashed:
        return False
    try:
        return _pwd_context.verify(password, hashed)
    except Exception:  # noqa: BLE001 — never leak the cause to the caller
        return False


def needs_rehash(hashed: str) -> bool:
    """True if the cost factor in ``hashed`` is below our current floor.

    Lets us transparently upgrade old hashes on successful login.
    """
    try:
        return _pwd_context.needs_update(hashed)
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


# Minimum length per OWASP ASVS L1+: 12 chars. Operators can override
# upward but not below 12 — anything shorter is rejected as a guardrail.
MIN_LENGTH = max(12, int(os.getenv("PASSWORD_MIN_LENGTH", "12")))
MAX_LENGTH = 128  # bcrypt's truncation at 72 bytes — cap to keep behaviour predictable.

REQUIRE_LOWER = os.getenv("PASSWORD_REQUIRE_LOWER", "true").lower() != "false"
REQUIRE_UPPER = os.getenv("PASSWORD_REQUIRE_UPPER", "true").lower() != "false"
REQUIRE_DIGIT = os.getenv("PASSWORD_REQUIRE_DIGIT", "true").lower() != "false"
REQUIRE_SYMBOL = os.getenv("PASSWORD_REQUIRE_SYMBOL", "true").lower() != "false"

_DISABLE_POLICY = os.getenv("DISABLE_PASSWORD_POLICY", "").lower() in {"1", "true", "yes"}


@dataclass(frozen=True, slots=True)
class PolicyViolation:
    code: str
    message: str


def validate_policy(password: str) -> list[PolicyViolation]:
    """Return a list of policy violations (empty list = valid).

    Each violation has a stable machine-readable ``code`` so the UI can
    localise + group; ``message`` is the English default.
    """
    if _DISABLE_POLICY:
        return []

    violations: list[PolicyViolation] = []
    if not password:
        return [PolicyViolation("empty", "Password is required.")]

    if len(password) < MIN_LENGTH:
        violations.append(
            PolicyViolation(
                "too_short", f"Password must be at least {MIN_LENGTH} characters."
            )
        )
    if len(password) > MAX_LENGTH:
        violations.append(
            PolicyViolation(
                "too_long", f"Password cannot exceed {MAX_LENGTH} characters."
            )
        )
    if REQUIRE_LOWER and not re.search(r"[a-z]", password):
        violations.append(
            PolicyViolation(
                "missing_lowercase", "Password must include a lowercase letter."
            )
        )
    if REQUIRE_UPPER and not re.search(r"[A-Z]", password):
        violations.append(
            PolicyViolation(
                "missing_uppercase", "Password must include an uppercase letter."
            )
        )
    if REQUIRE_DIGIT and not re.search(r"\d", password):
        violations.append(
            PolicyViolation(
                "missing_digit", "Password must include a digit."
            )
        )
    if REQUIRE_SYMBOL and not re.search(r"[^A-Za-z0-9]", password):
        violations.append(
            PolicyViolation(
                "missing_symbol", "Password must include a symbol."
            )
        )

    # Block the obvious common values that show up in every leaked-credential
    # corpus. This is a guardrail, not a real check — for production we'll
    # add a HIBP-style breach-check in 5.0.1.
    lc = password.lower().strip()
    if lc in {
        "password", "password1", "password123", "admin", "admin123",
        "qwerty", "qwerty123", "letmein", "welcome", "changeme",
    }:
        violations.append(
            PolicyViolation("common_password", "Password is in the common-password list.")
        )

    return violations


def policy_summary() -> dict:
    """Return the active policy as a dict so the UI can render the rules."""
    return {
        "min_length": MIN_LENGTH,
        "max_length": MAX_LENGTH,
        "require_lower": REQUIRE_LOWER,
        "require_upper": REQUIRE_UPPER,
        "require_digit": REQUIRE_DIGIT,
        "require_symbol": REQUIRE_SYMBOL,
        "policy_disabled": _DISABLE_POLICY,
    }
