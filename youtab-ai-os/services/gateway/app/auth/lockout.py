"""Failed-login lockout (OWASP A07).

State machine
-------------
- On a failed login, increment ``failed_login_count`` and stamp
  ``last_failed_login_at``. If the count crosses ``MAX_FAILED_ATTEMPTS``,
  set ``locked=True`` + ``locked_at=now`` + ``locked_reason='too_many_failed_logins'``.
- A locked account stays locked until either the lockout window passes
  (``LOCKOUT_DURATION_SECONDS``) or an admin clears it. ``is_currently_locked``
  is the single source of truth.
- On a successful login, reset the counter and clear lockout.

Operators tune via env:
- ``AUTH_MAX_FAILED_ATTEMPTS`` (default 5)
- ``AUTH_LOCKOUT_DURATION_SECONDS`` (default 900 = 15 min)
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.db.user_models import User

MAX_FAILED_ATTEMPTS = int(os.getenv("AUTH_MAX_FAILED_ATTEMPTS", "5"))
LOCKOUT_DURATION_SECONDS = int(os.getenv("AUTH_LOCKOUT_DURATION_SECONDS", "900"))


def is_currently_locked(user: User) -> bool:
    """True if the user is in an active lockout window.

    Auto-expires the lockout flag if the window has passed (without
    persisting — caller passes the user into ``register_success`` /
    ``register_failure`` which writes any state changes).
    """
    if not user.locked:
        return False
    if user.locked_at is None:
        return True  # locked with no timestamp — admin lock, no auto-expire
    if user.locked_reason and user.locked_reason != "too_many_failed_logins":
        # Admin or compromise-suspected locks don't auto-expire.
        return True
    expires_at = user.locked_at + timedelta(seconds=LOCKOUT_DURATION_SECONDS)
    return datetime.now(timezone.utc) < expires_at


def register_failure(db: Session, user: User) -> bool:
    """Bump failure counter; lock the account if threshold reached.

    Returns ``True`` if this failure tipped the account into lockout.
    The session is NOT committed — caller batches with the audit row.
    """
    user.failed_login_count = (user.failed_login_count or 0) + 1
    user.last_failed_login_at = datetime.now(timezone.utc)
    if user.failed_login_count >= MAX_FAILED_ATTEMPTS and not user.locked:
        user.locked = True
        user.locked_at = datetime.now(timezone.utc)
        user.locked_reason = "too_many_failed_logins"
        return True
    return False


def register_success(db: Session, user: User) -> None:
    """Clear lockout state after a verified credential check."""
    user.failed_login_count = 0
    user.last_failed_login_at = None
    if user.locked and user.locked_reason == "too_many_failed_logins":
        user.locked = False
        user.locked_at = None
        user.locked_reason = None


def admin_unlock(user: User) -> None:
    """Used by tenant-admin endpoint to clear any lockout state."""
    user.locked = False
    user.locked_at = None
    user.locked_reason = None
    user.failed_login_count = 0
    user.last_failed_login_at = None
