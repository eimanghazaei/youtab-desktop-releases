"""Auth audit logger (Phase 5.0).

Every authentication / authorisation event lands in
``auth_audit_log`` with the *full* request context (IP, user agent,
request-id, actor user id when applicable, machine-readable payload).
This is the OWASP A09 logging surface.

Design notes
------------
- Writes never fail the request. If the DB is unavailable we log a
  warning to the application log but the auth flow proceeds — the
  alternative (refuse to log in because audit DB is down) is worse.
- Payloads are JSON-encoded strings, not native JSON columns, so the
  table is portable across Postgres and SQLite (used in CI).
- ``actor_user_id`` distinguishes "admin Alice deactivated Bob" from
  "Bob deactivated himself" — both produce a ``user_deactivated`` event,
  ``actor_user_id`` is what tells them apart.
"""

from __future__ import annotations

import json
import logging
from contextlib import suppress
from typing import Any

from app.db.user_models import AuthAuditLog
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


def record(
    db: Session,
    *,
    kind: str,
    org_id: str,
    user_id: str | None = None,
    actor_user_id: str | None = None,
    payload: dict[str, Any] | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
    request_id: str | None = None,
    commit: bool = True,
    strict: bool = False,
) -> None:
    """Append a single auth event to the audit log.

    Caller controls ``commit`` so we can batch the audit row with the
    enclosing transaction (e.g. login_success + last_login_at update
    flushed together).
    """
    try:
        row = AuthAuditLog(
            org_id=org_id,
            user_id=user_id,
            kind=kind,
            payload=json.dumps(payload) if payload is not None else None,
            ip_address=(ip_address or "")[:255] or None,
            user_agent=(user_agent or "")[:512] or None,
            request_id=request_id,
            actor_user_id=actor_user_id,
        )
        db.add(row)
        if commit:
            db.commit()
    except Exception as exc:
        log.warning("auth audit write failed kind=%s: %s", kind, exc)
        with suppress(Exception):
            db.rollback()
        # Financial and other governed mutations may require the audit row to
        # be part of the same success condition as the state change. Those
        # callers opt in; authentication telemetry keeps its historical
        # best-effort behaviour by default.
        if strict:
            raise
