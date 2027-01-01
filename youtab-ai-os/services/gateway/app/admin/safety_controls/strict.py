"""Phase 5.F.1 — strict-mode read helper.

Single consumption point for the ``production_safety_strict`` flag
across the codebase. Every enforcement site (preferences,
policy_resolver, mfa_service, password_reset_service,
verification.router) reads the flag via this function — no other
path consults the column.

Design rationale (locked in `docs/progress/PHASE_05_F_1_DESIGN.md`):

* **No caching.** A super_admin flipping the flag via
  ``PATCH /v1/admin/tenants/{org_id}/safety-controls`` must take
  effect on the very next request. The voice_preferences table is
  small (~1 row per tenant); the per-call cost is negligible.

* **Safe defaults.** Missing ``org_id``, missing tenant row, or any
  exception → returns False. We never fail-closed on a transient
  DB hiccup; the enforcement layer is defence in depth, not the
  only line of defence (existing 4.7 call-time coercion remains).

* **Single function, narrow surface.** Callers receive a bool;
  they never see the underlying VoicePreference row or any ORM
  type. This isolates the enforcement sites from schema drift.
"""
from __future__ import annotations

import logging

from app.voice.preferences import resolve_preference
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


def is_org_strict(db: Session, org_id: str | None) -> bool:
    """Return True iff the tenant has ``production_safety_strict=True``
    on its tenant-scope voice_preferences row.

    Args:
        db: Active SQLAlchemy session.
        org_id: Tenant identifier. None / empty string returns False.

    Returns:
        bool: True iff strict mode is on for this tenant.

    Notes:
        - One DB lookup via ``resolve_preference(user_id=None)``.
        - Never raises. Any exception (transient DB error, schema
          drift, etc.) is logged at WARNING and the function returns
          False (safe default: the existing 4.7 call-time coercion
          still applies; the 5.F.1 enforcement layer is additive).
        - Backwards-compatible: callers reading False experience the
          pre-5.F.1 behaviour exactly.
    """
    if not org_id:
        return False
    try:
        resolved = resolve_preference(db=db, tenant_id=org_id, user_id=None)
    except Exception as exc:
        log.warning(
            "is_org_strict: resolve_preference failed for org_id=%s: %s",
            org_id, exc,
        )
        return False
    return bool(resolved.production_safety_strict)
