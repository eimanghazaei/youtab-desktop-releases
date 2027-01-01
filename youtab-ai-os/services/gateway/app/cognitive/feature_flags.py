"""Per-tenant cognitive feature flag reader.

13 flag names total (see :data:`app.cognitive.flags_registry.KNOWN_FLAG_NAMES`).
All flags default to ``false``. The PATCH endpoint that flips a flag
(Phase 6.0.8) enforces super_admin + step-up + SELECT FOR UPDATE + audit.

Caching: per-tenant 30-second in-process cache. The PATCH endpoint
calls :func:`invalidate_cache` on the affected tenant after a successful
flip. Phase 8 may move the cache to Redis for multi-instance deploys.

Startup safety: :func:`emit_startup_warning_if_any_flag_enabled` is
called from the gateway startup hook in ``APP_ENV=production`` and logs
a WARNING line listing every (tenant, flag) pair that has been flipped
to true. This is a sanity check for accidental Phase B enablement.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.cognitive.flags_registry import KNOWN_FLAG_NAMES
from app.cognitive.protocols.errors import CognitiveError


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions.
# ---------------------------------------------------------------------------


class UnknownCognitiveFlag(CognitiveError):
    """Raised when a caller asks about a flag not in :data:`KNOWN_FLAG_NAMES`.

    Maps to HTTP 404. The PATCH endpoint also maps this to 404 with
    ``error_code="cognitive_flag_name_unknown"`` per design doc §7.
    """

    error_code: str = "cognitive_flag_name_unknown"
    http_status: int | None = 404

    def __init__(self, flag_name: str) -> None:
        super().__init__(f"unknown cognitive flag: {flag_name!r}")
        self.flag_name = flag_name


# ---------------------------------------------------------------------------
# Cache.
# ---------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    """In-process cache entry. 30-second TTL by default."""

    flags: dict[str, bool]
    expires_at: float


_CACHE: dict[str, _CacheEntry] = {}
_CACHE_TTL_SECONDS: float = 30.0


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------


def is_flag_enabled(
    tenant_id: str,
    flag_name: str,
    *,
    db: Session | None = None,
) -> bool:
    """Return ``True`` iff the flag is set for the tenant.

    Raises :class:`UnknownCognitiveFlag` if ``flag_name`` is not a known
    flag — the substrate refuses to silently report ``False`` for typos.
    Unset flags for known names return ``False`` (the default).

    The optional ``db`` parameter accepts an existing session for callers
    inside a transaction. If omitted, a short-lived session is created
    and closed by this function.
    """
    if flag_name not in KNOWN_FLAG_NAMES:
        raise UnknownCognitiveFlag(flag_name)
    flags = all_flags_for(tenant_id, db=db)
    return flags.get(flag_name, False)


def all_flags_for(tenant_id: str, *, db: Session | None = None) -> dict[str, bool]:
    """Return the full flag map for the tenant. All 13 flags present.

    Cached per-tenant for 30 seconds in-process. PATCH endpoints
    invalidate via :func:`invalidate_cache`.
    """
    now = time.monotonic()
    cached = _CACHE.get(tenant_id)
    if cached is not None and cached.expires_at > now:
        return dict(cached.flags)

    flags: dict[str, bool] = {name: False for name in KNOWN_FLAG_NAMES}

    owns_db = False
    if db is None:
        from app.db.database import SessionLocal

        db = SessionLocal()
        owns_db = True

    try:
        from app.db.cognitive_models import CognitiveLayerFlag

        rows = db.query(CognitiveLayerFlag).filter(CognitiveLayerFlag.tenant_id == tenant_id).all()
        for row in rows:
            if row.flag_name in flags:
                flags[row.flag_name] = bool(row.enabled)
    finally:
        if owns_db:
            db.close()

    _CACHE[tenant_id] = _CacheEntry(
        flags=dict(flags),
        expires_at=now + _CACHE_TTL_SECONDS,
    )
    return flags


def invalidate_cache(tenant_id: str | None = None) -> None:
    """Drop the cached flag map. Called by the PATCH endpoint after a flip.

    ``tenant_id=None`` clears the entire cache (useful in tests).
    """
    if tenant_id is None:
        _CACHE.clear()
    else:
        _CACHE.pop(tenant_id, None)


def seed_flag_for_tenant(
    db: Session,
    *,
    tenant_id: str,
    flag_name: str,
    enabled: bool = True,
    updated_by_user_id: str | None = None,
) -> bool:
    """Idempotently set a flag for a tenant at account-creation time.

    Used by the signup paths so a brand-new personal tenant starts with the
    flags the product promises it (e.g. ``youtab_chat_enabled``) instead of
    inheriting the fail-closed default. Deliberately different from the PATCH
    endpoint: that one is an explicit, audited, step-up-protected operator
    action; this one is a deterministic bootstrap for a tenant that has just
    been created and has no operator to flip anything.

    * Atomic and idempotent — a single ``INSERT ... ON CONFLICT DO NOTHING``.
      Concurrent seed attempts resolve without an integrity error, and an
      existing flag row (operator-set on or off) is never overwritten, so an
      explicit off cannot be silently flipped back on.
    * Raises :class:`UnknownCognitiveFlag` for an unknown name, mirroring
      :func:`is_flag_enabled`, so a typo here fails loudly at signup instead of
      writing a row the CHECK constraint would have rejected anyway.
    * Returns ``True`` when it inserted a row, ``False`` when one was already
      present — callers that need to audit "who first enabled this" can tell
      the difference.

    The caller owns the session and commits; this only stages the INSERT so it
    can live inside the signup's existing transaction.
    """
    if flag_name not in KNOWN_FLAG_NAMES:
        raise UnknownCognitiveFlag(flag_name)

    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from app.db.cognitive_models import CognitiveLayerFlag

    stmt = (
        pg_insert(CognitiveLayerFlag)
        .values(
            tenant_id=tenant_id,
            flag_name=flag_name,
            enabled=bool(enabled),
            updated_by_user_id=updated_by_user_id,
        )
        .on_conflict_do_nothing(
            constraint="pk_cognitive_layer_flags",
        )
    )
    result = db.execute(stmt)
    return bool(getattr(result, "rowcount", 0))


def emit_startup_warning_if_any_flag_enabled(*, db: Session | None = None) -> None:
    """Log a WARNING listing every ``(tenant, flag)`` pair set to true.

    Only fires when ``APP_ENV=production``. Intended to be called from
    the gateway startup hook in ``main.py``. Has no effect (silent) in
    non-production environments to avoid noisy local-dev logs.
    """
    if (os.environ.get("APP_ENV") or "").strip().lower() != "production":
        return

    owns_db = False
    if db is None:
        from app.db.database import SessionLocal

        db = SessionLocal()
        owns_db = True

    try:
        from app.db.cognitive_models import CognitiveLayerFlag

        rows = db.query(CognitiveLayerFlag).filter(CognitiveLayerFlag.enabled.is_(True)).all()
        if rows:
            summary = ", ".join(f"{r.tenant_id}/{r.flag_name}" for r in rows)
            log.warning(
                "production startup: cognitive feature flags ENABLED: %s",
                summary,
            )
    except Exception as exc:  # pragma: no cover — best-effort startup check
        log.warning("cognitive feature-flag startup check failed: %s", exc)
    finally:
        if owns_db:
            db.close()


__all__ = [
    "UnknownCognitiveFlag",
    "all_flags_for",
    "emit_startup_warning_if_any_flag_enabled",
    "invalidate_cache",
    "is_flag_enabled",
]
