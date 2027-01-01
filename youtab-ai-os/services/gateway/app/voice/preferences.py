"""Service layer for ``voice_preferences``.

Two simple operations: ``get_preference(tenant_id, user_id)`` and
``set_preference(...)``. The lookup falls back from user-scope →
tenant-scope → in-code default.

The integration points with the call-placement path are
``recording_allowed_for(tenant_id, user_id) -> bool`` (Phase 3.4) and
``consent_mode_for(tenant_id, user_id) -> str`` (Phase 4.5).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy.orm import Session

from app.db.voice_preferences_models import VoicePreference


class StrictModeViolation(ValueError):
    """Phase 5.F.1 — raised when an operation forbidden in strict mode
    is attempted (e.g. saving ``consent_mode=bypass`` on a tenant where
    ``production_safety_strict=True``).

    The route layer maps this to HTTP 403 with
    ``code='forbidden_strict_mode'``. The blocked action is recorded
    in ``auth_audit_log`` with
    ``kind='safety_strict_enforcement_block'``.
    """


# Phase 5.F.1 — consent modes that are forbidden under strict mode.
# Strict tenants MUST keep consent prompts on for every call.
STRICT_FORBIDDEN_CONSENT_MODES: frozenset[str] = frozenset({"bypass", "disabled"})


# Platform-wide defaults: recording ENABLED but always gated by per-call
# consent; consent mode is the conservative 'prompt'. Operators flip these
# per tenant.
DEFAULT_RECORD_CALLS_ENABLED = True
DEFAULT_CONSENT_MODE: "ConsentMode" = "prompt"

ConsentMode = Literal["prompt", "bypass", "disabled"]
VALID_CONSENT_MODES: frozenset[str] = frozenset({"prompt", "bypass", "disabled"})


@dataclass(slots=True)
class ResolvedPreference:
    record_calls_enabled: bool
    consent_mode: ConsentMode
    source: str  # 'user' | 'tenant' | 'default'
    # Phase 4.7 — production-safety lock + optional jurisdiction override.
    production_safety_strict: bool = False
    jurisdiction_override: str | None = None


def resolve_preference(
    *, db: Session, tenant_id: str, user_id: str | None
) -> ResolvedPreference:
    """Resolve the effective preference for ``(tenant, user)``.

    Lookup order: user-scope → tenant-scope → platform default. The
    result is a single bundle so callers don't make two round-trips.
    """
    if user_id:
        user_row = (
            db.query(VoicePreference)
            .filter(
                VoicePreference.tenant_id == tenant_id,
                VoicePreference.user_id == user_id,
            )
            .first()
        )
        if user_row is not None:
            return ResolvedPreference(
                record_calls_enabled=bool(user_row.record_calls_enabled),
                consent_mode=_normalise_consent_mode(user_row.consent_mode),
                source="user",
                production_safety_strict=bool(
                    getattr(user_row, "production_safety_strict", False)
                ),
                jurisdiction_override=getattr(user_row, "jurisdiction_override", None),
            )

    tenant_row = (
        db.query(VoicePreference)
        .filter(
            VoicePreference.tenant_id == tenant_id,
            VoicePreference.user_id.is_(None),
        )
        .first()
    )
    if tenant_row is not None:
        return ResolvedPreference(
            record_calls_enabled=bool(tenant_row.record_calls_enabled),
            consent_mode=_normalise_consent_mode(tenant_row.consent_mode),
            source="tenant",
            production_safety_strict=bool(
                getattr(tenant_row, "production_safety_strict", False)
            ),
            jurisdiction_override=getattr(tenant_row, "jurisdiction_override", None),
        )

    return ResolvedPreference(
        record_calls_enabled=DEFAULT_RECORD_CALLS_ENABLED,
        consent_mode=DEFAULT_CONSENT_MODE,
        source="default",
    )


def recording_allowed_for(
    *, db: Session, tenant_id: str, user_id: str | None
) -> bool:
    return resolve_preference(
        db=db, tenant_id=tenant_id, user_id=user_id
    ).record_calls_enabled


def consent_mode_for(
    *, db: Session, tenant_id: str, user_id: str | None
) -> ConsentMode:
    return resolve_preference(
        db=db, tenant_id=tenant_id, user_id=user_id
    ).consent_mode


def set_preference(
    *,
    db: Session,
    tenant_id: str,
    user_id: str | None,
    record_calls_enabled: bool | None = None,
    consent_mode: ConsentMode | None = None,
    updated_by_user_id: str | None = None,
) -> dict[str, Any]:
    """Upsert the preference row. Each field is optional; ``None`` means
    "leave as-is" so callers can update individual settings.
    """
    if consent_mode is not None and consent_mode not in VALID_CONSENT_MODES:
        raise ValueError(
            f"consent_mode={consent_mode!r} is not one of {sorted(VALID_CONSENT_MODES)}"
        )

    # Phase 5.F.1 item 1 — strict-mode gate. Strict tenants cannot save
    # consent_mode in the forbidden set; the platform must always prompt
    # for consent on every call.
    if consent_mode in STRICT_FORBIDDEN_CONSENT_MODES:
        # Local import — avoid circular imports at module load time
        # (admin.safety_controls.strict imports from voice.preferences).
        from app.admin.safety_controls.strict import is_org_strict
        from app.admin.safety_controls.audit_kinds import (
            SAFETY_STRICT_ENFORCEMENT_BLOCK,
        )
        from app.auth.audit import record as audit_record

        if is_org_strict(db, tenant_id):
            audit_record(
                db,
                kind=SAFETY_STRICT_ENFORCEMENT_BLOCK,
                org_id=tenant_id,
                actor_user_id=updated_by_user_id,
                payload={
                    "site": "voice.preferences.set_preference",
                    "attempted_value": {"consent_mode": consent_mode},
                    "user_id": user_id,
                },
                commit=True,
            )
            raise StrictModeViolation(
                f"consent_mode={consent_mode!r} forbidden in strict mode "
                f"for tenant {tenant_id!r}"
            )

    q = db.query(VoicePreference).filter(VoicePreference.tenant_id == tenant_id)
    if user_id is None:
        q = q.filter(VoicePreference.user_id.is_(None))
    else:
        q = q.filter(VoicePreference.user_id == user_id)
    row = q.first()
    if row is None:
        row = VoicePreference(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            user_id=user_id,
            record_calls_enabled=(
                record_calls_enabled
                if record_calls_enabled is not None
                else DEFAULT_RECORD_CALLS_ENABLED
            ),
            consent_mode=consent_mode or DEFAULT_CONSENT_MODE,
            updated_by_user_id=updated_by_user_id,
        )
        db.add(row)
    else:
        if record_calls_enabled is not None:
            row.record_calls_enabled = record_calls_enabled
        if consent_mode is not None:
            row.consent_mode = consent_mode
        row.updated_by_user_id = updated_by_user_id
    db.commit()
    db.refresh(row)
    return _serialise(row)


def get_preference(
    *, db: Session, tenant_id: str, user_id: str | None
) -> dict[str, Any]:
    """Read the preference, falling back to the platform default.

    The fallback row is returned with ``id=None`` so callers can tell it
    was synthesised rather than persisted.
    """
    resolved = resolve_preference(db=db, tenant_id=tenant_id, user_id=user_id)
    return {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "record_calls_enabled": resolved.record_calls_enabled,
        "consent_mode": resolved.consent_mode,
        "source": resolved.source,
    }


def _normalise_consent_mode(value: str | None) -> ConsentMode:
    """Defensive: an older row written before the migration could have
    ``None``; an editor could insert a typo. Coerce anything unrecognised
    to the safe default."""
    if value in VALID_CONSENT_MODES:
        return value  # type: ignore[return-value]
    return DEFAULT_CONSENT_MODE


def _serialise(row: VoicePreference) -> dict[str, Any]:
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        "user_id": row.user_id,
        "record_calls_enabled": bool(row.record_calls_enabled),
        "consent_mode": _normalise_consent_mode(row.consent_mode),
        "updated_by_user_id": row.updated_by_user_id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }
