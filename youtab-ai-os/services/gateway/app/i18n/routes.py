"""Language catalog and the caller's stored language preference.

Mounted at ``/v1/languages``. The catalog is public so any client (web console,
mobile app, third-party SDK) can render the picker without baking the list into
client code. The preference routes underneath it are the write path for rule 1
of :mod:`app.i18n.resolver` — without them the profile column exists but no user
can ever set it, and every turn falls through to detection.
"""
from __future__ import annotations

from app.auth.dependencies import get_current_user
from app.core.problems import raise_problem
from app.db.database import SessionLocal
from app.db.user_models import User
from app.i18n import preferences
from app.i18n.languages import (
    DEFAULT_LANGUAGE,
    PRIMARY_LANGUAGE_CODES,
    LanguageNotSupported,
    list_languages,
)
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

router = APIRouter(prefix="/v1/languages", tags=["i18n"])


class LanguagePreferenceIn(BaseModel):
    """A stated language choice, or ``None`` to go back to being followed.

    ``None`` is a real value, not a missing one: clearing the preference is how
    a bilingual user says "answer in whatever I wrote", which is different from
    pinning English.
    """

    language: str | None = Field(
        default=None,
        max_length=32,
        description="BCP 47 code or catalog alias; null clears the preference.",
    )


@router.get("")
async def get_supported_languages() -> dict:
    """Return all supported languages with their tier and metadata.

    Public — no auth required. Catalog is part of the architectural contract;
    leaking it is desirable for SDK code generation.
    """
    return {
        "default": DEFAULT_LANGUAGE.code,
        "primary": list(PRIMARY_LANGUAGE_CODES),
        "languages": [
            {
                "code": lang.code,
                "name": lang.name,
                "native_name": lang.native_name,
                "tier": lang.tier.value,
                "rtl": lang.rtl,
                "tts_voice_default": lang.tts_voice_default,
                "aliases": list(lang.aliases),
            }
            for lang in list_languages()
        ],
    }


def _preference_payload(stored: str | None) -> dict:
    """Shape both preference responses identically.

    ``effective`` is what the platform will actually use if nothing else in the
    turn overrides it, so a picker can show "Automatic (English)" rather than
    leaving the user guessing what an unset preference does.
    """

    return {
        "language": stored,
        "preference": preferences.describe(stored),
        "effective": stored or DEFAULT_LANGUAGE.code,
        "is_explicit": stored is not None,
    }


@router.get("/preference")
async def get_language_preference(user=Depends(get_current_user)) -> dict:
    """Return the caller's stored language preference, if they have one."""

    return _preference_payload(user.get("language"))


@router.put("/preference")
async def set_language_preference(
    body: LanguagePreferenceIn,
    user=Depends(get_current_user),
) -> dict:
    """Store (or clear) the caller's language preference.

    An unsupported code is rejected rather than rounded to the nearest match:
    storing English because "en-GG" was unrecognised would then be enforced as
    though the user had asked for English, and rule 1 outranks everything the
    user goes on to write.
    """

    try:
        stored = preferences.validate_preference(body.language)
    except LanguageNotSupported:
        raise_problem(
            status=422,
            type_slug="language-not-supported",
            detail=(
                f"{body.language!r} is not a supported language. "
                "GET /v1/languages lists every accepted code."
            ),
        )

    db = SessionLocal()
    try:
        row = db.query(User).filter(User.id == user["user_id"]).one_or_none()
        if row is None:
            # The auth dependency already proved this user exists and is
            # active, so a miss here means the row vanished mid-request.
            raise_problem(
                status=404,
                type_slug="user-not-found",
                detail="The authenticated user no longer exists.",
            )
        row.language = stored
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    return _preference_payload(stored)
