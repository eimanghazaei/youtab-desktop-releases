"""The language catalog.

A small, deliberate, hand-curated table — *not* a database lookup. Languages
do not appear and disappear; the supported set is part of the architectural
contract and changes via PR + ADR, not by editing rows in production.

Codes are BCP 47 (``language[-Region]``). ``normalise_language`` accepts
common short forms (``"en"``, ``"fa"``, ``"zh"``) and maps them to the
canonical region-tagged code we use everywhere else.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class LanguageTier(str, Enum):
    PRIMARY = "primary"
    SUPPORTED = "supported"


@dataclass(frozen=True, slots=True)
class Language:
    code: str                      # BCP 47, e.g. "en-US"
    name: str                      # English display name, e.g. "English (United States)"
    native_name: str               # Endonym, e.g. "Persian / فارسی"
    tier: LanguageTier
    rtl: bool = False
    tts_voice_default: str | None = None
    aliases: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


_LANGUAGES: tuple[Language, ...] = (
    # ---- PRIMARY TIER (en/fa/nl) ----
    Language(
        code="en-US",
        name="English (United States)",
        native_name="English",
        tier=LanguageTier.PRIMARY,
        rtl=False,
        tts_voice_default="youtab_warm_female_en",
        aliases=("en", "en-GB", "english"),
    ),
    Language(
        code="fa-IR",
        name="Persian / Farsi (Iran)",
        native_name="فارسی",
        tier=LanguageTier.PRIMARY,
        rtl=True,
        tts_voice_default="youtab_warm_female_fa",
        aliases=("fa", "farsi", "persian", "fa-AF"),
    ),
    Language(
        code="nl-NL",
        name="Dutch (Netherlands)",
        native_name="Nederlands",
        tier=LanguageTier.PRIMARY,
        rtl=False,
        tts_voice_default="youtab_warm_female_nl",
        aliases=("nl", "dutch", "nederlands", "nl-BE"),
    ),
    # ---- SUPPORTED TIER ----
    Language(
        code="de-DE",
        name="German (Germany)",
        native_name="Deutsch",
        tier=LanguageTier.SUPPORTED,
        tts_voice_default="youtab_warm_female_de",
        aliases=("de", "german", "de-AT", "de-CH"),
    ),
    Language(
        code="it-IT",
        name="Italian (Italy)",
        native_name="Italiano",
        tier=LanguageTier.SUPPORTED,
        tts_voice_default="youtab_warm_female_it",
        aliases=("it", "italian", "italiano"),
    ),
    Language(
        code="fr-FR",
        name="French (France)",
        native_name="Français",
        tier=LanguageTier.SUPPORTED,
        tts_voice_default="youtab_warm_female_fr",
        aliases=("fr", "french", "français", "fr-CA", "fr-BE"),
    ),
    Language(
        code="ar-SA",
        name="Arabic (Saudi Arabia)",
        native_name="العربية",
        tier=LanguageTier.SUPPORTED,
        rtl=True,
        tts_voice_default="youtab_warm_female_ar",
        aliases=("ar", "arabic", "ar-AE", "ar-EG"),
    ),
    Language(
        code="es-ES",
        name="Spanish (Spain)",
        native_name="Español",
        tier=LanguageTier.SUPPORTED,
        tts_voice_default="youtab_warm_female_es",
        aliases=("es", "spanish", "español", "es-MX", "es-AR"),
    ),
    Language(
        code="zh-CN",
        name="Chinese (Simplified, China)",
        native_name="中文（简体）",
        tier=LanguageTier.SUPPORTED,
        tts_voice_default="youtab_warm_female_zh",
        aliases=("zh", "chinese", "zh-Hans", "zh-SG"),
    ),
)


# ---- Indexes -----------------------------------------------------------------


_BY_CODE: dict[str, Language] = {lang.code.lower(): lang for lang in _LANGUAGES}
_BY_ALIAS: dict[str, Language] = {}
for _lang in _LANGUAGES:
    for _alias in (_lang.code, *_lang.aliases):
        _BY_ALIAS[_alias.lower()] = _lang


# ---- Public surface ---------------------------------------------------------


DEFAULT_LANGUAGE: Language = _BY_CODE["en-us"]

PRIMARY_LANGUAGE_CODES: tuple[str, ...] = tuple(
    lang.code for lang in _LANGUAGES if lang.tier is LanguageTier.PRIMARY
)
SUPPORTED_LANGUAGE_CODES: tuple[str, ...] = tuple(lang.code for lang in _LANGUAGES)


class LanguageNotSupported(ValueError):
    """Raised when a language code does not match any catalog entry."""


def normalise_language(code: str | None) -> Language:
    """Map an inbound language code/alias to the canonical Language.

    None or empty returns the default. Unknown codes raise
    ``LanguageNotSupported`` rather than silently substituting.
    """
    if not code:
        return DEFAULT_LANGUAGE
    lang = _BY_ALIAS.get(code.lower().strip())
    if lang is None:
        raise LanguageNotSupported(
            f"language={code!r} is not in the supported set "
            f"({', '.join(SUPPORTED_LANGUAGE_CODES)})"
        )
    return lang


def get_language(code: str) -> Language | None:
    """Return the Language for ``code`` or ``None``. Tolerant of aliases."""
    if not code:
        return None
    return _BY_ALIAS.get(code.lower().strip())


def list_languages() -> list[Language]:
    return list(_LANGUAGES)


def tts_voice_for(code: str | None) -> str:
    """Return the default spoken voice for a language.

    Voice and language cannot be chosen independently: an English voice reading
    Persian text is not a degraded result, it is unintelligible. Call sites that
    let the caller omit a voice resolve it from the language here rather than
    each defaulting to a literal, which is how one path came to default to a
    voice id that is in no catalog at all.

    Unknown or unset codes fall back to the platform default's voice, matching
    :func:`normalise_language`'s treatment of an unset code.
    """

    language = _BY_ALIAS.get((code or "").lower().strip()) or DEFAULT_LANGUAGE
    return language.tts_voice_default or DEFAULT_LANGUAGE.tts_voice_default or ""
