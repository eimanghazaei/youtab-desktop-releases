"""Internationalisation — language catalog and helpers.

The platform supports two tiers of languages:

- **PRIMARY** — English (en-US), Persian/Farsi (fa-IR), Dutch/Netherlands (nl-NL).
  These are full-fluency targets: TTS voice presets, prompt templates, RTL
  rendering, locale-aware date/number formatting, agent system-prompt
  variants, voice-call default messages.
- **SUPPORTED** — German (de-DE), Italian (it-IT), French (fr-FR),
  Arabic (ar-SA), Spanish (es-ES), Chinese-Simplified (zh-CN). Everything
  works; primary-tier polish (custom voice presets, hand-tuned prompts)
  arrives later.

The application's default language is always **English (en-US)**.

Public surface:

>>> from app.i18n import (
...     DEFAULT_LANGUAGE,
...     SUPPORTED_LANGUAGE_CODES,
...     get_language,
...     list_languages,
...     normalise_language,
... )
"""
from __future__ import annotations

from app.i18n.languages import (
    DEFAULT_LANGUAGE,
    PRIMARY_LANGUAGE_CODES,
    SUPPORTED_LANGUAGE_CODES,
    Language,
    LanguageNotSupported,
    LanguageTier,
    get_language,
    list_languages,
    normalise_language,
)

__all__ = [
    "DEFAULT_LANGUAGE",
    "Language",
    "LanguageNotSupported",
    "LanguageTier",
    "PRIMARY_LANGUAGE_CODES",
    "SUPPORTED_LANGUAGE_CODES",
    "get_language",
    "list_languages",
    "normalise_language",
]
