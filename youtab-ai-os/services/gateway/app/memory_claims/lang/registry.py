"""The canonical, extensible language-capability registry.

One :class:`LanguageProfile` per Canon locale. The registry is the single place a
language's tier, version, honest status, grounding strategy and qualifier
vocabulary live — adding a language is adding a row here, never editing the
validation state machine (Owner §8). The supported SET is still the product Canon
(:mod:`app.i18n.languages`); this module only records CAPABILITY against it, and a
Canon locale with no profile (or a profile for a non-Canon locale) is a hard
import error so the two can never silently drift.

Runtime dispatch is **script-driven**, not locale-driven: :func:`engine_for_quote`
picks the sound grounding engine from the quote's script, because the candidate's
declared ``locale`` is untrusted and may only ADD safety, never select a weaker
engine. :func:`get_profile` maps a (trusted, for reporting) locale to its capability
record for the evidence matrix and metrics.
"""

from __future__ import annotations

# Profile notes quote Persian/Arabic negation particles (confusable letters).
# ruff: noqa: RUF001, RUF002, RUF003
from app.i18n.languages import (
    SUPPORTED_LANGUAGE_CODES,
    LanguageNotSupported,
    normalise_language,
)

from ..extraction.language import dominant_script
from .base import CapabilityStatus, GroundingEngine, GroundingStrategy, LanguageProfile
from .grounding import ARABIC_ENGINE, LATIN_ENGINE, RefuseEngine

# --- Versioned qualifier-dimension vocabulary ---------------------------------
#: The closed, versioned set of semantic qualifier DIMENSIONS a claim may carry.
#: A qualifier is admitted only when its KEY is in this set AND its VALUE grounds
#: (whole-word) in the relation clause — so a dimension can never be an
#: Engine-chosen free-text key (which would forge a distinct slot that evades
#: supersession). Language-neutral: a dimension is a concept, not a word, so the
#: same set applies to every locale and the untrusted declared locale cannot widen
#: it. Empty per-profile disables qualifiers for that locale.
QUALIFIER_VOCAB_VERSION = "qual-dim-1.0.0"
QUALIFIER_DIMENSIONS: frozenset[str] = frozenset(
    {"context", "location", "role", "topic", "domain", "scope"}
)

_REFUSE_HAN = RefuseEngine("chinese_requires_segmenter")
_REFUSE_SCRIPT = RefuseEngine("language_not_deterministically_groundable")


def _profile(
    locale: str,
    tier: int,
    version: str,
    status: CapabilityStatus,
    strategy: GroundingStrategy,
    engine: GroundingEngine,
    *,
    qualifiers: bool,
    notes: str,
) -> LanguageProfile:
    return LanguageProfile(
        locale=locale,
        tier=tier,
        version=version,
        status=status,
        strategy=strategy,
        engine=engine,
        qualifier_dimensions=QUALIFIER_DIMENSIONS if qualifiers else frozenset(),
        notes=notes,
    )


# --- Per-locale capability profiles (the extensible table) --------------------
_PROFILES: tuple[LanguageProfile, ...] = (
    # Tier 0 — primary production languages.
    _profile(
        "en-US",
        0,
        "en-1.0.0",
        CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
        GroundingStrategy.LATIN_SVO,
        LATIN_ENGINE,
        qualifiers=True,
        notes=(
            "SVO ordered grounding; cross-lingual negation floor; minimiser/focus "
            "ambiguity; grounded qualifiers. Simple grounded relations are "
            "production-quality; by the complete-grounding contract, coreference "
            "(pronoun subjects) and cross-clause/complex syntax fail closed rather "
            "than being resolved — the documented limitation."
        ),
    ),
    _profile(
        "fa-IR",
        0,
        "fa-1.0.0",
        CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
        GroundingStrategy.ARABIC_COPRESENCE,
        ARABIC_ENGINE,
        qualifiers=True,
        notes=(
            "SOV co-presence grounding with a versioned verb lexicon for bound "
            "negation; ن-initial nouns accepted; open-class verbs outside the "
            "lexicon fail closed via the saturation guard."
        ),
    ),
    _profile(
        "nl-NL",
        0,
        "nl-1.0.0",
        CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
        GroundingStrategy.LATIN_SVO,
        LATIN_ENGINE,
        qualifiers=True,
        notes=(
            "SVO ordered grounding; niet/geen negation, Dutch minimisers & focus "
            "adverbs; separated separable-verb particles are not grounded (fail "
            "closed) — documented limitation."
        ),
    ),
    # Tier 1 — declared European languages.
    _profile(
        "de-DE",
        1,
        "de-1.0.0",
        CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
        GroundingStrategy.LATIN_SVO,
        LATIN_ENGINE,
        qualifiers=True,
        notes="SVO ordered grounding; nicht/kein negation, kaum/selten minimisers.",
    ),
    _profile(
        "fr-FR",
        1,
        "fr-1.0.0",
        CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
        GroundingStrategy.LATIN_SVO,
        LATIN_ENGINE,
        qualifiers=True,
        notes="SVO ordered grounding; ne…pas negation floor; rarement minimiser.",
    ),
    _profile(
        "es-ES",
        1,
        "es-1.0.0",
        CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
        GroundingStrategy.LATIN_SVO,
        LATIN_ENGINE,
        qualifiers=True,
        notes="SVO ordered grounding; no/sin/nunca negation; apenas minimiser.",
    ),
    _profile(
        "it-IT",
        1,
        "it-1.0.0",
        CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
        GroundingStrategy.LATIN_SVO,
        LATIN_ENGINE,
        qualifiers=True,
        notes="SVO ordered grounding; non/senza negation; raramente minimiser.",
    ),
    # Tier 2 — Arabic (distinct from Persian).
    _profile(
        "ar-SA",
        2,
        "ar-1.0.0",
        CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
        GroundingStrategy.ARABIC_COPRESENCE,
        ARABIC_ENGINE,
        qualifiers=True,
        notes=(
            "VSO/SVO co-presence grounding; standalone negation لا/ما/لم/لن/ليس; "
            "distinct normalisation from Persian; rich templatic morphology beyond "
            "the standalone particles fails closed via the saturation guard."
        ),
    ),
    # Tier 3 — declared but not deterministically groundable.
    _profile(
        "zh-CN",
        3,
        "zh-1.0.0",
        CapabilityStatus.PARTIAL_FAIL_CLOSED,
        GroundingStrategy.REFUSE,
        _REFUSE_HAN,
        qualifiers=False,
        notes=(
            "Han has no reliable word boundary without a segmenter (a dependency "
            "outside this ADR's scope); refused and reported honestly, never "
            "grounded on an unsound substring match."
        ),
    ),
)

LANGUAGE_PROFILES: dict[str, LanguageProfile] = {p.locale: p for p in _PROFILES}

# Fail-closed integrity: the profile table and the Canon must cover the same set.
_missing = set(SUPPORTED_LANGUAGE_CODES) - set(LANGUAGE_PROFILES)
_extra = set(LANGUAGE_PROFILES) - set(SUPPORTED_LANGUAGE_CODES)
if _missing or _extra:  # pragma: no cover - a wiring error, caught at import
    raise RuntimeError(
        f"language capability registry drifted from the Canon: "
        f"missing={_missing} extra={_extra}"
    )


# --- Script-driven runtime dispatch (locale-independent, the sound floor) ------
def engine_for_quote(quote: str) -> tuple[GroundingStrategy, GroundingEngine]:
    """The sound grounding engine for a quote, chosen from its DOMINANT SCRIPT.

    Script — not the untrusted declared locale — selects the engine, so a claim
    cannot pick a weaker engine by lying about its language. Latin (and a
    no-alpha quote) → ordered SVO; Arabic script (Persian/Arabic) → co-presence;
    Han → refuse (needs a segmenter); every other script → refuse.
    """

    script = dominant_script(quote)
    if script in ("latin", "none"):
        return GroundingStrategy.LATIN_SVO, LATIN_ENGINE
    if script == "arabic":
        return GroundingStrategy.ARABIC_COPRESENCE, ARABIC_ENGINE
    if script == "han":
        return GroundingStrategy.REFUSE, _REFUSE_HAN
    return GroundingStrategy.REFUSE, _REFUSE_SCRIPT


def get_profile(locale: str | None) -> LanguageProfile | None:
    """The capability profile for a (trusted, reporting) locale.

    ``None``/empty returns ``None``. A recognised alias resolves to its canonical
    profile. An unrecognised code raises :class:`LanguageNotSupported` — a claim
    tagged with a language the product does not support fails closed upstream.
    """

    if not locale or not locale.strip():
        return None
    language = normalise_language(locale)  # raises LanguageNotSupported on unknown
    return LANGUAGE_PROFILES[language.code]


def all_profiles() -> tuple[LanguageProfile, ...]:
    """Every capability profile, Canon order — for the evidence matrix."""

    return _PROFILES


__all__ = [
    "QUALIFIER_DIMENSIONS",
    "QUALIFIER_VOCAB_VERSION",
    "LANGUAGE_PROFILES",
    "engine_for_quote",
    "get_profile",
    "all_profiles",
    "LanguageNotSupported",
]
