"""Multilingual grounding matrix (ADR-0068 §5.4 / Owner corrections 5 & 8).

Deterministic grounding must not silently assume English. The supported-language
set is DERIVED from the product Canon (``app/i18n/languages.py``). Grounding is
SOUND per script:

* **Latin SVO** (en/nl/de/fr/es/it): ordered whole-word clause grounding.
* **Arabic script** (Persian fa = SOV, Arabic ar = VSO): order-independent,
  saturation-guarded single-clause co-presence grounding, with word-initial
  negation so a bound prefix is caught. A positive claim grounds; a negated span
  cannot yield a positive claim; a cross-clause recombination or a clause carrying
  extra content is refused. A Persian bound-prefix negation ("نمی‌کند"/"ندارد")
  changes the verb surface, so a bare-lemma negative claim fails closed rather than
  being mis-grounded — a documented, safe limitation.
* **Chinese** (Han): needs a real word segmenter to ground soundly (a dependency
  outside this ADR's scope); refused with ``chinese_requires_segmenter`` and
  reported as a documented PARTIAL capability, never grounded on an unsound
  substring match.
* Every other script (Kana/Hangul/Cyrillic/…) is refused.

Every branch is fail-closed on ambiguity: an untrusted field may only ADD safety,
never narrow a check.
"""

from __future__ import annotations

import pytest

from app.i18n.languages import SUPPORTED_LANGUAGE_CODES
from app.memory_claims.config import limits
from app.memory_claims.extraction.contract import CandidateAssertion
from app.memory_claims.extraction.language import (
    CANON_REF,
    NEGATION_LEXICON,
    _NEGATION_BY_CODE,
    dominant_script,
    fold_for_grounding,
    is_groundable_script,
)
from app.memory_claims.extraction.validation import validate_candidate

LIMITS = limits()


def _cand(**kw):
    base = dict(
        subject="user",
        predicate="uses",
        object_type="entity",
        object_value="Slack",
        polarity="positive",
        qualifiers={},
        unit=None,
        locale=None,
        source_span={"quote": "The user uses Slack"},
        valid_from=None,
        valid_to=None,
        observed_at=None,
        confidence=None,
    )
    base.update(kw)
    return CandidateAssertion(**base)


def _v(src, **kw):
    return validate_candidate(_cand(**kw), source_content=src, limits=LIMITS)


# -- derivation from Canon ------------------------------------------------------


def test_negation_lexicon_is_derived_from_canon_not_guessed():
    # The negation map covers EXACTLY the Canon's supported codes — no guessed
    # list, no drift. (The module also enforces this at import.)
    assert set(_NEGATION_BY_CODE) == set(SUPPORTED_LANGUAGE_CODES)
    assert CANON_REF == "app/i18n/languages.py::SUPPORTED_LANGUAGE_CODES"
    for code in SUPPORTED_LANGUAGE_CODES:
        assert _NEGATION_BY_CODE[code], f"no negation particles for {code}"


# -- Latin-script SVO supported languages: sound grounding ----------------------


@pytest.mark.parametrize(
    "src, subject, predicate, obj",
    [
        ("Der Benutzer nutzt Slack.", "Benutzer", "nutzt", "Slack"),  # de
        ("De gebruiker gebruikt Slack.", "gebruiker", "gebruikt", "Slack"),  # nl
        ("El usuario usa Slack.", "usuario", "usa", "Slack"),  # es
        ("L'utente usa Slack.", "utente", "usa", "Slack"),  # it
        ("utilisateur utilise Slack.", "utilisateur", "utilise", "Slack"),  # fr
    ],
)
def test_latin_svo_positive_grounds(src, subject, predicate, obj):
    quote = src.rstrip(".")
    v = _v(
        src, subject=subject, predicate=predicate, object_value=obj, source_span={"quote": quote}
    )
    assert v.valid is True, v.reason


def test_positive_claim_from_negated_foreign_span_is_rejected():
    # The headline cross-language fix: a POSITIVE claim extracted from a negated
    # foreign span must NOT validate (it would be a false positive). English-only
    # negation detection missed "nicht"/"niet" and let these through. (Not
    # parametrized: the evidence validator references this node by name.)
    cases = [
        ("Der Benutzer nutzt Teams nicht.", "Benutzer", "nutzt", "Teams"),  # de: nicht
        ("De gebruiker gebruikt Teams niet.", "gebruiker", "gebruikt", "Teams"),  # nl: niet
    ]
    for src, subject, predicate, obj in cases:
        v = _v(
            src,
            subject=subject,
            predicate=predicate,
            object_value=obj,
            polarity="positive",
            source_span={"quote": src.rstrip(".")},
        )
        assert v.valid is False, (src, v)
        assert v.reason in {"polarity_contradicts_quote", "relation_not_grounded_in_one_clause"}


def test_declared_locale_cannot_spoof_away_a_foreign_negation():
    # Security (Greptile P1, locale spoofing): the locale is untrusted Engine
    # output. Tagging a negated German quote as en-US must NOT route it through an
    # English-only negation lexicon — the merged lexicon still sees "nicht", so the
    # positive claim from the negated span is rejected. The declared locale may
    # only add safety, never narrow the polarity check.
    v = _v(
        "Der Benutzer nutzt Teams nicht.",
        subject="Benutzer",
        predicate="nutzt",
        object_value="Teams",
        polarity="positive",
        locale="en-US",  # spoofed
        source_span={"quote": "Der Benutzer nutzt Teams nicht"},
    )
    assert v.valid is False
    assert v.reason in {"polarity_contradicts_quote", "relation_not_grounded_in_one_clause"}


def test_localized_negative_grounds():
    v = _v(
        "Der Benutzer nutzt Teams nicht.",
        subject="Benutzer",
        predicate="nutzt",
        object_value="Teams",
        polarity="negative",
        source_span={"quote": "Der Benutzer nutzt Teams nicht"},
    )
    assert v.valid is True, v.reason


# -- Unicode normalization + confusables ----------------------------------------


def test_unicode_nfkc_composed_and_decomposed_match():
    # A decomposed 'é' (e + U+0301) in the object grounds against a composed 'é'
    # in the source (NFKC).
    src = "The user visited Zürich office."  # composed ü
    v = _v(
        src,
        subject="user",
        predicate="visited",
        object_value="Zürich",  # decomposed
        source_span={"quote": "The user visited Zürich office"},
    )
    assert v.valid is True, v.reason


def test_homoglyph_confusable_object_is_rejected():
    # A Cyrillic 'а' (U+0430) in the object cannot masquerade as the Latin 'a' in
    # the evidenced "Slack": whole-word matching after NFKC keeps them distinct.
    v = _v("The user uses Slack", object_value="Slаck")
    assert v.valid is False and v.reason == "object_not_in_quote"


# -- fail-closed: non-groundable and unsupported --------------------------------


def test_chinese_han_script_fails_closed():
    # Chinese has no word boundary; sound grounding needs a real segmenter (a
    # dependency outside this ADR's scope), so it is refused with a specific reason
    # and reported as a documented partial capability — never grounded on an unsound
    # substring match. This stays fail-closed (Owner blocker 8).
    src = "用户喜欢深色模式"
    v = _v(
        src, subject="用户", predicate="喜欢", object_value="深色模式", source_span={"quote": src}
    )
    assert v.valid is False and v.reason == "chinese_requires_segmenter"


def test_persian_arabic_script_fails_closed():
    # Retained node name (validator-referenced): Persian/Arabic now have SOUND
    # order-independent grounding, but a claim the co-presence strategy cannot bind
    # STILL fails closed. Here the predicate ("استفاده") is only half the Persian
    # compound verb ("استفاده می‌کند"), so a bare-lemma claim that leaves the verb's
    # second half as unexplained content is refused rather than mis-grounded.
    src = "کاربر از اسلک استفاده می‌کند"
    v = _v(
        src, subject="کاربر", predicate="استفاده", object_value="اسلک", source_span={"quote": src}
    )
    assert v.valid is False and v.reason == "relation_not_grounded_in_one_clause"


def test_persian_positive_grounds():
    # Persian (SOV) positive claim grounds via order-independent co-presence.
    src = "کاربر از اسلک استفاده می‌کند"  # "the user uses Slack"
    v = _v(
        src,
        subject="کاربر",
        predicate="استفاده می‌کند",
        object_value="اسلک",
        polarity="positive",
        locale="fa-IR",
        source_span={"quote": src},
    )
    assert v.valid is True, v.reason


def test_arabic_negative_grounds():
    # Arabic (VSO) negative claim with a SEPARATE negation particle ("لا") grounds
    # as negative; the same negated span cannot yield a positive claim.
    src = "المستخدم لا يستخدم سلاك"  # "the user does not use Slack"
    neg = _v(
        src,
        subject="المستخدم",
        predicate="يستخدم",
        object_value="سلاك",
        polarity="negative",
        locale="ar-SA",
        source_span={"quote": src},
    )
    assert neg.valid is True, neg.reason
    pos = _v(
        src,
        subject="المستخدم",
        predicate="يستخدم",
        object_value="سلاك",
        polarity="positive",
        locale="ar-SA",
        source_span={"quote": src},
    )
    assert pos.valid is False and pos.reason == "polarity_contradicts_quote"


def test_persian_positive_claimed_negative_is_rejected():
    # A positive Persian span claimed NEGATIVE has no negation marker -> refused.
    src = "کاربر از اسلک استفاده می‌کند"
    v = _v(
        src,
        subject="کاربر",
        predicate="استفاده می‌کند",
        object_value="اسلک",
        polarity="negative",
        locale="fa-IR",
        source_span={"quote": src},
    )
    assert v.valid is False and v.reason == "negation_not_grounded"


def test_persian_cross_clause_recombination_is_rejected():
    # A subject in one clause and predicate/object in another must NOT recombine
    # (fail closed) — the co-presence clause must contain the whole relation.
    src = "کاربر آلمانی است و از اسلک استفاده می‌کند"  # "the user is German AND uses Slack"
    v = _v(
        src,
        subject="کاربر",
        predicate="استفاده می‌کند",
        object_value="اسلک",
        polarity="positive",
        locale="fa-IR",
        # Claim the relation from the quote's two clauses joined by "و" (and).
        source_span={"quote": src},
    )
    # The subject lives in clause 1, the predicate/object in clause 2 -> not one clause.
    assert v.valid is False and v.reason == "relation_not_grounded_in_one_clause"


def test_arabic_extra_content_token_refuses_saturation():
    # A clause carrying an extra content word (a possible alternative argument) is
    # not saturated by the relation and is refused (fail closed).
    src = "المستخدم يستخدم سلاك وتيمز"  # "the user uses Slack andTeams" (extra entity)
    v = _v(
        src,
        subject="المستخدم",
        predicate="يستخدم",
        object_value="سلاك",
        polarity="positive",
        locale="ar-SA",
        source_span={"quote": src},
    )
    assert v.valid is False and v.reason == "relation_not_grounded_in_one_clause"


def test_cyrillic_script_fails_closed():
    src = "Пользователь использует Slack"
    v = _v(
        src,
        subject="Пользователь",
        predicate="использует",
        object_value="Slack",
        source_span={"quote": src},
    )
    assert v.valid is False and v.reason == "language_not_deterministically_groundable"


def test_unsupported_locale_tag_is_rejected():
    # Not parametrized: the evidence validator references this node by name.
    for locale in ("ru-RU", "ja-JP", "ko-KR", "tr-TR"):
        v = _v("The user uses Slack", locale=locale)
        assert v.valid is False and v.reason == "unsupported_language", (locale, v)


def test_malformed_locale_is_bad_locale_not_unsupported():
    v = _v("The user uses Slack", locale="not a locale!!")
    assert v.valid is False and v.reason == "bad_locale"


def test_mixed_language_dominant_han_fails_closed():
    # A span dominated by Han is refused even though it contains a Latin word.
    src = "用户喜欢 Slack 深色模式主题"
    v = _v(src, subject="用户", predicate="喜欢", object_value="Slack", source_span={"quote": src})
    assert v.valid is False and v.reason == "chinese_requires_segmenter"


# -- fold hygiene (applies to fa/ar even though their claims fail closed) --------


def test_fold_removes_zwnj_and_joiners():
    assert fold_for_grounding("می‌کند") == fold_for_grounding("میکند")


def test_fold_normalizes_persian_and_arabic_digits():
    assert fold_for_grounding("۲۰۲۳") == "2023"  # Persian digits
    assert fold_for_grounding("١٢٣") == "123"  # Arabic-Indic digits


def test_fold_unifies_arabic_persian_letter_variants():
    assert fold_for_grounding("ي") == fold_for_grounding("ی")  # Arabic vs Persian Yeh
    assert fold_for_grounding("ك") == fold_for_grounding("ک")  # Arabic vs Persian Kaf
    assert fold_for_grounding("أ") == fold_for_grounding("ا")  # Alef-hamza -> bare alef


def test_dominant_script_classification():
    assert dominant_script("The user") == "latin"
    assert dominant_script("کاربر") == "arabic"
    assert dominant_script("用户") == "han"
    assert dominant_script("Пользователь") == "cyrillic"
    # Latin AND Arabic script now have a sound grounding strategy; Han (needs a
    # segmenter) and Cyrillic (unsupported) do not.
    assert is_groundable_script("The user uses Slack") is True
    assert is_groundable_script("کاربر") is True
    assert is_groundable_script("用户") is False
    assert is_groundable_script("Пользователь") is False


def test_persian_past_tense_bound_negation_is_resolved():
    # Owner §3: "کاربر اسلک را ندید" (the user did NOT see Slack) carries past-tense
    # bound negation (ن + the KNOWN past stem دید). The versioned verb lexicon resolves
    # it morphologically — NOT by rejecting every ن-initial word — so the NEGATIVE claim
    # (predicate = the positive lemma دید) is correctly ACCEPTED and the POSITIVE claim
    # is rejected as contradicting the negated span. Real capability, not blanket fail.
    src = "کاربر اسلک را ندید"
    neg = _v(
        src,
        subject="کاربر",
        predicate="دید",
        object_value="اسلک",
        polarity="negative",
        locale="fa-IR",
        source_span={"quote": src},
    )
    assert neg.valid is True, neg.reason
    pos = _v(
        src,
        subject="کاربر",
        predicate="دید",
        object_value="اسلک",
        polarity="positive",
        locale="fa-IR",
        source_span={"quote": src},
    )
    assert pos.valid is False and pos.reason == "polarity_contradicts_quote", pos.reason


def test_persian_nun_initial_noun_is_not_treated_as_negation():
    # Owner §3, the core correction: a ن-initial NOUN (نور "light") must NOT be rejected
    # as a bound negation. A positive claim whose clause contains نور validates.
    src = "کاربر نور را دوست دارد"
    pos = _v(
        src,
        subject="کاربر",
        predicate="دوست دارد",
        object_value="نور",
        polarity="positive",
        locale="fa-IR",
        source_span={"quote": src},
    )
    assert pos.valid is True, pos.reason
