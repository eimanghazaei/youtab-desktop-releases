"""Per-language capability evidence (Owner language correction §9, 2026-09-07).

These tests ARE the language evidence the ADR-0068 gate requires: they run the
balanced, varied per-language corpora through the real validator and assert the
measured confusion matrix — the security bar (zero false positives, every locale),
the Tier-0 volume floor (≥200 balanced ops each), that positive/negative controls
genuinely ACCEPT (real capability, not blanket rejection), that the Persian
morphological negation resolves bound negation while accepting ن-initial nouns,
that grounded qualifiers are admitted, and that Chinese fails closed honestly.

They also prove extensibility: the validation state machine is locale-agnostic
(no per-locale branch), so adding a language is adding a registry profile — never
editing the state machine.
"""
# Persian/Arabic literals are confusable with ASCII by design (RUF001/2/3).
# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

import inspect

import pytest

# sibling test-support modules (tests/memory_claims is on sys.path, not a package)
from _language_corpus import TIER0, all_locales
from _language_eval import evaluate_locale
from app.i18n.languages import SUPPORTED_LANGUAGE_CODES
from app.memory_claims.extraction import validation as validation_module
from app.memory_claims.lang import (
    CapabilityStatus,
    GroundingStrategy,
    all_profiles,
    engine_for_quote,
    get_profile,
)
from app.memory_claims.lang.grounding import LATIN_ENGINE

_REPORTS = {loc: evaluate_locale(loc) for loc in all_locales()}


# -- security bar: zero false positives, every locale ---------------------------


@pytest.mark.parametrize("locale", list(all_locales()))
def test_no_false_positive_in_any_locale(locale):
    rep = _REPORTS[locale]
    assert (
        rep.false_positive == 0
    ), f"{locale} admitted a claim that must reject: {rep.false_positive_cases}"


# -- Tier-0 volume + balance + real accept capability ---------------------------


@pytest.mark.parametrize("locale", list(TIER0))
def test_tier0_has_at_least_200_balanced_ops(locale):
    rep = _REPORTS[locale]
    assert rep.total >= 200, f"{locale} has only {rep.total} ops (< 200)"
    # balanced: real positive controls AND real negative/adversarial pressure
    assert rep.positive_controls >= 100, f"{locale} too few positive controls"
    assert rep.negative_adversarial >= 90, f"{locale} too few negative/adversarial"


@pytest.mark.parametrize("locale", list(TIER0))
def test_tier0_positive_controls_actually_accept(locale):
    # No blanket rejection: the should-accept controls must genuinely validate.
    rep = _REPORTS[locale]
    assert rep.false_negative == 0, (
        f"{locale} rejected a valid control (blanket-rejection regression): "
        f"{rep.false_negative_cases}"
    )
    assert rep.accepted >= 100, f"{locale} accepted only {rep.accepted} (too few)"


# -- Persian morphology: the Owner §3 correction --------------------------------


def test_persian_capability_is_real_not_blanket_rejection():
    rep = _REPORTS["fa-IR"]
    # accepts a substantial number of real Persian claims (not "reject every ن")
    assert rep.accepted >= 130, rep.accepted
    # and still admits ZERO adversarial/ambiguous cases
    assert rep.false_positive == 0


# -- Chinese: honest fail-closed ------------------------------------------------


def test_chinese_fails_closed_honestly():
    rep = _REPORTS["zh-CN"]
    assert rep.accepted == 0 and rep.total >= 1
    assert get_profile("zh-CN").status is CapabilityStatus.PARTIAL_FAIL_CLOSED


# -- capability-status honesty --------------------------------------------------


def test_no_tier0_language_is_falsely_marked_production_complete():
    # Owner §10 honesty: a Tier-0 language is PRODUCTION_COMPLETE only if it has ZERO
    # false negatives AND resolves coreference/complex syntax. The deterministic
    # contract fails closed on those, so the honest status is SUPPORTED_WITH_LIMITATIONS.
    for loc in TIER0:
        p = get_profile(loc)
        assert p.status in (
            CapabilityStatus.SUPPORTED_WITH_LIMITATIONS,
            CapabilityStatus.PRODUCTION_COMPLETE,
        )
        if p.status is CapabilityStatus.PRODUCTION_COMPLETE:
            # if ever claimed complete, it must have measured evidence with no gaps
            assert _REPORTS[loc].false_negative == 0


def test_every_canon_locale_has_a_capability_profile():
    assert {p.locale for p in all_profiles()} == set(SUPPORTED_LANGUAGE_CODES)
    for p in all_profiles():
        assert p.status in set(CapabilityStatus)
        assert p.version and p.tier in (0, 1, 2, 3)


# -- extensibility: the state machine is locale-agnostic ------------------------


def test_validation_state_machine_has_no_per_locale_branch():
    # Adding a language must not require editing validation. Proof: the validation
    # module source references NO specific Canon locale — it dispatches only through
    # the script-driven engine and the registry.
    src = inspect.getsource(validation_module)
    for code in SUPPORTED_LANGUAGE_CODES:
        assert code not in src, f"validation.py hard-codes locale {code}"
    # nor a per-language grounding helper or lexicon: the module dispatches only via the
    # registry entry points and never calls a language-specific function by name.
    for banned in (
        "persian_lexicon",
        "arabic_negation",
        "arabic_clause",
        "_ARABIC",
        "STRATEGY_ARABIC",
    ):
        assert banned not in src, f"validation.py references per-language helper {banned}"


def test_adding_a_latin_language_reuses_the_shared_engine_unchanged():
    # A brand-new Latin language grounds through the SAME engine with no new code:
    # ground a Portuguese sentence directly (Portuguese is not in the Canon, so this
    # exercises the engine, not a profile) — it works because Latin SVO is shared.
    quote = _norm("o utilizador usa slack")
    outcome = LATIN_ENGINE.ground(quote, _norm("utilizador"), _norm("usa"), _norm("slack"))
    assert outcome.clause is not None and outcome.negated is False
    # Fully supporting a new language then adds a registry profile and extends the
    # shared lexicons (negation particles, articles) with DATA — never a state-machine
    # edit. The engine already grounds the novel sentence with zero new code.


def test_grounding_strategies_are_few_but_languages_are_many():
    # Extensibility signature: many languages, few strategies (they share engines).
    strategies = {p.strategy for p in all_profiles()}
    assert strategies <= {
        GroundingStrategy.LATIN_SVO,
        GroundingStrategy.ARABIC_COPRESENCE,
        GroundingStrategy.REFUSE,
    }
    assert len(all_profiles()) >= 3 * len(strategies)


# -- script-driven dispatch is locale-independent (untrusted-locale safety) -----


def test_engine_is_selected_by_script_not_declared_locale():
    # A Persian quote resolves to the co-presence engine regardless of any declared
    # locale — the untrusted locale can never pick a weaker engine.
    strat_fa, _ = engine_for_quote("کاربر اسلک را دید")
    strat_en, _ = engine_for_quote("The user uses Slack")
    strat_zh, _ = engine_for_quote("用户使用数据")
    assert strat_fa is GroundingStrategy.ARABIC_COPRESENCE
    assert strat_en is GroundingStrategy.LATIN_SVO
    assert strat_zh is GroundingStrategy.REFUSE


def _norm(text: str) -> str:
    from app.memory_claims.extraction.language import fold_for_grounding

    return fold_for_grounding(text)
