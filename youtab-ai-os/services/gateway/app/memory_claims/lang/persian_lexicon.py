"""A deterministic, versioned Persian verb lexicon for negation morphology.

Owner correction §3: Persian must NOT be handled by rejecting every word that
begins with ``ن``. That is over-broad — it rejects valid Persian words (نور
"light", نام "name", نتیجه "result", نظر "opinion") and yields no usable accept
capability. Persian verb negation is a *morphological* fact about the **verb**,
so it is detected with a bounded, versioned lexicon of the highest-frequency
verbs plus a deterministic derivation of the negated surface, not a bare
``ن``-prefix heuristic.

Persian verb morphology used here (deterministic, no ML):

* A finite verb is built from a **present stem** (بن مضارع) or a **past stem**
  (بن ماضی) plus a personal ending. Persian is verb-final (SOV), so in a simple
  clause the finite verb is the last verbal token.
* **Positive** present indicative = ``می`` + present-stem (+ ending): می‌رود,
  می‌کند. Past = past-stem (+ ending): رفت, کرد.
* **Negation** attaches to the verb: present ``نمی`` + present-stem (نمی‌رود);
  subjunctive/imperative ``ن`` + present-stem (نرود, نکند); past ``ن`` + past-stem
  (نرفت, نکرد, ندید). Compound verbs (استفاده کردن) carry negation on the **light
  verb** only (استفاده نمی‌کند / استفاده نکرد), so negating the last verbal token
  is sufficient.
* A handful of copula/existential verbs negate **irregularly** and are listed
  explicitly (است→نیست, دارد→ندارد, هست→نیست, بود→نبود).

Soundness of "unknown verb" handling: a negated verb whose stem is NOT in this
lexicon is not force-rejected (that was the over-broad rule). Instead the
co-presence grounding's **saturation guard** refuses any clause that carries an
unexplained extra content token — a stray negated unknown verb is leftover
content — so a missed unknown negation cannot smuggle a positive claim through;
it fails closed on saturation. This lexicon therefore only needs to cover the
common verbs to unlock genuine accept capability; safety does not depend on its
completeness.

All strings here are already in the folded form produced by
:func:`app.memory_claims.extraction.language.fold_for_grounding` (NFKC, ZWNJ/RTL
stripped, ی/ک normalised), so lexicon lookups compare like-for-like.
"""

from __future__ import annotations

# This module is Persian verb data; its letters are, by design, "confusable" with
# Latin/ASCII (RUF001/2/3). That is inherent to the lexicon, not a mistake.
# ruff: noqa: RUF001, RUF002, RUF003
from dataclasses import dataclass

#: Lexicon version. Bump when stems/negatives change so a re-extraction under a
#: new generation is deterministic and auditable.
PERSIAN_LEXICON_VERSION = "fa-verb-1.0.0"


@dataclass(frozen=True, slots=True)
class PersianVerb:
    """One Persian verb: its present and past stems (folded)."""

    present_stem: str
    past_stem: str
    gloss: str


# High-frequency Persian verbs (present stem, past stem). This is a bounded,
# curated table — not every verb, by design (see module docstring on soundness).
# Ordered roughly by frequency; the light verbs کردن/شدن/دادن/داشتن/زدن that carry
# compound-verb negation come first.
PERSIAN_VERBS: tuple[PersianVerb, ...] = (
    PersianVerb("کن", "کرد", "to do (light verb)"),
    PersianVerb("شو", "شد", "to become (light verb)"),
    PersianVerb("ده", "داد", "to give (light verb)"),
    PersianVerb("دار", "داشت", "to have"),
    PersianVerb("زن", "زد", "to hit/strike (light verb)"),
    PersianVerb("رو", "رفت", "to go"),
    PersianVerb("آ", "آمد", "to come"),
    PersianVerb("بین", "دید", "to see"),
    PersianVerb("گو", "گفت", "to say"),
    PersianVerb("خواه", "خواست", "to want"),
    PersianVerb("توان", "توانست", "to be able"),
    PersianVerb("دان", "دانست", "to know"),
    PersianVerb("گیر", "گرفت", "to take/get"),
    PersianVerb("خور", "خورد", "to eat"),
    PersianVerb("بر", "برد", "to carry/win"),
    PersianVerb("آور", "آورد", "to bring"),
    PersianVerb("خوان", "خواند", "to read/call"),
    PersianVerb("نویس", "نوشت", "to write"),
    PersianVerb("ساز", "ساخت", "to make/build"),
    PersianVerb("شناس", "شناخت", "to recognise/know"),
    PersianVerb("فهم", "فهمید", "to understand"),
    PersianVerb("رس", "رسید", "to arrive/reach"),
    PersianVerb("گذار", "گذاشت", "to put/let"),
    PersianVerb("مان", "ماند", "to stay"),
    PersianVerb("افت", "افتاد", "to fall"),
    PersianVerb("پرس", "پرسید", "to ask"),
    PersianVerb("خر", "خرید", "to buy"),
    PersianVerb("فروش", "فروخت", "to sell"),
    PersianVerb("پذیر", "پذیرفت", "to accept"),
    PersianVerb("پرداز", "پرداخت", "to pay"),
    PersianVerb("خواب", "خوابید", "to sleep"),
    PersianVerb("نشین", "نشست", "to sit"),
    PersianVerb("ایست", "ایستاد", "to stand"),
    PersianVerb("بند", "بست", "to close/tie"),
    PersianVerb("پوش", "پوشید", "to wear"),
    PersianVerb("گرد", "گشت", "to turn/become"),
    PersianVerb("برگرد", "برگشت", "to return"),
    PersianVerb("یاب", "یافت", "to find"),
    PersianVerb("بخش", "بخشید", "to forgive/grant"),
    PersianVerb("کش", "کشید", "to pull/take (time)"),
    PersianVerb("رقص", "رقصید", "to dance"),
    PersianVerb("خند", "خندید", "to laugh"),
    PersianVerb("دو", "دوید", "to run"),
    PersianVerb("پز", "پخت", "to cook"),
    PersianVerb("سوز", "سوخت", "to burn"),
    PersianVerb("ریز", "ریخت", "to pour"),
    PersianVerb("شمار", "شمرد", "to count"),
    PersianVerb("گنج", "گنجید", "to fit"),
)

#: Present stems ≥2 chars (a 1-char stem such as آ would over-match a ن-prefix).
PRESENT_STEMS: frozenset[str] = frozenset(
    v.present_stem for v in PERSIAN_VERBS if len(v.present_stem) >= 2
)
#: Past stems (all ≥2 chars in Persian).
PAST_STEMS: frozenset[str] = frozenset(v.past_stem for v in PERSIAN_VERBS if len(v.past_stem) >= 2)

#: Standalone whole-word negatives (copula/existential + clause negators). Folded.
PERSIAN_STANDALONE_NEGATIVES: frozenset[str] = frozenset(
    {
        "نه",
        "هیچ",
        "بدون",
        "نیست",
        "نیستند",
        "نبود",
        "نبودند",
        "ندارد",
        "نداره",
        "ندارند",
        "نداشت",
        "نداشتند",
        "نخواهد",
        "نخواهند",
        "نباید",
        "نمانده",
        "نمیشود",
        "نمیشه",
    }
)

#: Personal endings that may follow a stem in a finite verb (folded, ASCII-free).
PERSIAN_VERB_ENDINGS: tuple[str, ...] = (
    "",
    "م",
    "ی",
    "د",
    "یم",
    "ید",
    "ند",
    "ه",
    "ست",
    "ه‌ام",
    "هام",
)
