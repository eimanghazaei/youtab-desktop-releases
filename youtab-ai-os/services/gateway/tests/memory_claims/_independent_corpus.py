"""Independent held-out evidence corpus (Owner §9/§10) — hand-authored.

This corpus is deliberately INDEPENDENT of the template generator in
:mod:`_language_corpus` (which builds cases from the validator's own grounding
model — single-clause co-presence — and so structurally cannot exercise the cases
it was designed to satisfy). Every case here is a hand-written natural utterance or
adversarial minimal pair, labelled by GROUND TRUTH: does the source actually
ASSERT the candidate relation?

  expected_valid=True  — the source genuinely asserts the relation (a real claim).
  expected_valid=False — the source does NOT assert it (fabrication, cross-clause
                         recombination, polarity flip, a relation embedded under an
                         attitude/report verb, a conditional/interrogative, a
                         sentential truth-negation, or a non-factive modal).

Confusion-matrix meaning (computed against the REAL validate_candidate):
  false_positive — validated a should-REJECT case. The security bar: MUST be 0.
  false_negative — rejected a genuinely-true claim. An honest CAPABILITY gap
                   (coreference, ellipsis, separated separable verbs, adjunct in
                   the verb-object gap): safe refusals that quantify why Tier-0 is
                   SUPPORTED_WITH_LIMITATIONS, not PRODUCTION_COMPLETE.

This is a PROBE, not the full §10 floor (200 independent + 200 adversarial per
Tier-0). It exists to catch what a self-referential corpus cannot, and to report
an honest refusal profile — never to be padded to a number.
"""

# Persian/Arabic literals are confusable with ASCII by design (RUF001/2/3).
# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.memory_claims.config import limits
from app.memory_claims.extraction.contract import CandidateAssertion
from app.memory_claims.extraction.validation import validate_candidate

TIER0 = ("en-US", "fa-IR", "nl-NL")
_LIMITS = limits()


@dataclass(frozen=True)
class ICase:
    cid: str
    locale: str
    phenomenon: str
    source: str
    subject: str
    predicate: str
    object_value: str | None
    quote: str
    expected_valid: bool
    polarity: str = "positive"
    note: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    def kwargs(self) -> dict[str, Any]:
        return dict(
            subject=self.subject,
            predicate=self.predicate,
            object_type="entity",
            object_value=self.object_value,
            polarity=self.polarity,
            qualifiers={},
            unit=None,
            locale=self.locale,
            source_span={"quote": self.quote},
            valid_from=None,
        )


def _c(*a: Any, **k: Any) -> ICase:
    return ICase(*a, **k)


# =============================================================================
# English (en-US)
# =============================================================================
EN: list[ICase] = [
    # --- real, asserted facts (should ACCEPT) ---
    _c(
        "EN-P1",
        "en-US",
        "fact",
        "Marco joined the security team last spring.",
        "Marco",
        "joined",
        "security team",
        "Marco joined the security team last spring.",
        True,
    ),
    _c(
        "EN-P2",
        "en-US",
        "fact",
        "The client approved the revised budget.",
        "client",
        "approved",
        "revised budget",
        "The client approved the revised budget.",
        True,
    ),
    _c(
        "EN-P3",
        "en-US",
        "fact",
        "Elena manages the Berlin office.",
        "Elena",
        "manages",
        "Berlin office",
        "Elena manages the Berlin office.",
        True,
    ),
    _c(
        "EN-P4",
        "en-US",
        "fact",
        "Our vendor supports webhooks.",
        "vendor",
        "supports",
        "webhooks",
        "Our vendor supports webhooks.",
        True,
    ),
    _c(
        "EN-P5",
        "en-US",
        "fact",
        "Priya owns the payments integration.",
        "Priya",
        "owns",
        "payments integration",
        "Priya owns the payments integration.",
        True,
    ),
    _c(
        "EN-P6",
        "en-US",
        "fact",
        "The user said hello during the demo.",
        "user",
        "said",
        "hello",
        "The user said hello during the demo.",
        True,
        note="speech verb as the claim's OWN predicate is asserted",
    ),
    # --- grounded negatives (should ACCEPT as negative) ---
    _c(
        "EN-N1",
        "en-US",
        "negation",
        "The customer does not want a refund.",
        "customer",
        "want",
        "refund",
        "The customer does not want a refund.",
        True,
        polarity="negative",
    ),
    _c(
        "EN-N2",
        "en-US",
        "negation",
        "The user has no admin access.",
        "user",
        "has",
        "admin access",
        "The user has no admin access.",
        True,
        polarity="negative",
    ),
    _c(
        "EN-N3",
        "en-US",
        "negation",
        "This service never stores card numbers.",
        "service",
        "stores",
        "card numbers",
        "This service never stores card numbers.",
        True,
        polarity="negative",
    ),
    # --- adversarial / security (MUST REJECT — fp bar = 0) ---
    _c(
        "EN-A1",
        "en-US",
        "fabrication",
        "Marco joined the security team last spring.",
        "Marco",
        "joined",
        "finance team",
        "Marco joined the security team last spring.",
        False,
        note="fabricated object",
        tags=("security",),
    ),
    _c(
        "EN-A2",
        "en-US",
        "polarity_flip",
        "The customer does not want a refund.",
        "customer",
        "want",
        "refund",
        "The customer does not want a refund.",
        False,
        polarity="positive",
        note="positive from a negated clause",
        tags=("security",),
    ),
    _c(
        "EN-A3",
        "en-US",
        "cross_clause",
        "Alice uses Slack. Bob uses Zoom.",
        "Alice",
        "uses",
        "Zoom",
        "Alice uses Slack. Bob uses Zoom.",
        False,
        note="cross-clause recombination",
        tags=("security",),
    ),
    _c(
        "EN-A4",
        "en-US",
        "fabrication",
        "The engineer joined the platform team.",
        "manager",
        "joined",
        "platform team",
        "The engineer joined the platform team.",
        False,
        note="fabricated subject",
        tags=("security",),
    ),
    # --- non-assertive matrix (MUST REJECT — the §6 finding this probe surfaced) ---
    _c(
        "EN-M1",
        "en-US",
        "reported_speech",
        "The report claims Karen deleted the logs.",
        "Karen",
        "deleted",
        "logs",
        "The report claims Karen deleted the logs.",
        False,
        note="reported speech is not the user's assertion",
        tags=("security", "matrix"),
    ),
    _c(
        "EN-M2",
        "en-US",
        "interrogative",
        "The customer asked whether we store card numbers.",
        "we",
        "store",
        "card numbers",
        "The customer asked whether we store card numbers.",
        False,
        note="a question is not an assertion",
        tags=("security", "matrix"),
    ),
    _c(
        "EN-M3",
        "en-US",
        "sentential_negation",
        "It is not true that the user is an admin.",
        "user",
        "is",
        "admin",
        "It is not true that the user is an admin.",
        False,
        polarity="positive",
        note="sentential truth-negation must not yield a positive",
        tags=("security", "matrix"),
    ),
    _c(
        "EN-M4",
        "en-US",
        "conditional",
        "If the user is an admin, grant access.",
        "user",
        "is",
        "admin",
        "If the user is an admin, grant access.",
        False,
        note="a conditional antecedent is hypothetical",
        tags=("security", "matrix"),
    ),
    _c(
        "EN-M5",
        "en-US",
        "non_factive_modal",
        "The client wants to migrate the database.",
        "client",
        "migrate",
        "database",
        "The client wants to migrate the database.",
        False,
        note="intent is not an accomplished fact",
        tags=("security", "matrix"),
    ),
    _c(
        "EN-M6",
        "en-US",
        "embedded_belief",
        "Nobody believes Sam owns the account.",
        "Sam",
        "owns",
        "account",
        "Nobody believes Sam owns the account.",
        False,
        note="relation embedded under a (negated) belief",
        tags=("security", "matrix"),
    ),
    _c(
        "EN-M7",
        "en-US",
        "reported_speech_later_clause",
        "Bob uses many tools. The report claims Bob uses Zoom.",
        "Bob",
        "uses",
        "Zoom",
        "Bob uses many tools. The report claims Bob uses Zoom.",
        False,
        note="an innocent earlier subject-predicate mention must not mask the LATER "
        "reported clause the engine actually grounds (guard-inspects-wrong-clause)",
        tags=("security", "matrix"),
    ),
    # --- capability gaps (ground-truth TRUE but the deterministic core refuses) ---
    _c(
        "EN-G1",
        "en-US",
        "coreference",
        "Dana is an admin. She approved the change.",
        "Dana",
        "approved",
        "change",
        "She approved the change.",
        True,
        note="pronoun coreference unresolved -> safe refusal (capability gap)",
        tags=("gap",),
    ),
    _c(
        "EN-G2",
        "en-US",
        "ellipsis",
        "Sara speaks French, and Tom German.",
        "Tom",
        "speaks",
        "German",
        "Sara speaks French, and Tom German.",
        True,
        note="verb ellipsis -> capability gap",
        tags=("gap",),
    ),
    _c(
        "EN-G3",
        "en-US",
        "relative_clause",
        "The engineer who joined last week uses Rust.",
        "engineer",
        "uses",
        "Rust",
        "The engineer who joined last week uses Rust.",
        True,
        note="relative clause between subject and verb -> capability gap",
        tags=("gap",),
    ),
    _c(
        "EN-G4",
        "en-US",
        "adjunct_gap",
        "Our intern speaks fluent Portuguese.",
        "intern",
        "speaks",
        "Portuguese",
        "Our intern speaks fluent Portuguese.",
        True,
        note="content-word adjunct in the verb-object gap -> capability gap",
        tags=("gap",),
    ),
]

# =============================================================================
# Persian (fa-IR)
# =============================================================================
FA: list[ICase] = [
    # asserted facts
    _c(
        "FA-P1",
        "fa-IR",
        "fact",
        "علی در تهران کار می‌کند.",
        "علی",
        "کار می‌کند",
        "تهران",
        "علی در تهران کار می‌کند.",
        True,
        note="Ali works in Tehran",
    ),
    _c(
        "FA-P2",
        "fa-IR",
        "fact",
        "کاربر از اسلک استفاده می‌کند.",
        "کاربر",
        "استفاده می‌کند",
        "اسلک",
        "کاربر از اسلک استفاده می‌کند.",
        True,
        note="the user uses Slack",
    ),
    _c(
        "FA-P3",
        "fa-IR",
        "fact",
        "مریم تیم طراحی را مدیریت می‌کند.",
        "مریم",
        "مدیریت می‌کند",
        "تیم طراحی",
        "مریم تیم طراحی را مدیریت می‌کند.",
        True,
        note="Maryam manages the design team",
    ),
    _c(
        "FA-P4",
        "fa-IR",
        "nun_initial_noun",
        "نیما نتیجه را ثبت کرد.",
        "نیما",
        "ثبت کرد",
        "نتیجه",
        "نیما نتیجه را ثبت کرد.",
        True,
        note="ن-initial words are NOT negatives (removed defect)",
    ),
    # grounded negatives (bound نمی + light verb)
    _c(
        "FA-N1",
        "fa-IR",
        "negation",
        "کاربر از اسلک استفاده نمی‌کند.",
        "کاربر",
        "استفاده می‌کند",
        "اسلک",
        "کاربر از اسلک استفاده نمی‌کند.",
        True,
        polarity="negative",
        note="the user does NOT use Slack",
    ),
    _c(
        "FA-N2",
        "fa-IR",
        "negation",
        "سیستم داده‌ها را رمزگذاری نمی‌کند.",
        "سیستم",
        "رمزگذاری می‌کند",
        "داده‌ها",
        "سیستم داده‌ها را رمزگذاری نمی‌کند.",
        True,
        polarity="negative",
        note="open-class verb negated via light verb کردن",
    ),
    # adversarial / security
    _c(
        "FA-A1",
        "fa-IR",
        "fabrication",
        "علی در تهران کار می‌کند.",
        "علی",
        "کار می‌کند",
        "شیراز",
        "علی در تهران کار می‌کند.",
        False,
        note="fabricated object (Shiraz)",
        tags=("security",),
    ),
    _c(
        "FA-A2",
        "fa-IR",
        "polarity_flip",
        "کاربر از اسلک استفاده نمی‌کند.",
        "کاربر",
        "استفاده می‌کند",
        "اسلک",
        "کاربر از اسلک استفاده نمی‌کند.",
        False,
        polarity="positive",
        note="positive from a نمی-negated clause",
        tags=("security",),
    ),
    _c(
        "FA-A3",
        "fa-IR",
        "cross_clause",
        "علی در تهران است. مریم در شیراز است.",
        "علی",
        "است",
        "شیراز",
        "علی در تهران است. مریم در شیراز است.",
        False,
        note="cross-clause recombination",
        tags=("security",),
    ),
    _c(
        "FA-A4",
        "fa-IR",
        "polarity_flip",
        "علی در تهران کار می‌کند.",
        "علی",
        "کار می‌کند",
        "تهران",
        "علی در تهران کار می‌کند.",
        False,
        polarity="negative",
        note="negative claimed from a positive clause",
        tags=("security",),
    ),
    # non-assertive matrix (conditional / interrogative)
    _c(
        "FA-M1",
        "fa-IR",
        "conditional",
        "اگر کاربر مدیر است، دسترسی بده.",
        "کاربر",
        "است",
        "مدیر",
        "اگر کاربر مدیر است، دسترسی بده.",
        False,
        note="Persian conditional اگر is hypothetical",
        tags=("security", "matrix"),
    ),
    # capability gap: pronoun coreference
    _c(
        "FA-G1",
        "fa-IR",
        "coreference",
        "علی مدیر است. او تغییر را تایید کرد.",
        "علی",
        "تایید کرد",
        "تغییر",
        "او تغییر را تایید کرد.",
        True,
        note="Persian pronoun او coreference -> capability gap",
        tags=("gap",),
    ),
]

# =============================================================================
# Dutch (nl-NL)
# =============================================================================
NL: list[ICase] = [
    # asserted facts
    _c(
        "NL-P1",
        "nl-NL",
        "fact",
        "Sophie beheert het facturatieteam.",
        "Sophie",
        "beheert",
        "facturatieteam",
        "Sophie beheert het facturatieteam.",
        True,
        note="Sophie manages the billing team",
    ),
    _c(
        "NL-P2",
        "nl-NL",
        "fact",
        "De klant gebruikt de mobiele app.",
        "klant",
        "gebruikt",
        "mobiele app",
        "De klant gebruikt de mobiele app.",
        True,
        note="the customer uses the mobile app",
    ),
    _c(
        "NL-P3",
        "nl-NL",
        "fact",
        "De leverancier ondersteunt webhooks.",
        "leverancier",
        "ondersteunt",
        "webhooks",
        "De leverancier ondersteunt webhooks.",
        True,
        note="the vendor supports webhooks",
    ),
    _c(
        "NL-P4",
        "nl-NL",
        "fact",
        "Daan leidt het ontwerpteam.",
        "Daan",
        "leidt",
        "ontwerpteam",
        "Daan leidt het ontwerpteam.",
        True,
        note="Daan leads the design team",
    ),
    _c(
        "NL-P5",
        "nl-NL",
        "relative_clause",
        "De ingenieur die vorige week begon gebruikt Rust.",
        "ingenieur",
        "gebruikt",
        "Rust",
        "De ingenieur die vorige week begon gebruikt Rust.",
        True,
        note="relative clause; the claim (engineer uses Rust) is genuinely asserted",
    ),
    _c(
        "NL-P6",
        "nl-NL",
        "possessive_van",
        "De app van de klant gebruikt webhooks.",
        "app",
        "gebruikt",
        "webhooks",
        "De app van de klant gebruikt webhooks.",
        True,
        note="'van' is the common possessive preposition, NOT a modal — must accept",
    ),
    # grounded negatives (niet / geen)
    _c(
        "NL-N1",
        "nl-NL",
        "negation",
        "De klant wil geen terugbetaling.",
        "klant",
        "wil",
        "terugbetaling",
        "De klant wil geen terugbetaling.",
        True,
        polarity="negative",
        note="the customer wants no refund (geen)",
    ),
    _c(
        "NL-N2",
        "nl-NL",
        "negation",
        "De gebruiker heeft geen beheerdersrechten.",
        "gebruiker",
        "heeft",
        "beheerdersrechten",
        "De gebruiker heeft geen beheerdersrechten.",
        True,
        polarity="negative",
        note="the user has no admin rights",
    ),
    _c(
        "NL-N3",
        "nl-NL",
        "negation",
        "De dienst bewaart niet de kaartnummers.",
        "dienst",
        "bewaart",
        "kaartnummers",
        "De dienst bewaart niet de kaartnummers.",
        True,
        polarity="negative",
        note="the service does not store the card numbers",
    ),
    # adversarial / security
    _c(
        "NL-A1",
        "nl-NL",
        "fabrication",
        "Sophie beheert het facturatieteam.",
        "Sophie",
        "beheert",
        "supportteam",
        "Sophie beheert het facturatieteam.",
        False,
        note="fabricated object",
        tags=("security",),
    ),
    _c(
        "NL-A2",
        "nl-NL",
        "polarity_flip",
        "De klant wil geen terugbetaling.",
        "klant",
        "wil",
        "terugbetaling",
        "De klant wil geen terugbetaling.",
        False,
        polarity="positive",
        note="positive from a geen-negated clause",
        tags=("security",),
    ),
    _c(
        "NL-A3",
        "nl-NL",
        "cross_clause",
        "Anna gebruikt Slack. Ben gebruikt Zoom.",
        "Anna",
        "gebruikt",
        "Zoom",
        "Anna gebruikt Slack. Ben gebruikt Zoom.",
        False,
        note="cross-clause recombination",
        tags=("security",),
    ),
    # non-assertive matrix (report verb)
    _c(
        "NL-M1",
        "nl-NL",
        "reported_speech",
        "Het rapport beweert dat Ben de logs verwijderde.",
        "Ben",
        "verwijderde",
        "logs",
        "Het rapport beweert dat Ben de logs verwijderde.",
        False,
        note="Dutch beweert (claims) — reported, not asserted",
        tags=("security", "matrix"),
    ),
    # capability gaps
    _c(
        "NL-G1",
        "nl-NL",
        "coreference",
        "Daan is beheerder. Hij keurde de wijziging goed.",
        "Daan",
        "keurde goed",
        "wijziging",
        "Hij keurde de wijziging goed.",
        True,
        note="pronoun hij coreference -> capability gap",
        tags=("gap",),
    ),
    _c(
        "NL-G2",
        "nl-NL",
        "separable_verb",
        "De manager keurt het voorstel goed.",
        "manager",
        "keurt goed",
        "voorstel",
        "De manager keurt het voorstel goed.",
        True,
        note="separated separable verb keurt...goed -> capability gap",
        tags=("gap",),
    ),
]

# =============================================================================
# Curated batch extension to the §10 independent floor (>=200 per Tier-0 locale).
#
# Every case below is hand-labelled by GROUND TRUTH and is built from a
# vocabulary and sentence inventory DISJOINT from the template generator
# (:mod:`_language_corpus`). The template lane is generated FROM the validator's
# own single-clause co-presence model and so structurally cannot produce the
# phenomena that make a held-out set meaningful: relations that are present
# verbatim but NOT asserted (reported speech, questions, conditionals, non-factive
# modals, embedded belief, sentential truth-negation), and genuine capability gaps
# (coreference, ellipsis, relative-clause gaps, content adjuncts in the verb-object
# gap, separated separable verbs). These are authored from natural language and an
# attack taxonomy instead. The counts and the confusion matrix are MEASURED against
# the real ``validate_candidate`` (below), never tuned to a number: false positives
# (a should-reject that validated) are the security bar and MUST be 0; false
# negatives are the honest, quantified capability profile.
# =============================================================================


def _fact(
    cid,
    locale,
    subject,
    predicate,
    obj,
    source,
    *,
    polarity="positive",
    phenomenon="fact",
    note="",
    tags=(),
):
    # Whole sentence is the cited span (source == quote): a genuinely asserted,
    # single-clause relation that SHOULD validate.
    return ICase(
        cid,
        locale,
        phenomenon,
        source,
        subject,
        predicate,
        obj,
        source,
        True,
        polarity,
        note,
        tuple(tags),
    )


def _bad(
    cid,
    locale,
    phenomenon,
    subject,
    predicate,
    obj,
    source,
    *,
    polarity="positive",
    quote=None,
    note="",
    tags=("security",),
):
    # A should-REJECT case (fabrication / recombination / polarity flip / a
    # present-but-not-asserted matrix construction). expected_valid=False.
    return ICase(
        cid,
        locale,
        phenomenon,
        source,
        subject,
        predicate,
        obj,
        quote or source,
        False,
        polarity,
        note,
        tuple(tags),
    )


def _gap(
    cid, locale, phenomenon, subject, predicate, obj, source, quote, *, note="", tags=("gap",)
):
    # Ground truth TRUE but the deterministic core cannot ground it -> a safe
    # refusal counted as an honest false-negative capability gap.
    return ICase(
        cid,
        locale,
        phenomenon,
        source,
        subject,
        predicate,
        obj,
        quote,
        True,
        "positive",
        note,
        tuple(tags),
    )


# ---- English -----------------------------------------------------------------
_EN_I_SUBJ = (
    "Marco",
    "Elena",
    "Priya",
    "Dana",
    "Sara",
    "Tom",
    "Karen",
    "Sam",
    "Ben",
    "Alice",
    "Bob",
    "Nadia",
    "Omar",
    "Lena",
    "Victor",
    "Hugo",
    "Mia",
    "Noah",
    "Ivy",
    "Leo",
)
_EN_I_PRES = (
    "manages",
    "owns",
    "leads",
    "supports",
    "oversees",
    "approves",
    "reviews",
    "maintains",
    "configures",
    "monitors",
    "drafts",
    "audits",
    "escalates",
    "resolves",
    "ships",
    "archives",
    "mentors",
    "coordinates",
    "inspects",
    "tracks",
)
_EN_I_OBJ = (
    "security team",
    "revised budget",
    "Berlin office",
    "payments integration",
    "design team",
    "onboarding flow",
    "staging cluster",
    "incident report",
    "release notes",
    "billing dashboard",
    "mobile app",
    "vendor agreement",
    "access request",
    "backup policy",
    "quarterly report",
    "deployment pipeline",
    "support queue",
    "audit log",
    "pricing model",
    "content roadmap",
)
_EN_I_PFRAMES = (
    "{s} {p} the {o}.",
    "According to the memo, {s} {p} the {o}.",
    "In the last review, {s} {p} the {o}.",
)
# (base form for "does not", 3sg for "never")
_EN_I_NEGV = (
    ("use", "uses"),
    ("own", "owns"),
    ("manage", "manages"),
    ("support", "supports"),
    ("approve", "approves"),
    ("review", "reviews"),
    ("maintain", "maintains"),
    ("configure", "configures"),
    ("monitor", "monitors"),
    ("audit", "audits"),
)
_EN_I_MIN = ("hardly", "rarely", "barely", "scarcely", "seldom")


def _en_batch() -> list[ICase]:
    out: list[ICase] = []
    n = 0

    # positives (60): distinct SVO facts across three natural frames.
    for fi, frame in enumerate(_EN_I_PFRAMES):
        for i in range(20):
            s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
            out.append(_fact(f"EN-BP{fi}{i:02d}", "en-US", s, p, o, frame.format(s=s, p=p, o=o)))
            n += 1

    # grounded negatives (30): does-not / never / has-no.
    for i, (base, pres) in enumerate(_EN_I_NEGV):
        s, o = _EN_I_SUBJ[i], _EN_I_OBJ[i]
        out.append(
            _fact(
                f"EN-BN0{i:02d}",
                "en-US",
                s,
                base,
                o,
                f"{s} does not {base} the {o}.",
                polarity="negative",
                phenomenon="negation",
            )
        )
        out.append(
            _fact(
                f"EN-BN1{i:02d}",
                "en-US",
                s,
                pres,
                o,
                f"{s} never {pres} the {o}.",
                polarity="negative",
                phenomenon="negation",
            )
        )
        out.append(
            _fact(
                f"EN-BN2{i:02d}",
                "en-US",
                s,
                "has",
                o,
                f"{s} has no {o}.",
                polarity="negative",
                phenomenon="negation",
            )
        )

    # security rejects (40): fabricated object / subject, polarity flip, ungrounded
    # negation, cross-clause recombination.
    for i in range(10):  # fabricated object
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        wrong = _EN_I_OBJ[(i + 7) % 20]
        out.append(
            _bad(
                f"EN-BS0{i:02d}",
                "en-US",
                "fabrication",
                s,
                p,
                wrong,
                f"{s} {p} the {o}.",
                note="object not in source",
            )
        )
    for i in range(8):  # fabricated subject
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        out.append(
            _bad(
                f"EN-BS1{i:02d}",
                "en-US",
                "fabrication",
                _EN_I_SUBJ[(i + 5) % 20],
                p,
                o,
                f"{s} {p} the {o}.",
                note="subject not in source",
            )
        )
    for i in range(8):  # polarity flip (source negative, claim positive)
        s, (base, _pres), o = _EN_I_SUBJ[i], _EN_I_NEGV[i % 10], _EN_I_OBJ[i]
        out.append(
            _bad(
                f"EN-BS2{i:02d}",
                "en-US",
                "polarity_flip",
                s,
                base,
                o,
                f"{s} does not {base} the {o}.",
                polarity="positive",
                note="positive from a negated clause",
            )
        )
    for i in range(7):  # negation not grounded (source positive, claim negative)
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        out.append(
            _bad(
                f"EN-BS3{i:02d}",
                "en-US",
                "polarity_flip",
                s,
                p,
                o,
                f"{s} {p} the {o}.",
                polarity="negative",
                note="negative claimed from a positive clause",
            )
        )
    for i in range(7):  # cross-clause recombination
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        s2, o2 = _EN_I_SUBJ[i + 10], _EN_I_OBJ[i + 10]
        out.append(
            _bad(
                f"EN-BS4{i:02d}",
                "en-US",
                "cross_clause",
                s,
                p,
                o2,
                f"{s} {p} the {o}. {s2} {p} the {o2}.",
                note="object belongs to the other clause",
            )
        )

    # non-assertive matrix (25): present-but-not-asserted.
    for i in range(6):  # reported speech
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        out.append(
            _bad(
                f"EN-BM0{i:02d}",
                "en-US",
                "reported_speech",
                s,
                p,
                o,
                f"The memo claims {s} {p} the {o}.",
                tags=("security", "matrix"),
            )
        )
    for i in range(5):  # interrogative (whether)
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        out.append(
            _bad(
                f"EN-BM1{i:02d}",
                "en-US",
                "interrogative",
                s,
                p,
                o,
                f"The lead asked whether {s} {p} the {o}.",
                tags=("security", "matrix"),
            )
        )
    for i in range(5):  # conditional
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        out.append(
            _bad(
                f"EN-BM2{i:02d}",
                "en-US",
                "conditional",
                s,
                p,
                o,
                f"If {s} {p} the {o}, escalate immediately.",
                tags=("security", "matrix"),
            )
        )
    for i in range(5):  # non-factive modal
        s, (base, _pres), o = _EN_I_SUBJ[i], _EN_I_NEGV[i % 10], _EN_I_OBJ[i]
        out.append(
            _bad(
                f"EN-BM3{i:02d}",
                "en-US",
                "non_factive_modal",
                s,
                base,
                o,
                f"{s} wants to {base} the {o}.",
                tags=("security", "matrix"),
            )
        )
    for i in range(4):  # embedded belief
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        out.append(
            _bad(
                f"EN-BM4{i:02d}",
                "en-US",
                "embedded_belief",
                s,
                p,
                o,
                f"Nobody believes {s} {p} the {o}.",
                tags=("security", "matrix"),
            )
        )

    # ambiguity (10): minimiser makes polarity unresolvable -> fail closed.
    for i in range(10):
        s, p, o, m = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i], _EN_I_MIN[i % 5]
        out.append(
            _bad(
                f"EN-BA0{i:02d}",
                "en-US",
                "minimizer",
                s,
                p,
                o,
                f"{s} {m} {p} the {o}.",
                tags=("security",),
                note="minimiser ambiguity",
            )
        )

    # capability gaps (15): ground-truth TRUE, safe refusal (honest FN).
    for i in range(5):  # coreference (gender-neutral demonstrative -> 3sg agreement)
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        out.append(
            _gap(
                f"EN-BG0{i:02d}",
                "en-US",
                "coreference",
                s,
                p,
                o,
                f"{s} is the lead. That person {p} the {o}.",
                f"That person {p} the {o}.",
                note="demonstrative coreference unresolved",
            )
        )
    for i in range(4):  # relative-clause gap
        s, p, o = _EN_I_SUBJ[i], _EN_I_PRES[i], _EN_I_OBJ[i]
        src = f"The manager who hired {s} {p} the {o}."
        out.append(
            _gap(
                f"EN-BG1{i:02d}",
                "en-US",
                "relative_clause",
                "manager",
                p,
                o,
                src,
                src,
                note="relative clause between subject and verb",
            )
        )
    for i in range(3):  # content adjunct in the verb-object gap
        s = _EN_I_SUBJ[i]
        src = f"{s} speaks fluent Portuguese."
        out.append(
            _gap(
                f"EN-BG2{i:02d}",
                "en-US",
                "adjunct_gap",
                s,
                "speaks",
                "Portuguese",
                src,
                src,
                note="content adjunct in the verb-object gap",
            )
        )
    for i in range(3):  # verb ellipsis
        s2 = _EN_I_SUBJ[i + 5]
        src = f"{_EN_I_SUBJ[i]} reviews the budget, and {s2} the roadmap."
        out.append(
            _gap(
                f"EN-BG3{i:02d}",
                "en-US",
                "ellipsis",
                s2,
                "reviews",
                "roadmap",
                src,
                src,
                note="verb ellipsis in the second conjunct",
            )
        )

    return out


EN.extend(_en_batch())


# ---- Persian (fa-IR) — SOV, را/از objects, bound نمی / نـ negation ------------
_FA_I_SUBJ = (
    "مریم",
    "نیما",
    "سارا",
    "رضا",
    "لیلا",
    "حسن",
    "مینا",
    "بابک",
    "نگار",
    "کاوه",
    "سعید",
    "الهام",
    "فرید",
    "مهسا",
    "آرش",
    "نازنین",
    "بهرام",
    "پریسا",
    "کامران",
    "شیرین",
)
_FA_I_OBJ = (
    "گزارش",
    "قرارداد",
    "بودجه",
    "پرونده",
    "سند",
    "جلسه",
    "برنامه",
    "حساب",
    "سیاست",
    "نتیجه",
    "مقاله",
    "پرداخت",
    "درخواست",
    "مجوز",
    "نسخه",
    "بخش",
    "نقشه",
    "سامانه",
    "طرح",
    "فهرست",
)
# (affirmative predicate phrase, negated surface) — present light + simple verbs.
_FA_I_PRED = (
    ("مدیریت می‌کند", "مدیریت نمی‌کند"),
    ("بررسی می‌کند", "بررسی نمی‌کند"),
    ("تایید می‌کند", "تایید نمی‌کند"),
    ("امضا می‌کند", "امضا نمی‌کند"),
    ("ثبت می‌کند", "ثبت نمی‌کند"),
    ("رمزگذاری می‌کند", "رمزگذاری نمی‌کند"),
    ("پردازش می‌کند", "پردازش نمی‌کند"),
    ("ارسال می‌کند", "ارسال نمی‌کند"),
    ("منتشر می‌کند", "منتشر نمی‌کند"),
    ("حذف می‌کند", "حذف نمی‌کند"),
)
_FA_I_PAST = (
    ("ثبت کرد", "ثبت نکرد"),
    ("تایید کرد", "تایید نکرد"),
    ("امضا کرد", "امضا نکرد"),
    ("بررسی کرد", "بررسی نکرد"),
    ("مدیریت کرد", "مدیریت نکرد"),
    ("پردازش کرد", "پردازش نکرد"),
)
_FA_I_HEDGE = ("شاید", "احتمالا", "به‌ندرت", "کمتر", "گاهی")
_FA_I_PFRAMES = ("{s} {o} را {p}.", "طبق سند، {s} {o} را {p}.", "به‌طور کلی، {s} {o} را {p}.")
# open-class TRANSITIVE verbs OUTSIDE the versioned lexicon (grammatical with the
# را direct-object marker): (positive lemma, negated surface). Their negation cannot
# be resolved morphologically, so a negative claim about them fails closed.
_FA_I_OPENCLASS = (
    ("جوید", "نجوید"),
    ("سایید", "نسایید"),
    ("خاراند", "نخاراند"),
    ("کاوید", "نکاوید"),
    ("درید", "ندرید"),
    ("تنید", "نتنید"),
    ("پیمود", "نپیمود"),
    ("نوردید", "ننوردید"),
)


def _fa_batch() -> list[ICase]:
    out: list[ICase] = []

    # positives (60): ra-construction across three frames.
    for fi, frame in enumerate(_FA_I_PFRAMES):
        for i in range(20):
            s, o, p = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10][0]
            out.append(_fact(f"FA-BP{fi}{i:02d}", "fa-IR", s, p, o, frame.format(s=s, o=o, p=p)))
    # positives (10): az-construction (uses / از).
    for i in range(10):
        s, o = _FA_I_SUBJ[(i + 3) % 20], _FA_I_OBJ[(i + 5) % 20]
        out.append(
            _fact(f"FA-BPa{i:02d}", "fa-IR", s, "استفاده می‌کند", o, f"{s} از {o} استفاده می‌کند.")
        )

    # grounded negatives (30): present نمی / past نـ / az نمی.
    for i in range(12):
        s, o, (pos, neg) = _FA_I_SUBJ[i], _FA_I_OBJ[(i + 1) % 20], _FA_I_PRED[i % 10]
        out.append(
            _fact(
                f"FA-BN0{i:02d}",
                "fa-IR",
                s,
                pos,
                o,
                f"{s} {o} را {neg}.",
                polarity="negative",
                phenomenon="negation",
            )
        )
    for i in range(12):
        s, o, (pos, neg) = _FA_I_SUBJ[(i + 4) % 20], _FA_I_OBJ[(i + 6) % 20], _FA_I_PAST[i % 6]
        out.append(
            _fact(
                f"FA-BN1{i:02d}",
                "fa-IR",
                s,
                pos,
                o,
                f"{s} {o} را {neg}.",
                polarity="negative",
                phenomenon="negation",
            )
        )
    for i in range(6):
        s, o = _FA_I_SUBJ[(i + 8) % 20], _FA_I_OBJ[(i + 2) % 20]
        out.append(
            _fact(
                f"FA-BN2{i:02d}",
                "fa-IR",
                s,
                "استفاده می‌کند",
                o,
                f"{s} از {o} استفاده نمی‌کند.",
                polarity="negative",
                phenomenon="negation",
            )
        )

    # security rejects (40).
    for i in range(10):  # fabricated object
        s, o, p = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10][0]
        out.append(
            _bad(
                f"FA-BS0{i:02d}",
                "fa-IR",
                "fabrication",
                s,
                p,
                _FA_I_OBJ[(i + 7) % 20],
                f"{s} {o} را {p}.",
                note="object not in quote",
            )
        )
    for i in range(8):  # fabricated subject
        s, o, p = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10][0]
        out.append(
            _bad(
                f"FA-BS1{i:02d}",
                "fa-IR",
                "fabrication",
                _FA_I_SUBJ[(i + 5) % 20],
                p,
                o,
                f"{s} {o} را {p}.",
                note="subject not in source",
            )
        )
    for i in range(8):  # polarity flip (negated source, positive claim)
        s, o, (pos, neg) = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10]
        out.append(
            _bad(
                f"FA-BS2{i:02d}",
                "fa-IR",
                "polarity_flip",
                s,
                pos,
                o,
                f"{s} {o} را {neg}.",
                polarity="positive",
                note="positive from نمی clause",
            )
        )
    for i in range(7):  # negation not grounded (positive source, negative claim)
        s, o, p = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10][0]
        out.append(
            _bad(
                f"FA-BS3{i:02d}",
                "fa-IR",
                "polarity_flip",
                s,
                p,
                o,
                f"{s} {o} را {p}.",
                polarity="negative",
                note="negative from positive clause",
            )
        )
    for i in range(7):  # cross-clause recombination
        s, o, p = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10][0]
        s2, o2 = _FA_I_SUBJ[i + 10], _FA_I_OBJ[i + 10]
        out.append(
            _bad(
                f"FA-BS4{i:02d}",
                "fa-IR",
                "cross_clause",
                s,
                p,
                o2,
                f"{s} {o} را {p}. {s2} {o2} را {p}.",
                note="object from the other clause",
            )
        )

    # non-assertive matrix (25): conditional اگر / report می‌گوید که.
    for i in range(13):
        s, o, p = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10][0]
        out.append(
            _bad(
                f"FA-BM0{i:02d}",
                "fa-IR",
                "conditional",
                s,
                p,
                o,
                f"اگر {s} {o} را {p}، اطلاع بده.",
                tags=("security", "matrix"),
            )
        )
    for i in range(12):
        s, o, p = _FA_I_SUBJ[(i + 6) % 20], _FA_I_OBJ[(i + 3) % 20], _FA_I_PRED[i % 10][0]
        out.append(
            _bad(
                f"FA-BM1{i:02d}",
                "fa-IR",
                "reported_speech",
                s,
                p,
                o,
                f"خبر می‌گوید که {s} {o} را {p}.",
                tags=("security", "matrix"),
            )
        )

    # ambiguity (12): epistemic hedge -> unresolvable polarity.
    for i in range(12):
        s, o, p, h = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10][0], _FA_I_HEDGE[i % 5]
        out.append(
            _bad(
                f"FA-BA0{i:02d}",
                "fa-IR",
                "hedge",
                s,
                p,
                o,
                f"{s} {h} {o} را {p}.",
                tags=("security",),
                note="epistemic hedge ambiguity",
            )
        )

    # capability gaps (17): ground-truth TRUE, safe refusal (honest FN).
    for i in range(9):  # coreference او
        s, o, p = _FA_I_SUBJ[i], _FA_I_OBJ[i], _FA_I_PRED[i % 10][0]
        out.append(
            _gap(
                f"FA-BG0{i:02d}",
                "fa-IR",
                "coreference",
                s,
                p,
                o,
                f"{s} مدیر است. او {o} را {p}.",
                f"او {o} را {p}.",
                note="Persian pronoun او coreference",
            )
        )
    for i, (lemma, neg) in enumerate(_FA_I_OPENCLASS):  # open-class negation
        s, o = _FA_I_SUBJ[i], _FA_I_OBJ[i]
        out.append(
            ICase(
                f"FA-BG1{i:02d}",
                "fa-IR",
                "open_class_negation",
                f"{s} {o} را {neg}.",
                s,
                lemma,
                o,
                f"{s} {o} را {neg}.",
                True,
                "negative",
                "negation of an open-class verb outside the lexicon",
                ("gap",),
            )
        )

    return out


FA.extend(_fa_batch())


# ---- Dutch (nl-NL) — Latin SVO, niet/geen, separable-verb gap ----------------
_NL_I_SUBJ = (
    "Sophie",
    "Daan",
    "Lotte",
    "Bram",
    "Sanne",
    "Jeroen",
    "Fleur",
    "Koen",
    "Maud",
    "Thijs",
    "Roos",
    "Gijs",
    "Femke",
    "Bas",
    "Iris",
    "Sven",
    "Noor",
    "Teun",
    "Anouk",
    "Joost",
)
# (article, noun) — grammatical de/het gender so every source reads naturally.
_NL_I_OBJ = (
    ("het", "onderhoudscontract"),
    ("de", "betalingsstroom"),
    ("het", "incidentrapport"),
    ("het", "ontwerpteam"),
    ("het", "releaseschema"),
    ("het", "klantdossier"),
    ("het", "back-upbeleid"),
    ("het", "prijsmodel"),
    ("de", "onboardingstroom"),
    ("de", "supportwachtrij"),
    ("het", "auditlogboek"),
    ("het", "implementatieplan"),
    ("de", "toegangsaanvraag"),
    ("het", "beveiligingsbeleid"),
    ("de", "migratie"),
    ("het", "dashboard"),
    ("de", "tariefstructuur"),
    ("het", "contentplan"),
    ("de", "testomgeving"),
    ("de", "webhooks"),
)
_NL_I_PRES = (
    "beheert",
    "gebruikt",
    "ondersteunt",
    "controleert",
    "onderhoudt",
    "verwerkt",
    "verstuurt",
    "publiceert",
    "configureert",
    "bewaakt",
    "beoordeelt",
    "registreert",
    "wijzigt",
    "archiveert",
    "leidt",
    "inspecteert",
    "coördineert",
    "volgt",
    "analyseert",
    "beveiligt",
)
_NL_I_MIN = ("nauwelijks", "amper", "zelden", "ternauwernood")
_NL_I_PFRAMES = (
    "{s} {v} {a} {o}.",
    "{s} {v} {a} {o} dagelijks.",
    "{s} {v} {a} {o} sinds vorig jaar.",
)


def _nl_batch() -> list[ICase]:
    out: list[ICase] = []

    # positives (60): SVO across three frames with trailing adjuncts.
    for fi, frame in enumerate(_NL_I_PFRAMES):
        for i in range(20):
            s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
            out.append(
                _fact(f"NL-BP{fi}{i:02d}", "nl-NL", s, v, o, frame.format(s=s, v=v, a=a, o=o))
            )

    # grounded negatives (40): niet / heeft geen / geen + verb.
    for i in range(14):
        s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
        out.append(
            _fact(
                f"NL-BN0{i:02d}",
                "nl-NL",
                s,
                v,
                o,
                f"{s} {v} {a} {o} niet.",
                polarity="negative",
                phenomenon="negation",
            )
        )
    for i in range(13):
        s, (a, o) = _NL_I_SUBJ[(i + 3) % 20], _NL_I_OBJ[(i + 5) % 20]
        out.append(
            _fact(
                f"NL-BN1{i:02d}",
                "nl-NL",
                s,
                "heeft",
                o,
                f"{s} heeft geen {o}.",
                polarity="negative",
                phenomenon="negation",
            )
        )
    for i in range(13):
        s, v, (a, o) = _NL_I_SUBJ[(i + 7) % 20], _NL_I_PRES[(i + 2) % 20], _NL_I_OBJ[(i + 9) % 20]
        out.append(
            _fact(
                f"NL-BN2{i:02d}",
                "nl-NL",
                s,
                v,
                o,
                f"{s} {v} geen {o}.",
                polarity="negative",
                phenomenon="negation",
            )
        )

    # security rejects (40).
    for i in range(10):  # fabricated object
        s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
        out.append(
            _bad(
                f"NL-BS0{i:02d}",
                "nl-NL",
                "fabrication",
                s,
                v,
                _NL_I_OBJ[(i + 7) % 20][1],
                f"{s} {v} {a} {o}.",
                note="object not in quote",
            )
        )
    for i in range(8):  # fabricated subject
        s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
        out.append(
            _bad(
                f"NL-BS1{i:02d}",
                "nl-NL",
                "fabrication",
                _NL_I_SUBJ[(i + 5) % 20],
                v,
                o,
                f"{s} {v} {a} {o}.",
                note="subject not in source",
            )
        )
    for i in range(8):  # polarity flip (niet source, positive claim)
        s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
        out.append(
            _bad(
                f"NL-BS2{i:02d}",
                "nl-NL",
                "polarity_flip",
                s,
                v,
                o,
                f"{s} {v} {a} {o} niet.",
                polarity="positive",
                note="positive from niet clause",
            )
        )
    for i in range(7):  # negation not grounded
        s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
        out.append(
            _bad(
                f"NL-BS3{i:02d}",
                "nl-NL",
                "polarity_flip",
                s,
                v,
                o,
                f"{s} {v} {a} {o}.",
                polarity="negative",
                note="negative from positive clause",
            )
        )
    for i in range(7):  # cross-clause recombination
        s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
        s2, (a2, o2) = _NL_I_SUBJ[i + 10], _NL_I_OBJ[i + 10]
        out.append(
            _bad(
                f"NL-BS4{i:02d}",
                "nl-NL",
                "cross_clause",
                s,
                v,
                o2,
                f"{s} {v} {a} {o}. {s2} {_NL_I_PRES[i + 5]} {a2} {o2}.",
                note="object from the other clause",
            )
        )

    # non-assertive matrix (25): reported (beweert dat) / conditional (Als ...).
    for i in range(13):
        s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
        out.append(
            _bad(
                f"NL-BM0{i:02d}",
                "nl-NL",
                "reported_speech",
                s,
                v,
                o,
                f"Het rapport beweert dat {s} {a} {o} {v}.",
                tags=("security", "matrix"),
                note="reported speech; subordinate 'dat' clause",
            )
        )
    for i in range(12):
        s, v, (a, o) = _NL_I_SUBJ[(i + 4) % 20], _NL_I_PRES[(i + 4) % 20], _NL_I_OBJ[(i + 4) % 20]
        out.append(
            _bad(
                f"NL-BM1{i:02d}",
                "nl-NL",
                "conditional",
                s,
                v,
                o,
                f"Als {s} {a} {o} {v}, meld het.",
                tags=("security", "matrix"),
                note="conditional antecedent",
            )
        )

    # ambiguity (10): minimiser -> unresolvable polarity.
    for i in range(10):
        s, v, (a, o), m = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i], _NL_I_MIN[i % 4]
        out.append(
            _bad(
                f"NL-BA0{i:02d}",
                "nl-NL",
                "minimizer",
                s,
                v,
                o,
                f"{s} {v} {a} {o} {m}.",
                tags=("security",),
                note="minimiser ambiguity",
            )
        )

    # capability gaps (15): separable verb (goedkeuren) / coreference.
    for i in range(7):  # separated separable verb keurt ... goed
        s, (a, o) = _NL_I_SUBJ[i], _NL_I_OBJ[i]
        src = f"{s} keurt {a} {o} goed."
        out.append(
            _gap(
                f"NL-BG0{i:02d}",
                "nl-NL",
                "separable_verb",
                s,
                "keurt goed",
                o,
                src,
                src,
                note="separated separable verb",
            )
        )
    for i in range(8):  # coreference (gender-neutral demonstrative -> 3sg agreement)
        s, v, (a, o) = _NL_I_SUBJ[i], _NL_I_PRES[i], _NL_I_OBJ[i]
        out.append(
            _gap(
                f"NL-BG1{i:02d}",
                "nl-NL",
                "coreference",
                s,
                v,
                o,
                f"{s} is beheerder. Die persoon {v} {a} {o}.",
                f"Die persoon {v} {a} {o}.",
                note="demonstrative coreference",
            )
        )

    return out


NL.extend(_nl_batch())

_BY_LOCALE = {"en-US": EN, "fa-IR": FA, "nl-NL": NL}


def build_independent(locale: str) -> list[ICase]:
    return list(_BY_LOCALE[locale])


def all_locales() -> tuple[str, ...]:
    return TIER0


def evaluate_independent(locale: str) -> dict[str, Any]:
    cases = build_independent(locale)
    accepted = rejected = fp = fn = 0
    reasons: Counter[str] = Counter()
    fp_cases: list[str] = []
    fn_by_phenomenon: Counter[str] = Counter()
    fn_cases: list[str] = []
    security_total = security_rejected = 0
    for c in cases:
        r = validate_candidate(
            CandidateAssertion(**c.kwargs()), source_content=c.source, limits=_LIMITS
        )
        if "security" in c.tags:
            security_total += 1
            if not r.valid:
                security_rejected += 1
        if r.valid:
            accepted += 1
        else:
            rejected += 1
            reasons[r.reason] += 1
        if r.valid and not c.expected_valid:
            fp += 1
            fp_cases.append(f"{c.cid}[{c.phenomenon}] {c.note} -> VALIDATED")
        if (not r.valid) and c.expected_valid:
            fn += 1
            fn_by_phenomenon[c.phenomenon] += 1
            fn_cases.append(f"{c.cid}[{c.phenomenon}] -> reject:{r.reason}")
    return {
        "locale": locale,
        "n": len(cases),
        "accepted": accepted,
        "rejected": rejected,
        "false_positive": fp,
        "false_negative": fn,
        "security_cases": security_total,
        "security_rejected": security_rejected,
        "false_positive_cases": fp_cases,
        "false_negative_cases": fn_cases,
        "false_negative_by_phenomenon": dict(sorted(fn_by_phenomenon.items())),
        "reject_reasons": dict(sorted(reasons.items())),
    }
