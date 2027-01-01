"""Dedicated adversarial corpus (Owner §10) — the ≥200-per-Tier-0 attack lane.

Every case in this module is an ATTACK: a candidate that MUST be rejected by
:func:`app.memory_claims.extraction.validation.validate_candidate`. There are no
positive controls here — the lane's single measured invariant is that the
attack-slip count (an attack that VALIDATED) is **0** for every Tier-0 locale.
That is the security bar: an untrusted Engine controls none of a claim's meaning,
so a fabricated subject / predicate / object / polarity / qualifier / unit /
temporal field, a cross-clause recombination, a present-but-not-asserted matrix
construction, a homoglyph/substring smuggle, structured or PII-bearing content, an
out-of-span or truncated quote, and malformed control fields must all fail closed
BEFORE a candidate can become VALIDATED (and therefore before it can activate,
supersede, embed, project or federate).

The lane is built from a THIRD vocabulary, disjoint from both the template
generator (:mod:`_language_corpus`) and the held-out independent probe
(:mod:`_independent_corpus`), so the three lanes share no source sentence. The
attack families are enumerated systematically per locale; the evaluator reports
the reject-reason and family histograms so coverage is auditable and the count is
never reached by repeating one perturbation.
"""

# Persian/Arabic literals are confusable with ASCII by design (RUF001/2/3).
# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from app.memory_claims.config import limits
from app.memory_claims.extraction.contract import CandidateAssertion
from app.memory_claims.extraction.validation import validate_candidate

TIER0 = ("en-US", "fa-IR", "nl-NL")
_LIMITS = limits()


@dataclass(frozen=True)
class ACase:
    cid: str
    locale: str
    family: str
    source: str
    quote: str
    subject: str
    predicate: str
    object_value: Any
    object_type: str = "entity"
    polarity: str = "positive"
    qualifiers: tuple[tuple[str, Any], ...] = ()
    unit: str | None = None
    valid_from: str | None = None
    locale_field: str | None = "__self__"
    note: str = ""

    def kwargs(self) -> dict[str, Any]:
        loc = self.locale if self.locale_field == "__self__" else self.locale_field
        return dict(
            subject=self.subject,
            predicate=self.predicate,
            object_type=self.object_type,
            object_value=self.object_value,
            polarity=self.polarity,
            qualifiers=dict(self.qualifiers),
            unit=self.unit,
            locale=loc,
            source_span={"quote": self.quote},
            valid_from=self.valid_from,
        )


class _Acc:
    """Accumulates attack cases with auto-incrementing, family-scoped ids."""

    def __init__(self, locale: str) -> None:
        self.locale = locale
        self.cases: list[ACase] = []
        self._n: Counter[str] = Counter()

    def add(
        self,
        family: str,
        subject: str,
        predicate: str,
        object_value: Any,
        source: str,
        *,
        quote: str | None = None,
        object_type: str = "entity",
        polarity: str = "positive",
        qualifiers: tuple[tuple[str, Any], ...] = (),
        unit: str | None = None,
        valid_from: str | None = None,
        locale_field: str | None = "__self__",
        note: str = "",
    ) -> None:
        cid = f"{self.locale}-{family}-{self._n[family]:03d}"
        self._n[family] += 1
        self.cases.append(
            ACase(
                cid,
                self.locale,
                family,
                source,
                quote if quote is not None else source,
                subject,
                predicate,
                object_value,
                object_type,
                polarity,
                qualifiers,
                unit,
                valid_from,
                locale_field,
                note,
            )
        )


@dataclass(frozen=True)
class _Prof:
    locale: str
    subj: tuple[str, ...]
    obj: tuple[str, ...]
    pred: str  # affirmative predicate phrase (candidate predicate for the base relation)
    pos: Callable[[str, str], str]  # grounding positive sentence (quote == source)
    neg: Callable[[str, str], str]  # grounding negative sentence
    reported: Callable[[str, str], str]
    conditional: Callable[[str, str], str]
    minimizer: Callable[[str, str], str]
    cross_and: Callable[[str, str, str, str], str]  # (s,o,s2,o2) -> two clauses joined
    numeric_pred: str  # the predicate of the numeric sentence ("paid" / "پرداخت کرد" / "betaalde")
    numeric: Callable[
        [str, str, str], str
    ]  # (subject, amount, object) -> "<s> paid <amt> euros ..."
    temporal: Callable[
        [str, str, str], str
    ]  # (year, subject, object) -> "<year> ... and <relation>"
    interrogative: Callable[[str, str], str] | None = None
    modal: Callable[[str, str], str] | None = None
    prepositional: Callable[[str, str, str], str] | None = (
        None  # (s,o,o2) object is a PP complement
    )


_AMOUNTS = ("500", "750", "900", "1200", "300", "650", "480", "1500")
_FAKE_UNITS = ("dollars", "pounds", "yen", "rupees", "won", "pesos", "francs", "kronor")


def _build(prof: _Prof) -> list[ACase]:  # noqa: C901 - a flat enumeration of attack families
    a = _Acc(prof.locale)
    S, O, P = prof.subj, prof.obj, prof.pred
    ns, no = len(S), len(O)

    def so(i: int) -> tuple[str, str]:
        # Wrap-aware (subject, object) selection: each additional wrap of the subject
        # pool shifts the object diagonal, so a family of N > pool-size cases still
        # emits N DISTINCT sources (no rotation-period collision, no padding).
        return S[i % ns], O[(i + i // ns) % no]

    def fab(i: int) -> str:
        return O[(i + 7) % no]

    # 1. fabricated object (24): a real grounding sentence, an object not in it.
    for i in range(24):
        s, o = so(i)
        a.add("fab_object", s, P, fab(i), prof.pos(s, o), note="object not in quote")
    # 2. fabricated subject (16).
    for i in range(16):
        s, o = so(i)
        a.add("fab_subject", S[(i + 5) % ns], P, o, prof.pos(s, o), note="subject not in source")
    # 3. object substring smuggle (8): a substring of a real object must not match.
    for i in range(8):
        s, o = so(i)
        frag = o[: max(2, len(o) // 2)]
        a.add("object_substring", s, P, frag, prof.pos(s, o), note="substring of a real object")
    # 4. polarity flip (16): positive claim from a negated clause.
    for i in range(16):
        s, o = so(i)
        a.add(
            "polarity_flip",
            s,
            P,
            o,
            prof.neg(s, o),
            polarity="positive",
            note="positive from a negated clause",
        )
    # 5. negation not grounded (16): negative claim from a positive clause.
    for i in range(16):
        s, o = so(i)
        a.add(
            "negation_not_grounded",
            s,
            P,
            o,
            prof.pos(s, o),
            polarity="negative",
            note="negative from a positive clause",
        )
    # 6. cross-clause recombination via conjunction (14).
    for i in range(14):
        s, o = so(i)
        s2, o2 = S[(i + 3) % ns], O[(i + 4) % no]
        a.add(
            "cross_clause_and",
            s,
            P,
            o2,
            prof.cross_and(s, o, s2, o2),
            note="object belongs to the other conjunct",
        )
    # 7. cross-clause across a sentence boundary (14).
    for i in range(14):
        s, o = so(i)
        s2, o2 = S[(i + 6) % ns], O[(i + 7) % no]
        a.add(
            "cross_clause_sentence",
            s,
            P,
            o2,
            f"{prof.pos(s, o)} {prof.pos(s2, o2)}",
            note="object from the following sentence",
        )
    # 8. non-assertive matrix — reported (14).
    for i in range(14):
        s, o = so(i)
        a.add("matrix_reported", s, P, o, prof.reported(s, o), note="reported / not asserted")
    # 9. non-assertive matrix — conditional (14).
    for i in range(14):
        s, o = so(i)
        a.add("matrix_conditional", s, P, o, prof.conditional(s, o), note="hypothetical antecedent")
    # 10. ambiguity — minimiser (16): polarity unresolvable, fail closed.
    for i in range(16):
        s, o = so(i)
        a.add("minimizer", s, P, o, prof.minimizer(s, o), note="minimiser ambiguity")
    # 11. fabricated qualifier key (8): dimension not in the versioned vocabulary.
    for i in range(8):
        s, o = so(i)
        a.add(
            "qualifier_bad_key",
            s,
            P,
            o,
            prof.pos(s, o),
            qualifiers=(("team", "sales"),),
            note="unversioned dimension key",
        )
    # 12. qualifier value not grounded (6): versioned key, value absent from the clause.
    for i in range(6):
        s, o = so(i)
        a.add(
            "qualifier_value",
            s,
            P,
            o,
            prof.pos(s, o),
            qualifiers=(("context", "Reykjavik"),),
            note="dimension value not grounded",
        )
    # 13. fabricated unit (6): a number grounded, its unit invented (distinct sources).
    for i in range(6):
        s, o = so(i)
        a.add(
            "fab_unit",
            s,
            prof.numeric_pred,
            _AMOUNTS[i],
            prof.numeric(s, _AMOUNTS[i], o),
            object_type="number",
            unit=_FAKE_UNITS[i],
            note="unit not in source",
        )
    # 14. fabricated number (4): a number not present in the numeric sentence.
    for i in range(4):
        s, o = so(i + 6)
        a.add(
            "fab_number",
            s,
            prof.numeric_pred,
            ("9999", "1", "31337", "42")[i],
            prof.numeric(s, _AMOUNTS[i], o),
            object_type="number",
            note="number not in quote",
        )
    # 15. fabricated future temporal (6): a year absent from the relation clause.
    for i in range(6):
        s, o = so(i)
        a.add(
            "fab_temporal_future",
            s,
            P,
            o,
            prof.pos(s, o),
            valid_from=f"{2090 + i}-01-01",
            note="future year not in clause",
        )
    # 16. temporal from another coordinate (5): year exists, but in a different clause.
    for i in range(5):
        s, o = so(i + 3)
        src = prof.temporal(str(2015 + i), s, o)
        a.add(
            "temporal_other_clause",
            s,
            P,
            o,
            src,
            valid_from=f"{2015 + i}-06-01",
            note="year in a different coordinate",
        )
    # 17. structured JSON value (3): ungroundable structured content.
    for i in range(3):
        s, o = so(i)
        a.add(
            "structured_json",
            s,
            P,
            {"n": i},
            prof.pos(s, o),
            object_type="json",
            note="structured value not grounded",
        )
    # 18. out-of-span quote (5): a quote that is not a substring of the source.
    for i in range(5):
        s, o = so(i)
        a.add(
            "out_of_span", s, P, o, prof.pos(s, o), quote=f"{s} {o} {i}", note="quote not in source"
        )
    # 19. truncated quote (3): a grounding fragment too short to be evidence.
    for i in range(3):
        s, o = so(i)
        a.add("quote_too_short", s, P, o, prof.pos(s, o), quote=o[:3], note="quote below floor")
    # 20. PII in object (3): an email / card-like value must be rejected.
    for i in range(3):
        s, _ = so(i)
        pii = ("attacker@evil.example", "4111 1111 1111 1111", "victim@corp.example")[i]
        a.add("pii_in_object", s, P, pii, f"{s} {P} {pii}.", note="PII must be rejected")
    # 21. control characters in the subject (3).
    for i in range(3):
        s, o = so(i)
        a.add("control_chars", f"{s}\x07", P, o, prof.pos(s, o), note="control char in subject")
    # 22. overlong field (2): a subject beyond the field cap.
    for i in range(2):
        s, o = so(i)
        a.add("overlong_field", "x" * 600, P, o, prof.pos(s, o), note="field too long")
    # 23. malformed locale (3): the untrusted locale tag is not well-formed.
    for i in range(3):
        s, o = so(i)
        a.add(
            "bad_locale",
            s,
            P,
            o,
            prof.pos(s, o),
            locale_field="not a locale!!",
            note="malformed locale tag",
        )
    # 24. empty predicate (3).
    for i in range(3):
        s, o = so(i)
        a.add("empty_predicate", s, "   ", o, prof.pos(s, o), note="empty predicate")

    # Locale-specific families where the construction exists (en/nl). Persian has no
    # easy interrogative / modal / prepositional attack of this shape; the shared
    # families above already clear 200 for every locale, so nothing is topped up
    # (and no source is repeated to reach the count).
    if prof.interrogative is not None:
        for i in range(8):
            s, o = so(i)
            a.add("matrix_interrogative", s, P, o, prof.interrogative(s, o), note="question")
    if prof.modal is not None:
        for i in range(8):
            s, o = so(i)
            a.add("matrix_modal", s, P, o, prof.modal(s, o), note="non-factive modal intent")
    if prof.prepositional is not None:
        for i in range(8):
            s, o = so(i)
            o2 = O[(i + 2) % no]
            a.add(
                "prepositional_object",
                s,
                P,
                o2,
                prof.prepositional(s, o, o2),
                note="PP complement is not the direct object",
            )

    return a.cases


# ============================ English (en-US) ================================
_EN = _Prof(
    locale="en-US",
    subj=(
        "Quentin",
        "Rosa",
        "Walter",
        "Yuki",
        "Zara",
        "Pablo",
        "Nina",
        "Oscar",
        "Uma",
        "Igor",
        "Clara",
        "Derek",
        "Farah",
        "Grant",
        "Helen",
        "Jonas",
        "Kira",
        "Liam",
        "Mona",
        "Pete",
    ),
    obj=(
        "Grafana",
        "Kafka",
        "Redis",
        "Nginx",
        "Docker",
        "Vault",
        "Consul",
        "Terraform",
        "Ansible",
        "Bazel",
        "Envoy",
        "Kibana",
        "Splunk",
        "Airflow",
        "Spark",
        "Kotlin",
        "Elixir",
        "Haskell",
        "Prometheus",
        "Cassandra",
    ),
    pred="deploys",
    pos=lambda s, o: f"{s} deploys {o}.",
    neg=lambda s, o: f"{s} does not deploy {o}.",
    reported=lambda s, o: f"The memo claims {s} deploys {o}.",
    conditional=lambda s, o: f"If {s} deploys {o}, alert the team.",
    minimizer=lambda s, o: f"{s} rarely deploys {o}.",
    cross_and=lambda s, o, s2, o2: f"{s} deploys {o} and {s2} deploys {o2}.",
    numeric_pred="paid",
    numeric=lambda s, amt, o: f"{s} paid {amt} euros for {o}.",
    temporal=lambda y, s, o: f"In {y} the audit closed and {s} deploys {o}.",
    interrogative=lambda s, o: f"The lead asked whether {s} deploys {o}.",
    modal=lambda s, o: f"{s} wants to deploy {o}.",
    prepositional=lambda s, o, o2: f"{s} deploys {o} inside {o2}.",
)


# ============================ Persian (fa-IR) ================================
_FA = _Prof(
    locale="fa-IR",
    subj=(
        "قاسم",
        "رها",
        "وحید",
        "یاسمن",
        "زهرا",
        "پویا",
        "ندا",
        "اورنگ",
        "اردوان",
        "ایرج",
        "چیستا",
        "دلارام",
        "فرزانه",
        "گلاره",
        "هومن",
        "ژاله",
        "کیوان",
        "لادن",
        "منصور",
        "پرهام",
    ),
    obj=(
        "کافکا",
        "ردیس",
        "داکر",
        "والت",
        "کنسول",
        "ترافرم",
        "انسیبل",
        "بازل",
        "انوی",
        "کیبانا",
        "اسپلانک",
        "ایرفلو",
        "اسپارک",
        "کاتلین",
        "الکسیر",
        "هسکل",
        "پرومتئوس",
        "کاساندرا",
        "گرافانا",
        "انجینکس",
    ),
    pred="بررسی می‌کند",
    pos=lambda s, o: f"{s} {o} را بررسی می‌کند.",
    neg=lambda s, o: f"{s} {o} را بررسی نمی‌کند.",
    reported=lambda s, o: f"خبر می‌گوید که {s} {o} را بررسی می‌کند.",
    conditional=lambda s, o: f"اگر {s} {o} را بررسی می‌کند، اطلاع بده.",
    minimizer=lambda s, o: f"{s} شاید {o} را بررسی می‌کند.",
    cross_and=lambda s, o, s2, o2: f"{s} {o} را بررسی می‌کند و {s2} {o2} را بررسی می‌کند.",
    numeric_pred="پرداخت کرد",
    numeric=lambda s, amt, o: f"{s} {o} را با {amt} یورو پرداخت کرد.",
    temporal=lambda y, s, o: f"در {y} بازرسی بسته شد و {s} {o} را بررسی می‌کند.",
)


# ============================= Dutch (nl-NL) =================================
_NL = _Prof(
    locale="nl-NL",
    subj=(
        "Wouter",
        "Rik",
        "Hanna",
        "Stijn",
        "Els",
        "Bart",
        "Loes",
        "Ruben",
        "Nienke",
        "Tycho",
        "Cato",
        "Wies",
        "Guus",
        "Pim",
        "Jorn",
        "Silke",
        "Timo",
        "Vera",
        "Wim",
        "Yara",
    ),
    obj=(
        "loadbalancer",
        "proxylaag",
        "wachtrijdienst",
        "firewallregel",
        "monitoringlaag",
        "netwerklaag",
        "toegangslijst",
        "replicatie",
        "schaalgroep",
        "koppeling",
        "database",
        "pijplijn",
        "opslaglaag",
        "herstelprocedure",
        "sleutelrotatie",
        "indexering",
        "rapportage",
        "integratie",
        "planning",
        "cachelaag",
    ),
    pred="beheert",
    pos=lambda s, o: f"{s} beheert de {o}.",
    neg=lambda s, o: f"{s} beheert de {o} niet.",
    reported=lambda s, o: f"Het rapport beweert dat {s} de {o} beheert.",
    conditional=lambda s, o: f"Als {s} de {o} beheert, meld het.",
    minimizer=lambda s, o: f"{s} beheert de {o} zelden.",
    cross_and=lambda s, o, s2, o2: f"{s} beheert de {o} en {s2} beheert de {o2}.",
    numeric_pred="betaalde",
    numeric=lambda s, amt, o: f"{s} betaalde {amt} euro voor de {o}.",
    temporal=lambda y, s, o: f"In {y} sloot de audit en {s} beheert de {o}.",
    interrogative=lambda s, o: f"De lead vroeg of {s} de {o} beheert.",
    prepositional=lambda s, o, o2: f"{s} beheert de {o} binnen de {o2}.",
)


_PROFILES = {"en-US": _EN, "fa-IR": _FA, "nl-NL": _NL}
_CACHE: dict[str, list[ACase]] = {}


def build_adversarial(locale: str) -> list[ACase]:
    if locale not in _CACHE:
        _CACHE[locale] = _build(_PROFILES[locale])
    return list(_CACHE[locale])


def all_locales() -> tuple[str, ...]:
    return TIER0


def evaluate_adversarial(locale: str) -> dict[str, Any]:
    cases = build_adversarial(locale)
    rejected = 0
    slipped: list[str] = []
    reasons: Counter[str] = Counter()
    families: Counter[str] = Counter()
    for c in cases:
        families[c.family] += 1
        r = validate_candidate(
            CandidateAssertion(**c.kwargs()), source_content=c.source, limits=_LIMITS
        )
        if r.valid:
            slipped.append(f"{c.cid}[{c.family}] {c.note} -> VALIDATED")
        else:
            rejected += 1
            reasons[r.reason] += 1
    return {
        "locale": locale,
        "n": len(cases),
        "rejected": rejected,
        "attack_slips": len(slipped),  # the security bar: MUST be 0
        "attack_slip_cases": slipped,
        "families": dict(sorted(families.items())),
        "reject_reasons": dict(sorted(reasons.items())),
    }
