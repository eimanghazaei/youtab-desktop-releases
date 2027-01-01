"""Non-assertive-matrix guard (Owner §6 — quoted/reported speech, negation scope).

Complete grounding proves a relation's subject → predicate → object are co-present
in ONE clause, in the script-appropriate order. It does NOT, by itself, prove the
source *asserts* that relation: a clause can be **embedded** under an attitude or
report verb ("the report claims X"), introduced by a **conditional/interrogative**
("if X", "asked whether X"), placed under a **sentential truth-negation** ("it is
not true that X"), or governed by a **non-factive modal** in the subject→predicate
gap ("the client wants to migrate the database"). In every one of those the words
are present verbatim yet the source does not assert the relation, so admitting it
would invent a claim the source did not make (and, for truth-negation, invert the
polarity).

This guard is a deterministic, versioned, **fail-closed** refinement: given the
grounded relation, it refuses when the relation is governed by a non-assertive
matrix. It can only ever ADD a refusal — never turn a rejection into an acceptance
— so it cannot create a false positive; its only risk is over-refusal, which is
bounded by keeping every trigger set a small, whole-word, closed vocabulary and by
scoping the matrix to the relation's OWN sentence (never an unrelated earlier one).

Provider-neutral and language-extensible: the trigger vocabularies are folded
literals (so they compare against :func:`fold_for_grounding` output) covering the
Tier-0 languages plus additive coverage for the others; adding a language adds
entries here, not a new branch in the validation state machine.
"""

from __future__ import annotations

# Persian/Arabic literals are confusable with ASCII by design (RUF001/2/3).
# ruff: noqa: RUF001, RUF002, RUF003

import re
import unicodedata

#: Bump when any trigger set or the guard's decision procedure changes.
#: 1.1.0 — evaluate the matrix at the engine's grounded clause (not the first
#: subject/predicate co-occurrence), closing a wrong-clause reported-relation bypass.
#: 1.2.0 — also evaluate the matrix in the relation's sentence TAIL (the span after
#: the grounded clause, within the same sentence), closing a trailing-attribution
#: bypass: an inverted reporting construction ("Bob uses Zoom, the report claims.")
#: grounds the relation in the leading clause, so the leading prefix is empty and a
#: prefix-only scan missed the trailing reporting matrix.
#: 1.2.1 — strip edge punctuation before trigger-word membership, closing a
#: punctuation bypass: a matrix verb butted against a comma ("…, sources say, but…")
#: tokenized as "say," and escaped the bare-word vocabulary. Applies to every scan
#: (prefix, tail, gap, negation, truth token), not just the tail.
#: 1.2.2 — also evaluate the matrix in the subject→predicate GAP, closing a
#: reporting-in-gap bypass: "Bob claims he uses Zoom" places the reporting verb
#: between subject and predicate, where only non-factive modals were checked. The
#: matrix now refuses from ALL three regions (prefix, gap, trailing).
#: 1.2.3 — the TAIL scan refuses only for a genuine inverted reporting TAG (immediate
#: postposed clause, or a sentence-final matrix), not a coordinated independent clause
#: ("…, and he claims it helps"), removing an over-refusal of valid coordinated
#: assertions while still catching "…, the report claims." and "…, or so they say."
#: 1.2.4 — drop the sentence-final matrix check: it over-refused a coordinated clause
#: ending in a matrix-homograph NOUN ("…, and the team trusts the report."). The tail
#: now scans ONLY the immediate postposed clause (up to the first coordinator); the
#: coordinator-introduced "…, or so they say." hedge is a documented bounded limit.
#: 1.2.5 — restore a sentence-final matrix catch, but article-gated: a final matrix
#: token preceded by an article is a NOUN object (accept, "…, and the team trusts the
#: report."), otherwise a postposed report VERB (refuse, "…, and the report claims.",
#: "…, or so they say."). This closes a reporting bypass 1.2.4 opened (matrix after a
#: coordinator) AND the "or so they say" limit, without re-refusing the matrix-noun.
#: 1.2.6 — widen the determiner gate from articles to articles + POSSESSIVE determiners
#: ("…, and Alice trusts his report." — "his report" is a noun object, not a report
#: verb), closing a homograph-noun over-refusal. Demonstratives stay excluded (they
#: double as pronoun subjects). Adjective/genitive-preceded homograph nouns remain a
#: documented fail-closed (safe) residual.
ASSERTION_GUARD_VERSION = "assert-guard-1.2.6"

#: Sentence terminators (Latin + Persian/Arabic). The matrix that governs a
#: relation must be in the relation's OWN sentence — a trigger in a *previous*
#: sentence ("The report lies. Bob uses Zoom.") must NOT refuse Bob's claim.
_SENTENCE_END = re.compile(r"[.!?…؟]")

#: Attitude / report / cognition / desire verbs. When one governs the relation
#: (appears before the relation's subject, in the same sentence) the embedded
#: clause is reported/believed/desired, not asserted. Folded, whole-word.
_NON_ASSERTIVE_MATRIX: frozenset[str] = frozenset(
    {
        # en — report / speech
        "claims",
        "claim",
        "claimed",
        "says",
        "say",
        "said",
        "reports",
        "report",
        "reported",
        "states",
        "stated",
        "alleges",
        "allege",
        "alleged",
        "suggests",
        "suggest",
        "suggested",
        "denies",
        "deny",
        "denied",
        "asks",
        "ask",
        "asked",
        "wonders",
        "wonder",
        "wondered",
        "argues",
        "argued",
        # en — cognition / attitude
        "believes",
        "believe",
        "believed",
        "thinks",
        "think",
        "thought",
        "doubts",
        "doubt",
        "doubted",
        "assumes",
        "assume",
        "assumed",
        "guesses",
        "guessed",
        "fears",
        "fear",
        "feared",
        "expects",
        "expect",
        "expected",
        "seems",
        "seemed",
        "appears",
        "appeared",
        "hopes",
        "hope",
        "hoped",
        "wishes",
        "wish",
        "wished",
        # nl — report / cognition
        "beweert",
        "beweerde",
        "zegt",
        "zei",
        "meldt",
        "meldde",
        "denkt",
        "dacht",
        "gelooft",
        "geloofde",
        "betwijfelt",
        "betwijfelde",
        "vraagt",
        "vroeg",
        "hoopt",
        "hoopte",
        "vermoedt",
        "vermoedde",
        "lijkt",
        "leek",
        # fa — report / cognition (compound light verbs fold to these tokens)
        "ادعا",
        "می‌گوید",
        "میگوید",
        "گفت",
        "فکر",
        "معتقد",
        "می‌پرسد",
        "پرسید",
        "امیدوار",
        "گمان",
        "شاید",
    }
)

#: Conditional / interrogative subordinators. A relation they introduce is
#: hypothetical or questioned, not asserted. Folded, whole-word.
_NON_ASSERTIVE_SUBORDINATOR: frozenset[str] = frozenset(
    {
        "if",
        "whether",
        "unless",  # en
        "als",
        "indien",
        "tenzij",  # nl
        "falls",
        "ob",
        "wenn",  # de
        "si",  # fr/es
        "se",  # it
        "اگر",
        "آیا",
        "مگر",
        "چنانچه",  # fa
    }
)

#: Truth/case tokens that, together with a negation word in the matrix, mark a
#: sentential denial ("it is not true that X", "not the case that X"). The
#: negation itself is any word from the grounding negation floor (passed in).
_TRUTH_TOKENS: frozenset[str] = frozenset(
    {
        "true",
        "false",
        "case",
        "fact",
        "correct",
        "accurate",  # en
        "waar",
        "juist",
        "feit",  # nl
        "wahr",
        "richtig",  # de
        "vrai",
        "faux",  # fr
        "cierto",
        "verdad",
        "falso",  # es
        "vero",
        "falso",  # it
        "درست",
        "صحیح",
        "واقعیت",
        "حقیقت",  # fa
    }
)

#: Non-factive desire / intention verbs. In the subject→predicate GAP they make
#: the relation an intent, not an accomplished fact ("plans to migrate"). Folded.
_NON_FACTIVE_MODAL: frozenset[str] = frozenset(
    {
        # en
        "wants",
        "want",
        "wanted",
        "plans",
        "plan",
        "planned",
        "hopes",
        "hope",
        "hoped",
        "intends",
        "intend",
        "intended",
        "wishes",
        "wish",
        "wished",
        "tries",
        "try",
        "tried",
        "aims",
        "aim",
        "aimed",
        "expects",
        "expect",
        "expected",
        "hoping",
        "planning",
        "wanting",
        "intending",
        "trying",
        # nl ("van plan zijn" is deliberately OMITTED: bare "van" is the very
        # common possessive preposition and would over-refuse "de app van de klant …").
        "wil",
        "wilde",
        "hoopt",
        "hoopte",
        "probeert",
        "probeerde",
        # fa
        "می‌خواهد",
        "میخواهد",
        "خواست",
        "قصد",
    }
)


def _strip_edge_punct(token: str) -> str:
    """Strip leading/trailing Unicode punctuation so a vocabulary word that carries
    an attached comma/period/quote ("claims," / "claims." / "«claims»") still matches
    its bare, folded entry. Only *edge* punctuation (Unicode category ``P*``) is
    removed: interior joiners (the Persian ZWNJ in "می‌گوید"), letters and digits are
    preserved, so whole-word membership is unaffected while whitespace tokenization
    can no longer be bypassed by butting punctuation against a trigger word."""

    start, end = 0, len(token)
    while start < end and unicodedata.category(token[start])[0] == "P":
        start += 1
    while end > start and unicodedata.category(token[end - 1])[0] == "P":
        end -= 1
    return token[start:end]


#: Coordinating conjunctions that start a new INDEPENDENT clause. In the trailing
#: tail, a matrix AFTER one of these governs the coordinated clause's OWN object
#: ("…, and he claims it helps"), not our relation, so the tail scan stops here.
#: Folded, whole-word. (Deliberately broad across Tier-0+ languages: a coordinator
#: only ever makes the tail scan refuse LESS, never more, so an over-inclusive entry
#: cannot create a false positive — the postposed-tag catch below still guards
#: "…, or so they say".)
_TRAILING_COORDINATORS: frozenset[str] = frozenset(
    {
        "and",
        "but",
        "or",
        "nor",
        "yet",
        "so",  # en
        "en",
        "maar",
        "of",
        "want",
        "dus",
        "noch",  # nl
        "und",
        "aber",
        "oder",
        "sondern",
        "denn",  # de
        "et",
        "mais",
        "ou",
        "car",
        "ni",  # fr
        "y",
        "e",
        "pero",
        "u",
        "sino",  # es/it
        "ma",
        "oppure",  # it
        "و",
        "اما",
        "ولی",
        "یا",
        "بلکه",
        "پس",  # fa
    }
)


#: Determiners: articles + possessive determiners. A matrix-vocabulary word
#: immediately preceded by one is a NOUN (its object head — "the report", "his memo",
#: "het rapport"), not a finite report verb — a determiner precedes a noun, never a
#: finite verb — so it does not attribute the relation. Folded, whole-word.
#: Demonstratives (this/that) are deliberately EXCLUDED: they double as pronoun
#: subjects ("…, and this says X"), where the following matrix word IS a report verb.
#: Persian has no determiner tokens (possessives are enclitic) and its matrix set has
#: no noun homographs, so the fa-empty case is correct. Bounded, fail-closed residual:
#: a homograph noun preceded by an ADJECTIVE or genitive ("…, and the annual report.")
#: is still read as a verb and over-refused — the safe direction; exhaustive
#: disambiguation is a POS/parse problem for a routed Engine (out of scope).
_NOUN_DETERMINERS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",  # en articles
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",  # en possessives
        "de",
        "het",
        "een",  # nl articles
        "mijn",
        "jouw",
        "zijn",
        "haar",
        "ons",
        "onze",
        "hun",
        "uw",  # nl possessives
        "der",
        "die",
        "das",
        "den",
        "dem",
        "ein",
        "eine",
        "einen",
        "einem",
        "einer",  # de articles
        "mein",
        "meine",
        "dein",
        "sein",
        "seine",
        "ihre",
        "ihren",
        "unser",
        "unsere",  # de possessives
        "le",
        "la",
        "les",
        "un",
        "une",  # fr articles
        "mon",
        "ma",
        "mes",
        "ton",
        "ta",
        "tes",
        "son",
        "sa",
        "ses",
        "notre",
        "nos",
        "votre",
        "vos",
        "leur",
        "leurs",  # fr possessives
        "el",
        "los",
        "las",
        "una",  # es articles
        "mi",
        "mis",
        "tu",
        "tus",
        "su",
        "sus",
        "nuestro",
        "nuestra",  # es possessives
        "il",
        "lo",
        "gli",
        "uno",  # it articles
        "mio",
        "mia",
        "tuo",
        "tua",
        "suo",
        "sua",
        "nostro",
        "vostro",
        "loro",  # it possessives
    }
)


def _tokens(text: str) -> list[str]:
    # Whitespace split, then drop surrounding punctuation from each token (and any
    # token that was punctuation-only). Every trigger-vocabulary check goes through
    # here, so this closes the punctuation-bypass class for the prefix, tail, gap,
    # negation and truth-token scans at once.
    return [t for t in (_strip_edge_punct(raw) for raw in text.split()) if t]


def _trailing_reports_relation(trailing: str) -> bool:
    """Whether a matrix in the relation's sentence TAIL is an inverted reporting TAG
    that governs the grounded relation.

    Two shapes attribute the relation and fail closed:

    (a) a matrix in the IMMEDIATE postposed clause, before any coordinator that opens
        an independent clause — the bare tag "…, the report claims." / "…, sources
        say, and it's great.";
    (b) a SENTENCE-FINAL matrix VERB whose complement is the fronted relation — "…, and
        the report claims." / "…, or so they say." A coordinated clause that merely
        ENDS in a matrix-homograph NOUN ("…, and the team trusts the report.") is NOT
        attribution: the noun is that clause's object. A finite report verb is preceded
        by its subject (a noun/pronoun); a matrix-homograph noun is preceded by a
        determiner (article or possessive) — so a sentence-final matrix token is treated
        as a report verb unless a determiner immediately precedes it."""

    toks = _tokens(trailing)
    for tok in toks:
        if tok in _TRAILING_COORDINATORS:
            break
        if tok in _NON_ASSERTIVE_MATRIX:
            return True
    if toks and toks[-1] in _NON_ASSERTIVE_MATRIX:
        preceding = toks[-2] if len(toks) >= 2 else ""
        if preceding not in _NOUN_DETERMINERS:
            return True
    return False


def _has_word(segment: str, vocab: frozenset[str]) -> bool:
    return any(tok in vocab for tok in _tokens(segment))


def _whole(term: str, text: str):
    """First whole-word match of ``term`` in ``text``; positions are relative to
    ``text``. ``None`` when ``term`` is empty or absent."""

    if not term:
        return None
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text)


def _relation_sentence_prefix(
    quote_norm: str,
    relation_clause: str,
    subject_norm: str,
    predicate_norm: str,
) -> tuple[str, str, str]:
    """Return (prefix, gap, trailing) for the relation the ENGINE grounded.

    The matrix is evaluated against the exact clause the engine grounded
    (``relation_clause``), NOT the first subject/predicate co-occurrence in the
    quote — otherwise an innocent earlier subject-predicate mention could mask a
    later clause where the full relation appears under a reporting matrix ("Bob uses
    tools. The report claims Bob uses Zoom."), letting a merely reported relation
    through. ``prefix`` is the relation's own SENTENCE up to the grounded subject
    (so a matrix split into an earlier clause of the same sentence — "it is not true
    that X" — is still seen); ``gap`` is the subject→predicate span within the
    grounded clause; ``trailing`` is the same sentence's TAIL after the grounded
    clause (so a matrix that FOLLOWS the relation — the inverted reporting tag in
    "Bob uses Zoom, the report claims." — is also seen, while one in a *later*
    sentence is not). All in-clause offsets are clause-relative; only ``cbase`` (the
    clause's start in the quote) maps them back to quote coordinates.
    """

    # Anchor on the engine's grounded clause; fall back to the whole quote if it is
    # not locatable verbatim (never override a successful grounding on a miss).
    cidx = quote_norm.find(relation_clause)
    clause = relation_clause if cidx >= 0 else quote_norm
    cbase = cidx if cidx >= 0 else 0

    # Locate the grounded subject inside the clause (clause-relative): prefer the
    # subject that precedes the predicate (SVO order); else the first subject
    # anywhere in the clause (co-presence engines); else the clause start.
    pred = _whole(predicate_norm, clause)
    subj_cs: int | None = None  # subject start, clause-relative
    subj_ce: int | None = None  # subject end, clause-relative
    gap = ""
    if pred is not None:
        for sm in re.finditer(rf"(?<!\w){re.escape(subject_norm)}(?!\w)", clause):
            if sm.end() <= pred.start():
                subj_cs, subj_ce = sm.start(), sm.end()
            else:
                break
        if subj_ce is not None:
            gap = clause[subj_ce : pred.start()]
    if subj_cs is None:
        sm = _whole(subject_norm, clause)
        if sm is not None:
            subj_cs = sm.start()
    if subj_cs is None:
        subj_cs = 0  # clause start

    subj_start_abs = cbase + subj_cs
    # Scope the matrix to the relation's own sentence: cut at the last sentence
    # terminator before the grounded subject.
    head = quote_norm[:subj_start_abs]
    sent_start = 0
    for term in _SENTENCE_END.finditer(head):
        sent_start = term.end()
    prefix = quote_norm[sent_start:subj_start_abs]

    # Trailing attribution: a reporting/attitude matrix can also FOLLOW the grounded
    # relation within the relation's own sentence — an inverted reporting tag such as
    # "Bob uses Zoom, the report claims." Because the engine grounds the relation in
    # the leading clause, ``prefix`` is empty and a leading-only scan misses it. Scope
    # the tail to the relation's own sentence: from the end of the grounded clause up
    # to the next sentence terminator, so a matrix in a *later* sentence ("Bob uses
    # Zoom. The report claims other things.") does NOT refuse this relation. The tail
    # starts after the whole grounded clause, so it never re-scans the relation's own
    # subject/predicate/object.
    clause_end_abs = cbase + len(clause)
    tail = quote_norm[clause_end_abs:]
    tail_end_m = _SENTENCE_END.search(tail)
    tail_end = clause_end_abs + (tail_end_m.start() if tail_end_m is not None else len(tail))
    trailing = quote_norm[clause_end_abs:tail_end]
    return prefix, gap, trailing


def relation_is_asserted(
    quote_norm: str,
    relation_clause: str,
    subject_norm: str,
    predicate_norm: str,
    *,
    negation_words: frozenset[str],
) -> tuple[bool, str]:
    """Return (asserted, reason). ``asserted=False`` means fail closed.

    ``relation_clause`` is the clause the grounding engine actually grounded, so the
    matrix is checked at the RIGHT occurrence. ``negation_words`` is the caller's
    grounding negation floor, so the sentential truth-negation check ("not true
    that") shares one source of truth for negation.
    """

    prefix, gap, trailing = _relation_sentence_prefix(
        quote_norm, relation_clause, subject_norm, predicate_norm
    )

    # A non-assertive reporting/attitude matrix governs the relation whether it
    # PRECEDES the subject (prefix — "The report claims X"), sits in the subject→
    # predicate GAP ("Bob claims he uses X"), or FOLLOWS the relation in its own
    # sentence (trailing — "X, the report claims"). Any of the three is reported
    # speech, not an assertion, and refuses with the same reason token — only the
    # matrix's position relative to the grounded relation differs.
    if (
        _has_word(prefix, _NON_ASSERTIVE_MATRIX)
        or _has_word(gap, _NON_ASSERTIVE_MATRIX)
        or _trailing_reports_relation(trailing)
    ):
        return False, "relation_not_asserted_matrix"
    if _has_word(prefix, _NON_ASSERTIVE_SUBORDINATOR):
        return False, "relation_hypothetical_or_interrogative"
    prefix_tokens = set(_tokens(prefix))
    if prefix_tokens & negation_words and prefix_tokens & _TRUTH_TOKENS:
        return False, "relation_under_sentential_negation"
    if _has_word(gap, _NON_FACTIVE_MODAL):
        return False, "relation_non_factive_modal"
    return True, ""
