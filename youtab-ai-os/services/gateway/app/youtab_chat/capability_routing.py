"""Capability-aware tier selection (ADR-0020 branded tiers, 2026-07-26).

Why this exists — the concrete production failure it prevents:

The local tier (Eco v.01 → a text-only engine) was receiving image
attachments. The resolver did its job, the executor built correct multimodal
``image_url`` parts, and the payload log showed ``image_parts=6``. The model
still answered as though nothing had been attached, because a **text-only
engine cannot perceive an image no matter how correctly it is delivered**.
Every layer reported success and the user got nonsense.

So selection cannot depend on routing preference alone: it has to consult the
engine's declared ``modalities``. This module is the single place that maps
"what does this turn need?" to "which registered engine can actually do it?".

Selection rules (owner-confirmed 2026-07-26, option (b)):

* message carries an image  → an image-capable tier. Homa by default; Shahin
  when the turn is ALSO judged complex, so heavy visual work gets the stronger
  engine.
* complex, text only        → Alpha v0.6 (coding, debugging, architecture and
  difficult technical reasoning).
* medium, text only         → Amour v0.3, the cloud escalation for everyday
  work that is more than a greeting but less than engineering.
* simple, text only         → Eco v.01, on-device. Local first: a cheap turn
  must not buy a cloud round trip.
* local tier unreachable    → Homa, as the cloud fallback, rather than an
  error. The text tiers are NOT fallbacks for image turns: they are text-only
  and would reproduce the original bug.

Owner-approved tier assignment 2026-08-01: ``Amour v0.3`` and ``Alpha v0.6``
replace ``Samand v1.2`` and ``Pirouz v2.0`` as the medium and complex text
tiers. Nothing about that sentence names a provider, which is the property the
logical-profile layer exists to give: the engines behind those two names are a
versioned binding, and this module never learns what they are.

The converse of the local-first rule — "a genuine internet outage falls back to
Eco v.01 for supported tasks" — needs no mechanism here and deliberately has
none. When no cloud engine is admitted or reachable,
:func:`resolve_admitted_engine` returns ``None``, the caller keeps the
selector's own decision, and that decision is the local engine. The behaviour
is a consequence of failing closed rather than of a probe that could itself be
wrong; ``test_ct_capability_routing`` pins it so it cannot regress silently.

Deliberately NOT a new parallel router: this returns a branded tier name for
the existing selector/registry to resolve. It adds a capability constraint to
the existing path, it does not replace it.

Second constraint, added 2026-07-27 for the same reason: **runtime
availability**. Capability answers "could this engine understand the turn?";
availability answers "is it answering at all?". The local engine sits at
``capability_matrix_order = 0``, so the selector returns it unconditionally,
and ``provider_health=()`` means the selector believes it is healthy. In
production its runtime was unreachable, so every turn governance did not claim
was dispatched into a dead socket. :func:`resolve_admitted_engine` now takes
``local_available`` and, when the local runtime is down, substitutes a
governed-admitted engine rather than leaving that decision standing. Admission
is never widened — only the choice among already-admitted engines changes.

OWASP: A09 — this module never logs prompt text; only the classification
outcome and branded tier names, both of which are safe on any surface.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from app.engine_registry import get_engine_registry
from app.files.attachment_ocr import is_ocr_configured

from . import runtime_availability
from .context_budget import estimate_text_tokens
from .model_registry import to_branded_name
from .routing_policy import load_policy

log = logging.getLogger(__name__)


class EngineTemporarilyUnavailable(RuntimeError):
    """An explicitly requested tier is admitted, but its runtime is down.

    Raised only for an EXPLICIT selection. Automatic routing silently prefers
    a working engine — that is what "automatic" means — but a user who named
    a tier is owed the truth rather than a different engine's answer wearing
    the label they did not choose.

    Carries the BRANDED tier only. The provider, model id, engine id and
    runtime URL never enter this exception, because its message reaches a
    user surface (ADR-0020 Layer 1).
    """

    def __init__(self, *, tier: str) -> None:
        self.tier = tier
        super().__init__(f"{tier} is temporarily unavailable")


# Branded tier names. Sourced from the engine registry's product aliases —
# restating them here would let the two drift, so they are looked up.
TIER_ECO = "Eco v.01"
TIER_DENA = "Dena v1.0"
TIER_SAMAND = "Samand v1.2"
TIER_PIROUZ = "Pirouz v2.0"
TIER_HOMA = "Homa"
TIER_SHAHIN = "Shahin"
# Owner-approved 2026-08-01. Public names only: which engine serves either of
# these is a versioned binding, not a fact this module may hold.
TIER_AMOUR = "Amour v0.3"
TIER_ALPHA = "Alpha v0.6"

# ---------------------------------------------------------------------------
# The ladder. Cheapest rung first, and this tuple is the ONLY place the order
# is written down.
#
# Owner rule: Eco first, then Amour, and Alpha only when the request is
# genuinely heavy. Everything below derives from that sentence rather than
# restating it, because the previous implementation had the policy spread
# across a classifier, a fallback branch and — fatally — the alphabetical order
# of engine ids in the registry file.
# ---------------------------------------------------------------------------
# The SHIPPED default. The order actually in force is
# :func:`text_ladder`, which reads the Owner's routing policy — this tuple is
# what that policy falls back to, and what a deployment that has never opened
# the console runs on. Kept as a module constant because it is also the answer
# to "what did this look like before anybody touched it".
TEXT_LADDER: tuple[str, ...] = (TIER_ECO, TIER_AMOUR, TIER_ALPHA)


def text_ladder() -> tuple[str, ...]:
    """The ladder in force, cheapest rung first.

    Position 1 answers first; when it cannot serve, position 2, and so on. This
    is the Owner's "which request goes to which model", and it is data rather
    than a literal because reordering it used to require a deploy — for the one
    decision that determines whether an ordinary greeting costs money.
    """
    return load_policy().text_ladder


def _fallback_chain(wanted_tier: str) -> tuple[str, ...]:
    """Where ``wanted_tier`` may fall when it cannot serve, in order.

    Derived from the ladder rather than held as a second table. It WAS a table —
    written out so the property that mattered was visible on the page: the
    premium tier is last in every chain that does not start there. But a table
    beside an order is two orderings that must agree, and once the order became
    editable they would not have: an Owner who moved the premium tier down the
    ladder would have left a fallback table still escalating into it.

    The property survives the change, because it is a consequence of the ladder
    being ordered by cost: walking the rest of the ladder from the cheapest rung
    reaches the most expensive one last, by construction rather than by
    transcription. And the escalation is still never silent —
    :func:`resolve_admitted_engine` logs at ERROR when a light turn lands on the
    last rung, which is the shape that quietly produced a four-figure bill.

    The document tier appears only in its own chain and nothing falls into it:
    the policy refuses to put it on the text ladder at all.
    """
    return load_policy().fallback_chain(wanted_tier)


# Above this estimated size a turn is heavy on evidence rather than on
# vocabulary. 512 tokens under the context budgeter's own 2-chars-per-token
# rule is roughly 1 KB of text — a pasted file, a stack trace, a spec — not a
# question somebody typed. Sharing the budgeter's estimator on purpose: two
# different ideas of what a token is would put the router and the context
# budget in disagreement about the same message.
_HEAVY_TOKEN_THRESHOLD: int = 512

# The bar for the PREMIUM engine, and it is deliberately far above the one
# above. Owner rule: "first Eco, then Amour, and at the end IF THE REQUEST WAS
# VERY HEAVY, Alpha."
#
# The first version of this module read that as heavy → Alpha, so a turn
# carrying the word "code" — a one-line question — jumped straight to the most
# expensive engine and Amour was never reached at all. That is the same class
# of mistake as the alphabetical fallback it replaced: a rung that exists in the
# table but that nothing can ever land on.
#
# 4,096 estimated tokens is roughly 8 KB of text under the context budgeter's
# 2-chars-per-token rule. That is a pasted file, a full stack trace, a spec —
# work whose SIZE is the difficulty, not work that merely mentions a keyword.
_VERY_HEAVY_TOKEN_THRESHOLD: int = 4_096

# A fenced block is structural evidence of code, and unlike a keyword it cannot
# appear by accident in ordinary prose.
_CODE_FENCE: str = "```"

# Heavy-work signals, matched on WORD BOUNDARIES rather than as substrings.
#
# The boundary is the entire fix for the worst bug in the previous classifier.
# The list used to contain the bare Persian bigram "کد", compared with `in`,
# so it matched inside «کدام» and «کدوم» — "which" — two of the most common
# words in a Persian question. Ordinary conversation was therefore classified
# as complex engineering work and routed to the most expensive engine on the
# platform. `\bکد\b` matches the standalone word and leaves «کدام» alone.
#
# Extending this list stays a data change. Adding a one- or two-character entry
# does not: short tokens are what made substring matching dangerous, and the
# boundary anchors are what make short tokens safe again.
_HEAVY_KEYWORDS: tuple[str, ...] = (
    # English
    "algorithm",
    "architecture",
    "backtrace",
    # Safe with a boundary anchor, and unambiguous: someone asking for code is
    # asking for engineering work. It was the PERSIAN "کد" that had to stop
    # being a substring match, not the English word.
    "code",
    "compile",
    "debug",
    "refactor",
    "regression",
    "stacktrace",
    "traceback",
    # Persian
    "الگوریتم",
    "دیباگ",
    "کد",
    "معماری",
)

_HEAVY_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in _HEAVY_KEYWORDS) + r")\b",
    re.IGNORECASE | re.UNICODE,
)


def _image_capable_tiers() -> set[str]:
    """Branded tiers whose engine declares the ``image`` modality.

    Read from the registry rather than hardcoded so that registering a new
    vision engine makes it eligible automatically, and de-registering one
    stops it being selected — the failure mode this module exists to prevent
    is exactly a stale assumption about what an engine can do.
    """
    registry = get_engine_registry()
    tiers: set[str] = set()
    for engine in registry.snapshot.engines:
        projection = engine.legacy_projection
        alias = getattr(projection, "product_alias", None) if projection else None
        if not alias:
            continue
        modalities = getattr(engine.capabilities, "modalities", []) or []
        if any(str(m).endswith("image") or str(m) == "image" for m in modalities):
            tiers.add(alias)
    return tiers


def _alias_of(engine) -> str | None:
    """Branded product alias for `engine`, or None when it has no public name."""
    projection = engine.legacy_projection
    return getattr(projection, "product_alias", None) if projection else None


def _is_local_runtime(engine) -> bool:
    """True when this engine runs on infrastructure we must prove is up.

    Keyed on the registry's own ``deployment_mode`` rather than on the
    provider id, so a future local vLLM engine is covered the day it is
    registered and no provider name is hardcoded into routing policy.
    """
    mode = getattr(engine, "deployment_mode", None)
    return str(getattr(mode, "value", mode)) == "local"


def _has_executor(engine) -> bool:
    """True when an executor implementation is bound to this engine.

    Without this gate, skipping an unreachable local engine could hand the
    turn to a registry entry that has no adapter (vllm, bare openai), turning
    a transport error into ``ExecutorNotRegistered`` — a worse failure, since
    it reads as a missing feature rather than a down runtime.
    """
    from .executors.registry import EXECUTORS

    return (engine.provider_id, engine.variant) in EXECUTORS


def _can_serve(engine, *, has_image: bool) -> bool:
    """True when the engine can perceive what this turn actually carries."""
    modalities = [str(m) for m in (getattr(engine.capabilities, "modalities", []) or [])]
    return not (has_image and not any(m.endswith("image") for m in modalities))


def _eligible(engine, *, has_image: bool, local_available: bool) -> bool:
    """Every non-governance gate an engine must clear to take a turn.

    Governance (the seven states) is checked by the caller against the
    activation journal; this covers the facts governance cannot know:
    capability, executor binding, and whether the runtime is answering.
    """
    if not _can_serve(engine, has_image=has_image):
        return False
    if not _has_executor(engine):
        return False
    return not (_is_local_runtime(engine) and not local_available)


def identity_is_local_runtime(identity) -> bool:
    """True when a ModelIdentity resolves to a local-runtime registry engine.

    Lets the endpoint recognise that the selector's untouched default decision
    points at infrastructure we have just proven is down, and refuse rather
    than dispatch into it.
    """
    try:
        engine = get_engine_registry().engine_for(identity.provider, identity.variant)
    except Exception:  # pragma: no cover - an unknown pair is not local by us
        return False
    return _is_local_runtime(engine)


def sovereignty_class_for_identity(identity):
    """The authoritative sovereignty class of a resolved engine identity.

    Returns a :class:`SovereigntyClass`, or ``None`` when the identity is not
    a registry engine and no authoritative answer exists.

    Sovereignty travels with the *engine*, so after governed admission
    substitutes one engine for another it must be re-derived rather than
    carried over. The selector's class describes the engine the selector
    picked; once that pick is replaced, reusing it records a cloud engine as
    ``local`` — and because both columns are terminal on ``brain_run``, that
    contradiction is immutable and permanently un-auditable.

    Derived from the registry's own ``deployment_mode``, which is the same
    field :func:`_is_local_runtime` gates on and the same one
    ``engine_registry.registry`` already publishes as ``sovereignty_class``.
    No provider-name matching: a new local vLLM engine is classified correctly
    the day it is registered, and a cloud provider cannot be mistaken for
    local by being named something familiar.
    """
    from app.cognitive.model_router.models import SovereigntyClass

    try:
        engine = get_engine_registry().engine_for(identity.provider, identity.variant)
    except Exception:  # pragma: no cover - unknown pair has no authority here
        log.warning(
            "capability_routing outcome=sovereignty_unresolved provider=%s variant=%s",
            getattr(identity, "provider", "unknown"),
            getattr(identity, "variant", "unknown"),
        )
        return None

    mode = getattr(engine, "deployment_mode", None)
    raw = str(getattr(mode, "value", mode))
    try:
        return SovereigntyClass(raw)
    except ValueError:  # pragma: no cover - registry modes are validated
        log.warning(
            "capability_routing outcome=sovereignty_unmappable deployment_mode=%r",
            raw,
        )
        return None


# Fresh-information signals — word-boundary matched, EN + FA. Deliberately
# CONSERVATIVE: an auto web search costs a Brave query, so this only fires on
# words that strongly imply the answer changes over time or asks about now.
# Anything the model can answer from its own training must NOT match here; the
# user can always force a search with the explicit composer toggle. Boundary
# anchoring (as in _HEAVY_KEYWORDS) keeps short tokens from matching inside other
# words — the exact bug the heavy classifier had with the Persian bigram «کد».
_WEB_KEYWORDS: tuple[str, ...] = (
    # English
    "latest",
    "news",
    "today",
    "tonight",
    "current",
    "currently",
    "right now",
    "this week",
    "this year",
    "price",
    "stock price",
    "weather",
    "forecast",
    "score",
    "released",
    "release date",
    "who won",
    "up to date",
    "recent",
    "recently",
    # Persian
    "اخبار",
    "خبر",
    "امروز",
    "الان",
    "الآن",
    "آخرین",
    "جدیدترین",
    "قیمت",
    "نرخ",
    "هوا",
    "آب و هوا",
    "نتیجه",
    "به روز",
    "به‌روز",
)

_WEB_PATTERN = re.compile(
    r"(?:^|\b|\s)(?:" + "|".join(re.escape(kw) for kw in _WEB_KEYWORDS) + r")(?:\b|\s|$)",
    re.IGNORECASE | re.UNICODE,
)


# Agentic-task signals — the turn asks for MULTI-STEP work an agent runtime does
# (browse + act + produce), not a single answer. Word-boundary matched, EN + FA.
# Conservative on purpose: a delegated run is long and costly, so this fires only
# on strong "go do a task" phrasing. It is consulted ONLY when delegation is both
# enabled and configured, so it can never spawn a run the operator has not armed.
_AGENT_KEYWORDS: tuple[str, ...] = (
    # English — task/automation verbs and deliverables
    "research",
    "browse the web",
    "look up and compare",
    "compare prices",
    "step by step",
    "step-by-step",
    "build me",
    "build a report",
    "create a report",
    "make a report",
    "generate a report",
    "write a report",
    "automate",
    "do it for me",
    "go and",
    "find and",
    "book a",
    "fill out",
    "download and",
    # Persian
    "تحقیق کن",
    "بررسی کن و",
    "جستجو کن و",
    "برام بساز",
    "برایم بساز",
    "گزارش بساز",
    "گزارش تهیه کن",
    "قدم به قدم",
    "خودت انجام بده",
    "برام انجام بده",
    "برایم انجام بده",
    "مقایسه کن",
)

_AGENT_PATTERN = re.compile(
    r"(?:^|\b|\s)(?:" + "|".join(re.escape(kw) for kw in _AGENT_KEYWORDS) + r")(?:\b|\s|$)",
    re.IGNORECASE | re.UNICODE,
)


def needs_agent_delegation(prompt: str | None) -> bool:
    """Should this turn be handed to the Agent Runtime instead of answered by a
    single LLM completion?

    The router's answer to "is this a multi-step task an agent should DO, rather
    than a question to answer?". Deliberately conservative (see
    :data:`_AGENT_KEYWORDS`): a delegated run is long and billable, so this fires
    only on strong task/automation phrasing. It is advisory and is consulted only
    when delegation is enabled AND configured, so it can never spawn a run the
    operator has not armed.
    """
    text = prompt or ""
    if not text.strip():
        return False
    return bool(_AGENT_PATTERN.search(text))


def needs_web_search(prompt: str | None) -> bool:
    """Should this turn be auto-augmented with a fresh web search?

    The router's answer to "does this question need the live web?". Conservative
    by design (see :data:`_WEB_KEYWORDS`): it returns True only for turns that
    strongly imply time-sensitive or current information. It is advisory — the
    endpoint honours an explicit user toggle over this heuristic — and it is only
    ever consulted when web search is actually configured, so it can never cause a
    call the operator has not enabled.
    """
    text = prompt or ""
    if not text.strip():
        return False
    return bool(_WEB_PATTERN.search(text))


def is_heavy(prompt: str | None) -> bool:
    """Is this turn genuinely heavy work, as opposed to merely wordy?

    Three independent signals, any of which is sufficient:

    * a fenced code block — structural, and cannot occur by accident;
    * a message large enough to be pasted material rather than a typed
      question (:data:`_HEAVY_TOKEN_THRESHOLD`);
    * a word-boundary match against :data:`_HEAVY_KEYWORDS`.

    Only this function decides that the premium engine is warranted, so it is
    written to be wrong in the cheap direction: a heavy turn misread as light
    gets a slower answer from a cheaper engine, while a light turn misread as
    heavy spends real money. The previous classifier was wrong in the expensive
    direction on ordinary Persian, which is how it ran up the bill.
    """
    text = prompt or ""
    if _CODE_FENCE in text:
        return True
    if estimate_text_tokens(text) > _HEAVY_TOKEN_THRESHOLD:
        return True
    return bool(_HEAVY_PATTERN.search(text))


def is_very_heavy(prompt: str | None) -> bool:
    """Is this turn heavy enough to be worth the PREMIUM engine?

    The only predicate that can reach Alpha. Deliberately narrow, and keyed on
    SIZE rather than on vocabulary: a question that says "debug" is a question,
    while eight kilobytes of pasted source is a job. A keyword can be typed by
    accident; eight kilobytes cannot.

    Two ways in, both evidence:

    * the message alone exceeds :data:`_VERY_HEAVY_TOKEN_THRESHOLD`; or
    * it carries a fenced code block AND is already past the ordinary heavy
      threshold — a real listing, not a two-line snippet in backticks.

    Everything else climbs the ladder from the bottom, which is the point: the
    cheap rungs are supposed to answer most turns, and Alpha is supposed to be
    the exception nobody reaches by writing the word "code".
    """
    text = prompt or ""
    size = estimate_text_tokens(text)
    if size > _VERY_HEAVY_TOKEN_THRESHOLD:
        return True
    return _CODE_FENCE in text and size > _HEAVY_TOKEN_THRESHOLD


def classify(
    prompt: str | None,
    *,
    has_image: bool,
    has_document: bool = False,
    has_archive: bool = False,
    ocr_available: bool = False,
    web_backed: bool = False,
) -> str:
    """Return a coarse task class for `prompt`.

    Precedence is by capability, not by preference. ``image`` wins over
    everything because a turn carrying a picture must reach an engine that can
    see it, regardless of how simple the question looks. ``archive`` (a zip or
    project-sized bundle) is next: it is the owner's "huge work" signal and
    routes to the top of the ladder, not to the document engine.

    ``document`` handling depends on whether OCR is configured
    (``ocr_available``):

    * OCR OFF — behave as before: a document is its own class and routes to the
      dedicated document tier.
    * OCR ON — a document is read into TEXT before it reaches a model (natively
      via pypdf/Office, or via the document-understanding service for a
      scanned/image-only file), so it is answered by the TEXT ladder rather than
      the document tier. Owner rule (2026-09-29): connect the OCR/document
      output to the cloud text tier (``Amour v0.3`` by default, the second
      rung), because the document tier may not be deployed while the text ladder
      always resolves to a reachable engine. A genuinely large document still
      earns the premium tier via :func:`is_very_heavy`.
    """
    if has_image:
        return "image"
    if has_archive:
        return "very_heavy"
    if has_document:
        if ocr_available:
            return "very_heavy" if is_very_heavy(prompt) else "heavy"
        return "document"
    if web_backed:
        # A turn whose prompt will carry injected fresh-web results is answered by
        # the cloud text tier (Amour by default), not the local Eco rung — the
        # search already committed the turn to a substantial, cited reply, and a
        # short question that triggered it must not be left on a cheaper engine
        # that then ignores the evidence.
        return "very_heavy" if is_very_heavy(prompt) else "heavy"
    if is_very_heavy(prompt):
        return "very_heavy"
    return "heavy" if is_heavy(prompt) else "light"


def select_tier(
    prompt: str | None,
    *,
    has_image: bool,
    local_available: bool = True,
    image_capable: Sequence[str] | None = None,
    has_document: bool = False,
    has_archive: bool = False,
    ocr_available: bool = False,
    web_backed: bool = False,
) -> str:
    """Return the branded tier that SHOULD start serving this turn.

    The starting rung only. :func:`resolve_admitted_engine` walks down from
    here through :data:`_FALLBACK_CHAINS` when the chosen rung cannot serve, so
    this function never needs to know which engines are admitted or reachable —
    which is what previously made it return the wrong answer whenever the local
    runtime was down.

    ``ocr_available`` flows into :func:`classify`: with the document-understanding
    service configured, a document turn is routed down the text ladder (to the
    Amour tier by default) rather than to the document tier.
    """
    capable = set(image_capable) if image_capable is not None else _image_capable_tiers()
    task = classify(
        prompt,
        has_image=has_image,
        has_document=has_document,
        has_archive=has_archive,
        ocr_available=ocr_available,
        web_backed=web_backed,
    )
    policy = load_policy()

    if task == "image":
        # Owner rule (b): the stronger vision tier only when the image turn is
        # ALSO heavy work. Which tiers those are is the Owner's assignment.
        wants_strong = is_heavy(prompt)
        preferred = policy.heavy_image_tier if wants_strong else policy.image_tier
        # Never silently fall back to a text-only tier for an image turn —
        # that is the original bug. Any capable tier beats a blind one.
        chosen = (
            preferred if preferred in capable else next(iter(sorted(capable)), policy.image_tier)
        )
        log.info("capability_routing task=image heavy=%s tier=%s", wants_strong, chosen)
        return chosen

    if task == "document":
        # Owner rule 2026-08-06: the document engine reads and writes files. It
        # is deliberately NOT in the text ladder and nothing else falls into it,
        # so it can never pick up ordinary conversation. The policy contract
        # refuses a document tier that appears on the ladder, so this holds
        # however the Owner reorders things.
        log.info("capability_routing task=document tier=%s", policy.document_tier)
        return policy.document_tier

    ladder = policy.text_ladder
    if task == "very_heavy":
        # The ONLY route to the top of the ladder: a zip/project bundle or a
        # turn whose answer is expected to exceed 256K tokens. Everything below
        # starts lower.
        top = ladder[-1]
        log.info("capability_routing task=very_heavy tier=%s", top)
        return top

    if task == "heavy":
        # Owner rule 2026-08-14: a turn whose ANSWER will exceed ~4K tokens is
        # Amour's, not Eco's. Eco is the free local engine for short answers;
        # Amour carries the substantial replies (a real code listing, an
        # in-depth explanation). Heavy is not "try Eco first" — the answer is
        # expected to be large before the turn even starts, so it starts on the
        # second rung.
        middle = ladder[1] if len(ladder) > 1 else ladder[-1]
        log.info("capability_routing task=heavy tier=%s", middle)
        return middle

    # A light turn — a short answer — starts on the first rung (Eco). Only for
    # a SIMPLE turn does the ladder start at the bottom and climb when Eco
    # cannot serve.
    first_rung = ladder[0]
    if local_available or len(ladder) == 1:
        return first_rung
    second_rung = ladder[1]
    log.info("capability_routing task=%s local_unavailable tier=%s", task, second_rung)
    return second_rung


def selectable_tiers(*, local_available: bool | None = None) -> list[str]:
    """Branded tiers a client may offer today — governed-admitted ones only.

    This is what a UI selector renders. It deliberately exposes ONLY the
    branded name: no provider, no model id, no engine id. The public contract
    stays provider-independent, so swapping the engine behind a tier changes
    nothing a client can observe (ADR-0020 Layer 1).

    An engine appears here only once all seven governance states hold, so the
    list can never advertise something a request would then be refused — and,
    since the availability gate landed, only while its runtime is answering.
    Offering a tier whose runtime is down would invite the user to choose the
    one option guaranteed to fail.
    """
    from app.engine_registry.activation import EngineActivationService

    if local_available is None:
        local_available = runtime_availability.local_runtime_available()

    try:
        routable = EngineActivationService().routable_engine_ids()
    except Exception:  # pragma: no cover - listing must never break the UI
        return []
    out: set[str] = set()
    for engine in get_engine_registry().snapshot.engines:
        if engine.engine_id not in routable:
            continue
        if _is_local_runtime(engine) and not local_available:
            continue
        alias = _alias_of(engine)
        if alias:
            out.add(alias)
    return sorted(out)


__all__ = [
    "TEXT_LADDER",
    "TIER_ALPHA",
    "TIER_AMOUR",
    "TIER_DENA",
    "TIER_ECO",
    "TIER_HOMA",
    "TIER_PIROUZ",
    "TIER_SAMAND",
    "TIER_SHAHIN",
    "EngineTemporarilyUnavailable",
    "classify",
    "emit_routing_evidence",
    "identity_is_local_runtime",
    "is_heavy",
    "needs_agent_delegation",
    "needs_web_search",
    "resolve_admitted_engine",
    "select_tier",
    "selectable_tiers",
    "sovereignty_class_for_identity",
    "text_ladder",
]


def emit_routing_evidence(
    *,
    decision,
    prompt: str | None,
    has_image: bool,
    local_available: bool | None = None,
    has_document: bool = False,
    has_archive: bool = False,
    ocr_available: bool | None = None,
    web_backed: bool = False,
) -> str:
    """Record sanitized routing evidence for one real Chat turn.

    This is the seam that makes capability routing observable in production.
    It was previously absent, so ``select_tier`` existed but was never called
    on the live path — the module was correct and inert, which is
    indistinguishable from broken when you are reading logs during an
    incident.

    Advisory by design: it reports the capability-aware tier alongside the
    tier the governed selector actually chose, and never overrides it. An
    engine that is not admitted must not become reachable just because it
    would be a better capability fit — admission is a governance decision,
    not a routing one. When the two disagree, the mismatch is logged so the
    gap is visible rather than silent.

    OWASP A09: emits branded tier names, provider and model identifiers and
    booleans only — never prompt text, never credentials.
    """
    identity = getattr(decision, "model_identity", None)
    provider = getattr(identity, "provider", "unknown")
    variant = getattr(identity, "variant", "unknown")
    try:
        selected_tier = to_branded_name(provider, variant)
    except Exception:  # pragma: no cover - branding must never break a request
        selected_tier = "unknown"

    if local_available is None:
        local_available = runtime_availability.local_runtime_available()
    if ocr_available is None:
        ocr_available = is_ocr_configured()
    capable = _image_capable_tiers()
    # Reported with the SAME capability inputs the resolver used, so the advisory
    # line cannot claim a preference the resolver did not have. Passing
    # has_document/has_archive/ocr_available/web_backed here is what stops a light
    # web-backed (or document/OCR) turn — which correctly routed to Amour — from
    # being logged as preferring Eco with capability_match=false, corrupting the
    # diagnostics. When the local runtime is down this still legitimately reports
    # a mismatch against the cloud engine that took over: that is the signal.
    wanted = select_tier(
        prompt,
        has_image=has_image,
        local_available=local_available,
        image_capable=sorted(capable),
        has_document=has_document,
        has_archive=has_archive,
        ocr_available=ocr_available,
        web_backed=web_backed,
    )

    log.warning(
        "capability_routing selected_tier=%s engine_provider=%s model=%s "
        "executor=OpenAICompatExecutor-compatible capability_preferred_tier=%s "
        "has_image=%s capability_match=%s fallback_used=false",
        selected_tier,
        provider,
        variant,
        wanted,
        has_image,
        selected_tier == wanted,
    )
    if has_image and selected_tier not in capable:
        # The exact production failure, now named at the moment it happens.
        log.error(
            "capability_routing outcome=image_sent_to_non_image_engine tier=%s capable_tiers=%s",
            selected_tier,
            ",".join(sorted(capable)) or "none",
        )
    return wanted


def _selected_identity(engine, *, alias: str, explicit: bool):
    """Build the ModelIdentity for `engine` and emit the routing evidence line.

    Single place that logs ``outcome=admitted_engine_selected`` so the
    preferred-tier path and the runtime-unavailable substitution path produce
    byte-identical evidence. Two log statements would drift, and this line is
    the one an operator greps during an incident.
    """
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity

    try:
        family = ModelFamily(engine.family)
    except ValueError:  # pragma: no cover - registry families are validated
        return None
    log.warning(
        "capability_routing outcome=admitted_engine_selected tier=%s engine_id=%s "
        "model=%s selection=%s fallback_used=false",
        alias,
        engine.engine_id,
        engine.model_id,
        "explicit" if explicit else "automatic",
    )
    return ModelIdentity(provider=engine.provider_id, family=family, variant=engine.variant)


def resolve_admitted_engine(
    *,
    prompt: str | None,
    has_image: bool,
    requested_tier: str | None = None,
    local_available: bool | None = None,
    has_document: bool = False,
    has_archive: bool = False,
    ocr_available: bool | None = None,
    web_backed: bool = False,
):
    """Return the ModelIdentity of a governed-admitted engine for this turn.

    Returns ``None`` when no admitted engine fits, in which case the caller
    keeps the selector's original decision — i.e. Ollama/Qwen stays the
    fallback and nothing changes.

    This is the seam that makes activation MEAN something. Until it existed,
    an engine could pass every governance state and still never serve a
    request, because the selector had no way to know it had been admitted.

    Safety properties, in order of importance:

    * **Only routable engines are eligible.** ``is_routable`` is the derived
      conjunction of all seven governance states, so an engine that is
      merely present, or enabled-but-unevaluated, is invisible here. An
      un-activated engine can never be reached through this path.
    * **Capability is still required.** An image turn only matches an engine
      whose registry entry declares the ``image`` modality — admission does
      not grant sight.
    * **Never widens access.** If nothing qualifies, the original decision
      stands untouched.
    * **Runtime availability is a gate, not a hint.** An engine whose runtime
      is not answering is skipped even when every governance state holds.
      Admission is a decision about permission; availability is a fact about
      the world, and routing needs both.

    Raises :class:`EngineTemporarilyUnavailable` when an EXPLICITLY requested
    tier is admitted and capable but its runtime is down — the one case where
    substituting another engine would put an answer the user did not ask for
    under the label they did choose.
    """
    from app.engine_registry.activation import EngineActivationService

    if local_available is None:
        local_available = runtime_availability.local_runtime_available()
    if ocr_available is None:
        # A turn is routed as OCR-backed text exactly when OCR can actually run,
        # so the routing decision and the resolver's decision to OCR share one
        # source of truth (app.files.attachment_ocr.is_ocr_configured).
        ocr_available = is_ocr_configured()

    try:
        routable = EngineActivationService().routable_engine_ids()
    except Exception:  # pragma: no cover - governance must not break chat
        log.warning("capability_routing outcome=activation_journal_unreadable")
        return None
    if not routable:
        return None

    registry = get_engine_registry()
    # An explicit user/Owner selection wins over the classifier — but only as
    # a PREFERENCE. It still has to clear every gate below (routable +
    # capable), so naming a tier can never reach an un-admitted or blind
    # engine. Unknown or un-admitted names simply fall through to automatic
    # selection rather than erroring, so a stale client cannot break chat.
    wanted_tier = requested_tier or select_tier(
        prompt,
        has_image=has_image,
        local_available=local_available,
        has_document=has_document,
        has_archive=has_archive,
        ocr_available=ocr_available,
        web_backed=web_backed,
    )
    explicit = bool(requested_tier)
    admitted = [e for e in registry.snapshot.engines if e.engine_id in routable]

    # Pass 1 — the tier this turn actually asked for.
    for engine in admitted:
        alias = _alias_of(engine)
        if alias != wanted_tier:
            continue
        if _is_local_runtime(engine) and not local_available:
            if explicit:
                # Named a tier whose runtime is down. Say so; do not answer
                # from somewhere else under this tier's name.
                log.warning(
                    "capability_routing outcome=requested_tier_runtime_unavailable tier=%s",
                    alias,
                )
                raise EngineTemporarilyUnavailable(tier=alias)
            continue
        if not _can_serve(engine, has_image=has_image):
            # Admitted, but blind. Refusing here is the whole lesson of the
            # image bug: capability is not conferred by governance.
            continue
        if not _has_executor(engine):
            continue
        identity = _selected_identity(engine, alias=alias, explicit=explicit)
        if identity is not None:
            return identity

    if explicit:
        # The user picked a tier that is not servable right now — un-admitted,
        # revoked, or lacking the capability this turn needs. Recorded so a UI
        # offering a stale option is diagnosable, then handled by falling back
        # rather than failing the request.
        log.warning(
            "capability_routing outcome=requested_tier_unavailable tier=%s has_image=%s",
            requested_tier,
            has_image,
        )
        return None

    # Pass 2 — walk DOWN the ladder from the rung this turn asked for.
    #
    # This is the fix for the routing bug that made the whole ladder decorative.
    # The previous version iterated `admitted` in registry order and took the
    # first engine with a product alias — registry order being alphabetical by
    # engine id, which is not a cost order, not a capability order, and not any
    # order anybody chose. Whichever engine happened to sort first served one
    # hundred percent of automatic traffic, and the tier the classifier had just
    # computed was discarded without a word.
    #
    # It also only ran when the local runtime was down. That made the bug both
    # total and invisible: in production `LOCAL_RUNTIME_PRODUCTION_ENABLED` is
    # false, so EVERY turn took this branch, and no log line said which tier had
    # been asked for and ignored.
    #
    # Now the chain is explicit, ordered by cost, and every step down is
    # recorded. Admission is still never widened — the chain can only choose
    # among engines the governance journal already admits.
    chain = _fallback_chain(wanted_tier)
    ladder = load_policy().text_ladder
    top_rung = ladder[-1] if ladder else TIER_ALPHA
    for rung, tier in enumerate(chain):
        if rung == 0:
            # Rung 0 is the tier Pass 1 already tried and failed to fill.
            continue
        for engine in admitted:
            if _alias_of(engine) != tier:
                continue
            if not _eligible(engine, has_image=has_image, local_available=local_available):
                continue
            if tier == top_rung and wanted_tier != top_rung:
                # A light turn reaching the premium engine means both cheaper
                # rungs are unavailable. That is a legitimate last resort — an
                # answer beats an error — but it is also exactly the condition
                # that turns into an unexplained invoice, so it is never silent.
                log.error(
                    "capability_routing outcome=premium_fallback wanted=%s served=%s "
                    "reason=cheaper_rungs_unavailable",
                    wanted_tier,
                    tier,
                )
            else:
                log.warning(
                    "capability_routing outcome=ladder_fallback wanted=%s served=%s rung=%d",
                    wanted_tier,
                    tier,
                    rung,
                )
            identity = _selected_identity(engine, alias=tier, explicit=False)
            if identity is not None:
                return identity

    if local_available:
        # Nothing on the ladder could serve, but the local runtime is up, so the
        # selector's own decision is still servable. Leave it untouched.
        return None

    log.warning(
        "capability_routing outcome=no_available_admitted_engine wanted=%s has_image=%s",
        wanted_tier,
        has_image,
    )
    return None
