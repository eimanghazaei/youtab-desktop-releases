"""Contract tests — capability-aware tier selection.

The production failure being prevented: an image attachment was routed to a
text-only engine. Every layer reported success (resolver injected, executor
built ``image_url`` parts, payload logged ``image_parts=6``) and the model
still answered as if nothing was attached, because it physically cannot see
pictures. Routing must therefore consult declared ``modalities``, not just
preference.
"""

from __future__ import annotations

from app.core.brand_lint import find_brand_leaks
from app.youtab_chat import capability_routing as cr

_CAPABLE = [cr.TIER_HOMA, cr.TIER_SHAHIN]


def test_ct_image_never_routes_to_a_text_only_tier():
    """The exact bug: a picture must not reach a blind engine."""
    for prompt in ["what is this?", "این عکس چیه؟", "describe", ""]:
        tier = cr.select_tier(prompt, has_image=True, image_capable=_CAPABLE)
        assert tier in _CAPABLE, f"{prompt!r} routed to non-vision tier {tier}"
        assert tier not in (cr.TIER_ECO, cr.TIER_DENA, cr.TIER_SAMAND, cr.TIER_PIROUZ)


def test_ct_every_image_turn_goes_to_the_one_vision_tier_by_default():
    """Owner rule (b) is intact; there is currently one tier to apply it to.

    This asserted that a complex image turn took Shahin. That was right while
    two vision engines existed. After the Z.AI decommission only one does, and
    the shipped policy therefore names the SAME tier for both the ordinary and
    the heavy image case — a default naming a tier nothing publishes is a
    default the Owner cannot even save back.

    The rule itself did not go anywhere: it moved into the routing policy, where
    ``heavy_image_tier`` is an assignment the Owner makes, and
    ``test_ct_the_stronger_vision_tier_is_the_owners_assignment`` exercises the
    two-tier case directly. Name a second vision engine and heavy image turns
    start taking it, with no code change here.
    """
    for prompt in ("what is this?", "debug this architecture diagram"):
        assert cr.select_tier(prompt, has_image=True, image_capable=_CAPABLE) == cr.TIER_HOMA


def test_ct_a_small_coding_question_does_not_buy_the_premium_engine():
    """Owner rule 2026-08-14: a coding question is Amour's, not Alpha's.

    This test used to assert that "write code to parse this" selects Alpha. It
    passed, and it was pinning the defect: ``is_heavy`` fires on the word
    "code", so ANY coding question — one line long — took the most expensive
    engine on the platform, and Amour, the entire middle of the ladder, could
    not be reached by an automatic turn at all.

    The correction went too far the other way: sending the coding question to
    Eco. A coding question expects a substantial answer (>4K), which is Amour's
    job — Eco is the free local engine for short answers. So the turn starts on
    Amour, never Alpha.
    """
    tier = cr.select_tier("write code to parse this", has_image=False, image_capable=_CAPABLE)
    assert tier == cr.TIER_AMOUR
    assert tier != cr.TIER_ALPHA


def test_ct_only_a_genuinely_large_turn_reaches_alpha():
    """Alpha is keyed on SIZE, not on vocabulary.

    A keyword can be typed by accident; eight kilobytes cannot. Both routes in
    are pinned here so a future edit cannot quietly re-open the keyword path.
    """
    big = "x" * 9000
    assert cr.is_very_heavy(big)
    assert cr.select_tier(big, has_image=False, image_capable=_CAPABLE) == cr.TIER_ALPHA

    listing = "```py\n" + ("line = 1\n" * 400) + "```"
    assert cr.is_very_heavy(listing)
    assert cr.select_tier(listing, has_image=False, image_capable=_CAPABLE) == cr.TIER_ALPHA

    # Heavy, but nowhere near very heavy: still starts at the bottom.
    assert cr.is_heavy("```py\nprint(1)\n```")
    assert not cr.is_very_heavy("```py\nprint(1)\n```")


def test_ct_amour_is_reachable_by_an_automatic_turn():
    """The rung that the first implementation made unreachable.

    Stated as its own contract rather than as a side effect of another test,
    because "Amour is in the ladder table" was true the whole time it was
    impossible to land on.
    """
    for prompt in ("hello", "write code to parse this", "این کد را دیباگ کن"):
        served = cr.select_tier(
            prompt, has_image=False, local_available=False, image_capable=_CAPABLE
        )
        assert served == cr.TIER_AMOUR, prompt


def test_ct_everyday_work_starts_on_eco_not_amour():
    """Owner rule 2026-08-06: Eco first, Amour second, Alpha only when heavy.

    This replaces an assertion that sent "summarize this thread" straight to
    Amour. Under the ladder that is wrong twice over: summarising is not
    engineering work, and the local engine is free. Amour is the rung the turn
    falls to when Eco cannot serve it — see
    ``test_ct_light_turn_falls_to_amour_when_local_is_unavailable`` — not the
    rung it starts on.
    """
    tier = cr.select_tier("summarize this thread", has_image=False, image_capable=_CAPABLE)
    assert tier == cr.TIER_ECO


def test_ct_light_turn_falls_to_amour_when_local_is_unavailable():
    """The second rung, reached only because the first one is not there."""
    tier = cr.select_tier(
        "summarize this thread",
        has_image=False,
        local_available=False,
        image_capable=_CAPABLE,
    )
    assert tier == cr.TIER_AMOUR


def test_ct_ordinary_persian_never_reaches_the_premium_tier():
    """Regression pin for the bug that produced the bill.

    ``_COMPLEX_KEYWORDS`` used to contain the bare bigram "کد" and matched it
    with ``in``, so it fired inside «کدام» and «کدوم» — "which" — and inside
    «یکدیگر». Ordinary Persian conversation was classified as engineering work
    and routed to the most expensive engine on the platform. Word-boundary
    matching is what fixes it, and these are the exact strings that used to
    misfire.
    """
    for phrase in ("کدوم یکی بهتره؟", "کدام روش را پیشنهاد میکنی؟", "یکدیگر را دیدند"):
        assert not cr.is_heavy(phrase), phrase
        assert cr.select_tier(phrase, has_image=False, image_capable=_CAPABLE) == cr.TIER_ECO


def test_ct_the_standalone_persian_word_for_code_still_counts_as_heavy():
    """The boundary fix must not cost the signal it was protecting."""
    assert cr.is_heavy("این کد را بررسی کن")


def test_ct_size_and_structure_are_heaviness_signals_on_their_own():
    """Evidence beats vocabulary: a pasted file is heavy without a keyword."""
    assert cr.is_heavy("```py\nprint(1)\n```")
    assert cr.is_heavy("x" * 1100)
    assert not cr.is_heavy("x" * 20)


def test_ct_a_document_turn_goes_to_the_document_engine():
    """Owner rule 2026-08-06: the file engine reads and writes files.

    It is deliberately absent from ``TEXT_LADDER`` and from every other tier's
    fallback chain, so it can never pick up ordinary conversation.
    """
    tier = cr.select_tier(
        "what does this say?",
        has_image=False,
        has_document=True,
        image_capable=_CAPABLE,
    )
    assert tier == cr.TIER_PIROUZ
    assert cr.TIER_PIROUZ not in cr.TEXT_LADDER


def test_ct_an_archive_bundle_routes_to_alpha():
    """Owner rule 2026-08-14: a zip/project bundle is huge work, so Alpha.

    A project archive is not a document and not a coding question — it is the
    one kind of turn that is declared heavy BEFORE the answer is known, because
    the payload itself is project-sized.
    """
    tier = cr.select_tier(
        "analyze this project for me",
        has_image=False,
        has_archive=True,
        image_capable=_CAPABLE,
    )
    assert tier == cr.TIER_ALPHA


def test_ct_archive_takes_precedence_over_document():
    """A zip is not an ordinary file; it must not land on the document engine."""
    assert (
        cr.classify("what is in this?", has_image=False, has_document=True, has_archive=True)
        == "very_heavy"
    )


def test_ct_simple_text_stays_local_on_eco():
    assert cr.select_tier("hi", has_image=False, image_capable=_CAPABLE) == cr.TIER_ECO


def test_ct_a_simple_turn_never_selects_a_cloud_tier():
    """Local-first, stated as the property rather than as one example.

    This is also the internet-outage rule. A simple eligible text turn never
    returns a cloud tier in the first place, so an outage cannot strand it —
    there is nothing to fall back FROM. No probe, no timeout, no new failure
    mode; the guarantee is structural.
    """
    cloud_tiers = {
        cr.TIER_AMOUR,
        cr.TIER_ALPHA,
        cr.TIER_PIROUZ,
        cr.TIER_SAMAND,
        cr.TIER_DENA,
        cr.TIER_HOMA,
        cr.TIER_SHAHIN,
    }
    for prompt in ("hi", "hello", "سلام", "thanks", "ok"):
        tier = cr.select_tier(prompt, has_image=False, image_capable=_CAPABLE)
        assert tier == cr.TIER_ECO
        assert tier not in cloud_tiers


def test_ct_the_text_tiers_never_name_a_provider_or_model():
    """Every routing outcome is a public product name, never a substrate one."""
    forbidden = ("deepseek", "moonshot", "zai", "glm", "kimi", "qwen", "ollama", "gpt", "gemini")
    for tier in (
        cr.TIER_ECO,
        cr.TIER_AMOUR,
        cr.TIER_ALPHA,
        cr.TIER_PIROUZ,
        cr.TIER_SAMAND,
        cr.TIER_DENA,
        cr.TIER_HOMA,
        cr.TIER_SHAHIN,
    ):
        lowered = tier.lower()
        for token in forbidden:
            assert token not in lowered, f"{tier!r} leaks {token!r}"


def test_ct_local_unreachable_falls_to_the_next_rung_not_to_an_image_tier():
    """The 'Eco v.01 is not reachable' incident, answered correctly this time.

    The previous behaviour returned Homa — an IMAGE tier — for every text turn
    whenever the local runtime was down. In production
    ``LOCAL_RUNTIME_PRODUCTION_ENABLED`` is false, so that was every text turn,
    which meant the ladder was never consulted at all and the resolver fell
    through to a pass that picked engines in alphabetical order.

    A text turn falls to the next TEXT rung. Answering still beats erroring;
    the fix is which engine answers.
    """
    tier = cr.select_tier("hi", has_image=False, local_available=False, image_capable=_CAPABLE)
    assert tier == cr.TIER_AMOUR
    assert tier in cr.TEXT_LADDER


def test_ct_fallback_tier_is_itself_image_capable():
    """A follow-up turn with a picture must not land on a blind fallback."""
    assert cr.TIER_HOMA in _CAPABLE


def test_ct_image_wins_over_simplicity():
    """A trivial question about a picture still needs eyes."""
    assert cr.classify("hi", has_image=True) == "image"


def test_ct_persian_heaviness_keywords_are_detected():
    """Class names are now ``heavy``/``light``, and the second case moved class.

    The old taxonomy had a ``medium`` bucket that existed only to justify
    routing summarisation to a cloud tier. Under the ladder there is no such
    bucket: a turn is heavy enough for the premium engine or it is not, and
    everything that is not starts on the free local rung.
    """
    assert cr.classify("کد بنویس برای من", has_image=False) == "heavy"
    assert cr.classify("این را خلاصه کن", has_image=False) == "light"


def test_ct_no_capable_tier_still_avoids_a_text_only_engine():
    """Degenerate case: never silently pick a blind tier for an image."""
    tier = cr.select_tier("what is this?", has_image=True, image_capable=[cr.TIER_SHAHIN])
    assert tier == cr.TIER_SHAHIN


def test_ct_every_tier_name_is_brand_clean():
    """ADR-0020 L1: tier names appear on the user surface (status lines)."""
    for tier in (
        cr.TIER_ECO,
        cr.TIER_DENA,
        cr.TIER_SAMAND,
        cr.TIER_PIROUZ,
        cr.TIER_HOMA,
        cr.TIER_SHAHIN,
    ):
        assert find_brand_leaks(tier) == [], f"{tier} leaks a substrate name"


def test_ct_registry_derived_capable_set_matches_the_vision_engines():
    """Capability comes from the registry, so a new vision engine is picked up.

    And an old one is dropped: this asserted that Shahin was image-capable
    until the Z.AI decommission on 2026-08-08 removed the only engine that
    carried that name. Nothing had to be edited in ``capability_routing`` for
    that to take effect, which is the property being pinned — the module asks
    the registry rather than holding a list. Attaching the name to a new engine
    from the Owner console puts it back here the same way.
    """
    capable = cr._image_capable_tiers()
    assert cr.TIER_HOMA in capable
    assert cr.TIER_SHAHIN not in capable, "no registered engine publishes Shahin"
    # The text-only tiers must NOT be considered image-capable.
    assert cr.TIER_DENA not in capable
    assert cr.TIER_PIROUZ not in capable
    assert cr.TIER_ECO not in capable


# ---------------------------------------------------------------------------
# OCR-backed document routing (2026-09-29). When the document-understanding
# (OCR) service is configured, a document turn is read into TEXT and answered by
# the text ladder — the Amour tier by default — rather than by the separate
# document tier, which may not be deployed. With OCR off, the legacy document
# routing is preserved exactly.
# ---------------------------------------------------------------------------


def test_ct_document_routes_to_amour_when_ocr_available():
    """A document turn lands on the second text rung (Amour by default)."""
    tier = cr.select_tier(
        "read this invoice",
        has_image=False,
        has_document=True,
        ocr_available=True,
        image_capable=set(),
    )
    assert tier == cr.TIER_AMOUR
    # classify agrees: OCR-backed document == heavy text, not its own class.
    assert (
        cr.classify("read this", has_image=False, has_document=True, ocr_available=True) == "heavy"
    )


def test_ct_document_keeps_document_tier_when_ocr_off():
    """No regression: with OCR unconfigured the document tier still serves."""
    tier = cr.select_tier(
        "read this invoice",
        has_image=False,
        has_document=True,
        ocr_available=False,
        image_capable=set(),
    )
    assert tier == cr.TIER_PIROUZ  # the shipped document_tier
    assert (
        cr.classify("read this", has_image=False, has_document=True, ocr_available=False)
        == "document"
    )


def test_ct_large_document_reaches_premium_tier_with_ocr():
    """A genuinely large document still earns the top of the ladder."""
    big = "x" * 20000
    tier = cr.select_tier(
        big,
        has_image=False,
        has_document=True,
        ocr_available=True,
        image_capable=set(),
    )
    assert tier == cr.text_ladder()[-1]  # Alpha, the premium tier


def test_ct_image_stays_on_vision_tier_even_with_ocr():
    """Non-degradation: OCR must NOT divert a picture off a vision engine.

    OCR text is added alongside the image in the resolver, but the turn still
    routes to the vision tier so a vision-capable engine sees the picture.
    """
    tier = cr.select_tier(
        "what is this?",
        has_image=True,
        has_document=False,
        ocr_available=True,
        image_capable=_CAPABLE,
    )
    assert tier in _CAPABLE
    assert cr.classify("hi", has_image=True, ocr_available=True) == "image"


def test_ct_archive_ignores_ocr_and_stays_very_heavy():
    """An archive is the 'huge work' signal regardless of OCR."""
    assert (
        cr.classify("hi", has_image=False, has_document=False, has_archive=True, ocr_available=True)
        == "very_heavy"
    )


# ---------------------------------------------------------------------------
# needs_web_search — the router's conservative "does this turn need the live
# web?" heuristic (2026-09-29). Fires only on strong fresh-info signals so an
# auto Brave query (billed) is not spent on questions the model can answer from
# its own knowledge. An explicit composer toggle overrides it in the endpoint.
# ---------------------------------------------------------------------------


def test_ct_needs_web_search_fires_on_fresh_info_english():
    for prompt in [
        "what is the latest news on AI?",
        "who won the match today?",
        "current bitcoin price",
        "weather tomorrow in Tehran",
    ]:
        assert cr.needs_web_search(prompt) is True, prompt


def test_ct_needs_web_search_fires_on_fresh_info_persian():
    for prompt in ["قیمت دلار امروز چند است؟", "آخرین اخبار هوش مصنوعی", "نتیجه بازی چی شد؟"]:
        assert cr.needs_web_search(prompt) is True, prompt


def test_ct_needs_web_search_is_quiet_on_timeless_questions():
    for prompt in [
        "explain how recursion works",
        "write a python function to sort a list",
        "معماری میکروسرویس را توضیح بده",
        "",
        None,
    ]:
        assert cr.needs_web_search(prompt) is False, prompt


# ---------------------------------------------------------------------------
# needs_agent_delegation — the router's "is this a multi-step task to DO, not a
# question to answer?" heuristic (Phase 3). Conservative: a delegated agent run
# is long and billable, and it is consulted only when delegation is enabled AND
# configured, so it can never spawn a run the operator has not armed.
# ---------------------------------------------------------------------------


def test_ct_needs_agent_delegation_fires_on_task_phrasing():
    for prompt in [
        "research the top 5 CRMs and build a report",
        "compare prices and find the cheapest flight",
        "go and download the invoices",
        "برام یک گزارش بساز از بازار ارز",
        "این فایل‌ها را بررسی کن و مقایسه کن",
    ]:
        assert cr.needs_agent_delegation(prompt) is True, prompt


def test_ct_needs_agent_delegation_quiet_on_plain_questions():
    for prompt in [
        "what is the capital of France?",
        "explain how TCP works",
        "recursion را توضیح بده",
        "",
        None,
    ]:
        assert cr.needs_agent_delegation(prompt) is False, prompt
