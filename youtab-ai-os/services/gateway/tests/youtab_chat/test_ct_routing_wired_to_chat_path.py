"""Contract tests — capability routing must stay connected to the real Chat path.

`capability_routing` shipped in #163 and was never called by `endpoint.py`.
Its unit tests passed the whole time, because they invoked `select_tier()`
directly. Production therefore emitted zero `capability_routing` lines and the
module was, in effect, dead code that looked healthy.

These tests assert the WIRING, not the logic: if the call is removed from the
endpoint, or the evidence line stops being emitted on a real request, they go
red. That is deliberately a different failure mode from the unit tests.
"""

from __future__ import annotations

import ast
import inspect
import logging
import pathlib

from app.core.brand_lint import find_brand_leaks


def test_ct_endpoint_source_actually_calls_the_routing_seam():
    """Static proof: the call exists in the live request handler, not a helper."""
    import app.youtab_chat.endpoint as endpoint

    src = pathlib.Path(endpoint.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    # ADR-0038 split the route: `post_chat_message` opens the cognitive turn and
    # wraps the rest in the Brain's setup guard; `_serve_chat_turn` is the linear
    # pipeline it delegates to. The property under test is unchanged — this walks
    # the whole chat turn rather than one function name, so it still goes red if
    # the call disappears from the request path.
    handlers = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.AsyncFunctionDef)
        and n.name in ("post_chat_message", "_serve_chat_turn")
    ]
    assert len(handlers) == 2, "the chat turn is no longer where this guard looks"
    called = {
        n.func.id
        for handler in handlers
        for n in ast.walk(handler)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "emit_routing_evidence" in called, (
        "capability routing is no longer called on the chat turn — " "it has become dead code again"
    )


def test_ct_evidence_is_emitted_and_sanitized(caplog):
    """Runtime proof: a real decision object produces one greppable line."""
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat.capability_routing import emit_routing_evidence

    class _Decision:
        model_identity = ModelIdentity(
            provider="ollama", family=ModelFamily.QWEN, variant="qwen3.5:9b"
        )

    with caplog.at_level(logging.WARNING):
        emit_routing_evidence(decision=_Decision(), prompt="my private question", has_image=False)

    lines = [r.getMessage() for r in caplog.records if "capability_routing" in r.getMessage()]
    assert lines, "no routing evidence emitted on a real decision"
    blob = "\n".join(lines)
    for field in ("selected_tier=", "engine_provider=", "model=", "fallback_used="):
        assert field in blob, f"evidence missing {field}"
    assert "my private question" not in blob, "prompt text leaked into routing evidence"


def test_ct_image_to_blind_engine_is_named_at_the_moment_it_happens(caplog):
    """The production root cause must announce itself, not pass silently."""
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat.capability_routing import emit_routing_evidence

    class _Decision:
        model_identity = ModelIdentity(
            provider="ollama", family=ModelFamily.QWEN, variant="qwen3.5:9b"
        )

    with caplog.at_level(logging.WARNING):
        emit_routing_evidence(decision=_Decision(), prompt="what is this?", has_image=True)

    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "outcome=image_sent_to_non_image_engine" in blob


def test_ct_evidence_emitter_never_raises_on_a_degenerate_decision():
    """Routing evidence must never be able to break a chat request."""
    from app.youtab_chat.capability_routing import emit_routing_evidence

    class _Broken:
        model_identity = None

    emit_routing_evidence(decision=_Broken(), prompt=None, has_image=False)


def test_ct_emitted_tier_names_are_brand_clean(caplog):
    """Tier names in evidence must satisfy ADR-0020 L1 like any other surface."""
    from app.youtab_chat.capability_routing import (
        TIER_ECO,
        TIER_HOMA,
        TIER_PIROUZ,
        select_tier,
    )

    for tier in (TIER_ECO, TIER_HOMA, TIER_PIROUZ):
        assert find_brand_leaks(tier) == []
    assert find_brand_leaks(select_tier("hi", has_image=False, image_capable=[TIER_HOMA])) == []


def test_ct_select_tier_is_reachable_from_the_wired_seam():
    """The seam must actually use select_tier, not reimplement selection."""
    import app.youtab_chat.capability_routing as cr

    src = inspect.getsource(cr.emit_routing_evidence)
    assert "select_tier(" in src
