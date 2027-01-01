"""Contract tests — no substrate name may reach a user via an ERROR path.

ADR-0020 Layer 1 was enforced on the persona/response surface, but the
error surface was ungated: with the local engine host powered off, the SSE
error frame's ``detail`` read

    executor failed provider=ollama variant=qwen3.5:9b kind=transport_error

and the web-os client renders ``detail`` verbatim as the chat status line
(``web-os/chat.js`` — ``throw new Error(frameData.detail)`` →
``setStatus(error.message)``). That leaked BOTH ``ollama`` and ``qwen``.

These tests pin the whole user-facing error surface of Layer-1 chat, not just
the one reported string: the executor-failure frame, and every row of the
``errors.py`` mapping table that echoes an exception message into ``detail``.

The token set is imported rather than restated so a vendor added to
``FORBIDDEN_SUBSTRATE_TOKENS`` is enforced here automatically.
"""

from __future__ import annotations

import pytest
from app.core.brand_lint import FORBIDDEN_SUBSTRATE_TOKENS, find_brand_leaks
from app.youtab_chat.errors import _safe_detail
from app.youtab_chat.executors.protocol import ExecutorRuntimeError
from app.youtab_chat.executors.registry import ExecutorNotRegistered
from app.youtab_chat.model_registry import BRANDED_NAMES

# The real production pair at the time of the leak, plus the raw pairs the
# other tiers route to. Kept concrete: a generic "provider=x" fixture would
# not have caught the reported bug, because the leak came from real values.
_RAW_PAIRS = [
    ("ollama", "qwen3.5:9b"),
    ("ollama", "gemma3:12b"),
    ("openai", "gpt-4o"),
    ("anthropic", "claude-sonnet-5"),
    ("moonshot", "kimi-k3"),
]

_KINDS = ["transport_error", "http_error", "empty_choices", "some_future_kind"]


def _detail_for(provider: str, variant: str, kind: str) -> str:
    """Build the user-facing detail exactly as the SSE error path does."""
    # Imported lazily: endpoint.py pulls the full app chain, and the pure
    # brand-lint tests above must stay importable without it.
    from app.youtab_chat.endpoint import _branded_executor_error_detail

    exc = ExecutorRuntimeError(provider=provider, variant=variant, kind=kind)
    return _branded_executor_error_detail(exc)


@pytest.mark.parametrize("provider,variant", _RAW_PAIRS)
@pytest.mark.parametrize("kind", _KINDS)
def test_ct_executor_error_detail_never_leaks_substrate(provider, variant, kind):
    """The reported bug, generalised over every pair x every failure kind."""
    detail = _detail_for(provider, variant, kind)
    assert (
        find_brand_leaks(detail) == []
    ), f"substrate leaked for {provider}/{variant}/{kind}: {detail!r}"


def test_ct_the_exact_reported_leak_is_closed():
    """Regression pin: Mac off -> transport_error on the local Qwen pair."""
    detail = _detail_for("ollama", "qwen3.5:9b", "transport_error")
    assert "qwen" not in detail.lower()
    assert "ollama" not in detail.lower()
    # Positive assertion too: a scrubbed-to-empty message would pass the
    # negative check while telling the user nothing.
    assert "Eco v.01" in detail
    assert "not reachable" in detail


def test_ct_executor_error_detail_names_a_branded_tier():
    """Fails closed to a branded name, never a bare or raw identifier."""
    detail = _detail_for("ollama", "qwen3.5:9b", "transport_error")
    assert any(name in detail for name in BRANDED_NAMES)


def test_ct_unmapped_pair_still_branded():
    """An unregistered pair must fall back to a branded tier, not echo raw."""
    detail = _detail_for("some-new-vendor", "some-new-model-v9", "transport_error")
    assert find_brand_leaks(detail) == []
    assert any(name in detail for name in BRANDED_NAMES)


# ---------------------------------------------------------------------------
# errors.py mapping table — detail=_safe_detail(exc)
# ---------------------------------------------------------------------------


def test_ct_executor_not_registered_detail_is_scrubbed():
    """``ExecutorNotRegistered`` embeds the raw pair in its own message."""
    exc = ExecutorNotRegistered(provider="ollama", variant="qwen3.5:9b")
    assert "qwen" in str(exc).lower()  # the source really is leaky
    assert find_brand_leaks(_safe_detail(exc)) == []  # the user-facing text is not


@pytest.mark.parametrize("token", FORBIDDEN_SUBSTRATE_TOKENS)
def test_ct_safe_detail_catches_every_forbidden_token(token):
    assert find_brand_leaks(_safe_detail(RuntimeError(f"failed talking to {token}"))) == []


def test_ct_safe_detail_preserves_clean_messages():
    """The gate must not blank out legitimate, already-clean detail text."""
    exc = RuntimeError("Daily budget envelope exceeded for this workspace.")
    assert _safe_detail(exc) == "Daily budget envelope exceeded for this workspace."
