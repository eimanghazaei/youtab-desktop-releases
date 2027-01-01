"""Unit tests for the /v1/inference governance seam (app.inference.usage_gate).

The seam maps whatever is about to run onto a logical profile and runs the SAME
reserve -> engine -> settle path that governs chat, so the legacy /v1/chat and
/v1/inference surfaces cannot reach an Engine un-metered. These tests pin:

* the engine -> profile mapping (and that an unmappable Engine fails closed),
* that an unresolvable Engine is refused with a 503 rather than served by a stub,
* the reserve-before / settle-after ordering,
* fail-closed on a genuine ceiling (UsageRefused propagates),
* no provider call or settlement when governance is unavailable.

Why several assertions here changed
-----------------------------------
This suite used to pin a provider-name table::

    assert inference_binding_for_provider("youtab") == ("ollama.qwen3_5_9b", "eco.v01")
    assert inference_provider_name() == "youtab"      # when AI_PROVIDER is unset

Both assertions were pinning the defect. ``youtab`` is the in-process stub that
performs no inference, and the first line is the accounting rule that made its
fabricated turns meter cleanly against a real Engine's exempt profile; the second
is the default that turned *unconfigured* into *configured to fake it*. The
replacements below assert the opposite property in each case, so reverting the
fix fails them.
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.router import ProviderConfigurationError
from app.inference.usage_gate import (
    estimate_text_tokens,
    governed_chat,
    inference_binding_for_engine,
    inference_provider_name,
)
from app.usage.contracts import UsageRefusalCode, UsageRefused

#: A resolved Engine, as ``get_provider`` now returns it: the adapter carries the
#: engine id so the ledger records what actually executes.
_ENGINE = "ollama.qwen3_5_9b"


def _resolved_engine(*, engine_id: str = _ENGINE, reply: str = "hi"):
    async def fake_chat(message):
        return {"provider": "ollama", "engine_id": engine_id, "message": reply}

    adapter = MagicMock()
    adapter.engine_id = engine_id
    adapter.performs_inference = True
    adapter.chat = fake_chat
    return adapter


def test_binding_resolves_the_profile_from_the_engine():
    """The profile is looked up for the Engine, not for a provider name.

    The engine id is passed in by the caller from the adapter that is about to
    run, so the reservation cannot name a different Engine from the one that
    executes — which is precisely what the old provider-name table allowed.
    """
    assert inference_binding_for_engine(_ENGINE) == (_ENGINE, "eco.v01")
    assert inference_binding_for_engine("openai.gpt_4o") == ("openai.gpt_4o", "homa")


def test_binding_returns_none_for_an_unmappable_engine():
    assert inference_binding_for_engine("youtab.youtab_1_v0") is None
    assert inference_binding_for_engine("invented.engine") is None
    assert inference_binding_for_engine("") is None


def test_the_legacy_provider_name_no_longer_defaults_to_the_stub():
    """Unset and empty both report ``""`` — never the name of the stub.

    ``os.getenv("AI_PROVIDER", "youtab")`` made three distinct states — unset,
    declared-but-empty, and deliberately set to ``youtab`` — indistinguishable,
    and all three selected an adapter that performed no inference. Nothing routes
    on this value any more; it is reported verbatim so an operator can see what
    the environment actually says.
    """
    with patch.dict(os.environ, {"AI_PROVIDER": "anthropic"}):
        assert inference_provider_name() == "anthropic"
    with patch.dict(os.environ, {"AI_PROVIDER": ""}):
        assert inference_provider_name() == ""
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("AI_PROVIDER", None)
        assert inference_provider_name() == ""


def test_estimate_text_tokens_floors_at_one():
    assert estimate_text_tokens("") == 1
    assert estimate_text_tokens("abcd") == 1
    assert estimate_text_tokens("abcdefgh") == 2


def test_governed_chat_reserves_before_and_settles_after():
    order = []
    reservation = SimpleNamespace(reservation_id="res_x")

    def fake_reserve(*args, **kwargs):
        order.append("reserve")
        return reservation

    def fake_settle(*args, **kwargs):
        order.append("settle")

    adapter = MagicMock()
    adapter.engine_id = _ENGINE

    async def fake_chat(message):
        order.append("chat")
        return {"provider": "ollama", "engine_id": _ENGINE, "message": "hi"}

    adapter.chat = fake_chat

    with (
        patch("app.inference.usage_gate.reserve_turn", side_effect=fake_reserve),
        patch("app.inference.usage_gate.settle_turn", side_effect=fake_settle),
        patch("app.inference.usage_gate.get_provider", return_value=adapter),
    ):
        result = asyncio.run(
            governed_chat(
                tenant_id="org_x", user_id="u1", message="hello", session_factory=MagicMock()
            )
        )

    assert order == ["reserve", "chat", "settle"]
    assert result["message"] == "hi"


def test_governed_chat_reserves_against_the_engine_that_runs():
    """The ledger's engine id comes from the resolved adapter, not from a table."""
    seen = {}

    def fake_reserve(*args, **kwargs):
        seen["reserve_engine"] = kwargs.get("engine_id")
        seen["reserve_profile"] = kwargs.get("profile_id")
        return SimpleNamespace(reservation_id="res_x")

    def fake_settle(*args, **kwargs):
        seen["settle_engine"] = kwargs.get("engine_id")

    with (
        patch("app.inference.usage_gate.reserve_turn", side_effect=fake_reserve),
        patch("app.inference.usage_gate.settle_turn", side_effect=fake_settle),
        patch("app.inference.usage_gate.get_provider", return_value=_resolved_engine()),
    ):
        asyncio.run(
            governed_chat(
                tenant_id="org_x", user_id="u1", message="hello", session_factory=MagicMock()
            )
        )

    assert seen["reserve_engine"] == _ENGINE
    assert seen["settle_engine"] == _ENGINE
    assert seen["reserve_profile"] == "eco.v01"


def test_governed_chat_refuses_when_no_engine_can_be_resolved():
    """An unconfigured deployment gets an explicit 503, never a plausible 200.

    This is the case production was in: ``AI_PROVIDER`` named something that
    resolved to the in-process stub, and the surface returned HTTP 200 with
    ``"Youtab Core processed: ..."`` in the body.
    """
    refusal = ProviderConfigurationError(purpose="inference", reason="no_engine_assigned")
    reserved = []

    with (
        patch("app.inference.usage_gate.get_provider", side_effect=refusal),
        patch(
            "app.inference.usage_gate.reserve_turn", side_effect=lambda *a, **k: reserved.append(1)
        ),
    ):
        try:
            asyncio.run(
                governed_chat(
                    tenant_id="org_x", user_id="u1", message="hi", session_factory=MagicMock()
                )
            )
        except Exception as exc:  # raise_problem -> Problem HTTP exception
            assert getattr(exc, "status_code", None) == 503
            assert exc.detail["type_slug"] == "inference/engine-unavailable"
        else:  # pragma: no cover - an unresolvable engine must not serve
            raise AssertionError("an unresolvable engine was served")

    # Resolution happens BEFORE the reservation: a refused turn must not leave a
    # reservation behind for a turn that never ran.
    assert reserved == []


def test_governed_chat_refuses_an_engine_it_cannot_meter():
    """An Engine outside the profile catalogue is refused, never served un-metered."""
    with patch(
        "app.inference.usage_gate.get_provider",
        return_value=_resolved_engine(engine_id="youtab.youtab_1_v0"),
    ):
        try:
            asyncio.run(
                governed_chat(
                    tenant_id="org_x", user_id="u1", message="hi", session_factory=MagicMock()
                )
            )
        except Exception as exc:  # raise_problem -> Problem HTTP exception
            assert getattr(exc, "status_code", None) == 503
            assert exc.detail["type_slug"] == "inference/provider-unmapped"
        else:  # pragma: no cover - an unmappable engine must not serve
            raise AssertionError("unmappable engine was served")


def test_governed_chat_propagates_a_genuine_ceiling_and_skips_settle():
    refused = UsageRefused(UsageRefusalCode.COST_HARD_CEILING, "ceiling reached")
    settled = []

    def fake_settle(*args, **kwargs):
        settled.append(1)

    with (
        patch("app.inference.usage_gate.get_provider", return_value=_resolved_engine()),
        patch("app.inference.usage_gate.reserve_turn", side_effect=refused),
        patch("app.inference.usage_gate.settle_turn", side_effect=fake_settle),
    ):
        try:
            asyncio.run(
                governed_chat(
                    tenant_id="org_x", user_id="u1", message="hi", session_factory=MagicMock()
                )
            )
        except UsageRefused as caught:
            assert caught is refused
        else:  # pragma: no cover - the ceiling must propagate
            raise AssertionError("UsageRefused was swallowed")

    assert settled == []


def test_governed_chat_refuses_without_metering_authority():
    provider = _resolved_engine()
    provider.chat = AsyncMock()
    refused = UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "missing policy")
    with (
        patch("app.inference.usage_gate.get_provider", return_value=provider),
        patch("app.inference.usage_gate.reserve_turn", side_effect=refused),
        patch("app.inference.usage_gate.settle_turn") as settle,
        pytest.raises(UsageRefused) as exc,
    ):
        asyncio.run(
            governed_chat(
                tenant_id="org_x", user_id="u1", message="hi", session_factory=MagicMock()
            )
        )
    assert exc.value is refused
    provider.chat.assert_not_called()
    settle.assert_not_called()
