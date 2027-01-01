"""Security boundary for legacy Agent calls that carry only a language.

Language selection remains covered by ``tests/i18n`` and by the verified
runtime integration test. It must never act as an alternate admission path:
without a server-owned goal profile, no strategy, persistence, replay, or
memory work may begin.
"""

from __future__ import annotations

import pytest
from app.agents.runtime import run_agent_async


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [None, "fa-IR", "nl-NL"])
async def test_language_cannot_bypass_goal_profile_admission(monkeypatch, language) -> None:
    strategy_called = False

    def forbidden_strategy(_name):
        nonlocal strategy_called
        strategy_called = True
        raise AssertionError("strategy must not be selected before trusted admission")

    monkeypatch.setattr(
        "app.agents.runtime.get_agent_for",
        lambda *_args, **_kwargs: {
            "id": "agent-1",
            "name": "planner",
            "version": 1,
            "permissions": ["read_rag"],
        },
    )
    monkeypatch.setattr("app.agents.runtime.get_strategy", forbidden_strategy)

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-1",
        tenant_id="tenant-1",
        task="hello",
        language=language,
    )

    assert result == {
        "ok": False,
        "agent": "planner",
        "status": "blocked",
        "response": "",
        "error": {
            "kind": "goal_profile_required",
            "message": "A trusted goal profile is required before Agent execution.",
        },
    }
    assert strategy_called is False


@pytest.mark.asyncio
async def test_agent_text_without_a_contract_never_becomes_completed_or_verified_memory(
    monkeypatch,
) -> None:
    """Retain ADR-0042's named no-fake-completion evidence after lockdown."""

    monkeypatch.setattr(
        "app.agents.runtime.get_agent_for",
        lambda *_args, **_kwargs: {
            "id": "agent-1",
            "name": "planner",
            "version": 1,
            "permissions": ["read_rag", "write_memory"],
        },
    )

    result = await run_agent_async(
        agent_name="planner",
        user_id="user-1",
        tenant_id="tenant-1",
        task="declare an unproved business objective complete",
    )

    assert result["ok"] is False
    assert result["status"] == "blocked"
    assert result["response"] == ""
    assert result["error"]["kind"] == "goal_profile_required"
