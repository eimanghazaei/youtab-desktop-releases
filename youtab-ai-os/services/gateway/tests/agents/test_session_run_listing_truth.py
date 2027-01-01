"""Session run listing never turns an engine failure into empty success."""

from __future__ import annotations

import pytest
from app.agents import engine_delegate
from app.agents.runtime_connector import AgentRuntimeError
from fastapi import HTTPException


def _user() -> dict:
    return {"tenant_id": "tenant-a", "user_id": "user-a", "role": "member"}


class _Connector:
    def __init__(self, outcomes: dict[str, dict | AgentRuntimeError]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[str, dict]] = []

    async def get_run(self, run_id: str, **identity) -> dict:
        self.calls.append((run_id, identity))
        outcome = self.outcomes[run_id]
        if isinstance(outcome, AgentRuntimeError):
            raise outcome
        return outcome


def _wire(monkeypatch, outcomes):
    connector = _Connector(outcomes)
    ownership_calls = []

    def run_ids_for_session(**scope):
        ownership_calls.append(scope)
        return list(outcomes)

    monkeypatch.setattr(engine_delegate, "get_runtime_connector", lambda: connector)
    monkeypatch.setattr("app.agents.session_run_store.run_ids_for_session", run_ids_for_session)
    return connector, ownership_calls


@pytest.mark.asyncio
async def test_only_actual_missing_and_tombstoned_runs_are_omitted(monkeypatch) -> None:
    connector, ownership_calls = _wire(
        monkeypatch,
        {
            "live": {"run_id": "live", "status": "completed"},
            "missing": AgentRuntimeError("run_not_found", "gone", 404),
            "tombstone-error": AgentRuntimeError("run_tombstoned", "deleted", 410),
            "tombstone-row": {"run_id": "tombstone-row", "status": "tombstoned"},
        },
    )

    result = await engine_delegate.list_session_runs(_user(), "session-a")

    assert result == {"runs": [{"run_id": "live", "status": "completed"}], "total": 1}
    assert ownership_calls == [
        {"tenant_id": "tenant-a", "user_id": "user-a", "session_id": "session-a"}
    ]
    assert all(call[1]["tenant_id"] == "tenant-a" for call in connector.calls)
    assert all(call[1]["user_id"] == "user-a" for call in connector.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (AgentRuntimeError("timeout", "engine timed out", 504), 504, "timeout"),
        (
            AgentRuntimeError("runtime_unavailable", "engine unavailable", 503),
            503,
            "runtime_unavailable",
        ),
        (
            AgentRuntimeError("runtime_unauthorized", "service auth rejected", 502),
            502,
            "runtime_unauthorized",
        ),
        (
            AgentRuntimeError("runtime_forbidden", "identity rejected", 502),
            502,
            "runtime_forbidden",
        ),
    ],
)
async def test_engine_failure_never_returns_partial_or_empty_success(
    monkeypatch, error: AgentRuntimeError, status: int, code: str
) -> None:
    _wire(
        monkeypatch,
        {
            "already-fetched": {"run_id": "already-fetched", "status": "completed"},
            "failed": error,
            "never-reached": {"run_id": "never-reached", "status": "completed"},
        },
    )

    with pytest.raises(HTTPException) as failure:
        await engine_delegate.list_session_runs(_user(), "session-a")

    assert failure.value.status_code == status
    assert failure.value.detail == {"error": {"code": code, "message": error.message}}


@pytest.mark.asyncio
async def test_generic_or_wrong_object_404_is_not_proof_that_the_run_is_missing(
    monkeypatch,
) -> None:
    _wire(
        monkeypatch,
        {
            "generic": AgentRuntimeError("not_found", "endpoint or object not found", 404),
            "wrong-object": AgentRuntimeError("agent_not_found", "agent missing", 404),
        },
    )

    with pytest.raises(HTTPException) as failure:
        await engine_delegate.list_session_runs(_user(), "session-a")
    assert failure.value.detail["error"]["code"] == "not_found"
