"""Tests for ``GET /v1/agents/runs`` — the tenant+user scoped run list.

Runs are engine-owned (AR-PROD-01): ``routes.list_runs`` delegates to the engine
through the connector, forwarding the caller's **server-derived** identity, and
the engine enforces ownership per row (a tenant admin still cannot read another
user's runs). The gateway keeps control-plane input hygiene — clamp pagination,
refuse an unknown ``status`` filter, treat empty ``status`` as "no filter" — so a
bad filter never reaches the engine as a silent empty page. These tests pin that
seam by capturing what the connector is handed; no gateway DB is involved.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException


def principal(*, user_id: str = "user-001", tenant_id: str = "tenant-001") -> dict[str, object]:
    return {
        "user_id": user_id,
        "username": f"{user_id}@example.test",
        "role": "operator",
        "tenant_id": tenant_id,
        "must_change_password": False,
        "mfa_enabled": False,
        "language": None,
    }


ENGINE_RUNS = [
    {"run_id": "run-a", "status": "completed", "agent_name": "planner"},
    {"run_id": "run-b", "status": "failed", "agent_name": "planner"},
]


class _FakeConnector:
    """Stands in for the engine: records what identity/params it is handed and
    applies the same narrowing the engine would (status filter + page slice)."""

    def __init__(self, runs):
        self._runs = runs
        self.calls: list[dict] = []

    async def list_runs(self, **kwargs):
        self.calls.append(kwargs)
        runs = self._runs
        status = kwargs.get("status")
        if status is not None:
            runs = [r for r in runs if r["status"] == status]
        limit, offset = kwargs["limit"], kwargs["offset"]
        return {
            "runs": runs[offset : offset + limit],
            "total": len(runs),
            "limit": limit,
            "offset": offset,
            "runtime_available": True,
        }


def _wire(monkeypatch, runs=ENGINE_RUNS) -> _FakeConnector:
    conn = _FakeConnector(runs)
    monkeypatch.setattr("app.agents.engine_delegate.get_runtime_connector", lambda: conn)
    return conn


@pytest.mark.asyncio
async def test_lists_only_callers_own_runs(monkeypatch) -> None:
    from app.agents.routes import list_runs

    conn = _wire(monkeypatch)
    result = await list_runs(user=principal())

    # Isolation is identity-scoped: the caller's OWN tenant+user are forwarded to
    # the engine (never a request-body value); the engine enforces per-row
    # ownership. The gateway returns the engine's projection unchanged.
    assert conn.calls[0]["tenant_id"] == "tenant-001"
    assert conn.calls[0]["user_id"] == "user-001"
    assert {r["run_id"] for r in result["runs"]} == {"run-a", "run-b"}
    assert result["total"] == 2


@pytest.mark.asyncio
async def test_status_filter_narrows_and_rejects_unknown(monkeypatch) -> None:
    from app.agents.routes import list_runs

    conn = _wire(monkeypatch)

    only_failed = await list_runs(user=principal(), status="failed")
    assert {r["run_id"] for r in only_failed["runs"]} == {"run-b"}
    assert conn.calls[0]["status"] == "failed"

    with pytest.raises(HTTPException) as bad:
        await list_runs(user=principal(), status="totally-made-up")
    assert bad.value.status_code == 422
    # Refused at the gateway — the engine is never queried with the bad filter.
    assert all(c.get("status") != "totally-made-up" for c in conn.calls)


@pytest.mark.asyncio
async def test_empty_status_is_no_filter(monkeypatch) -> None:
    """The Runs UI sends ``?status=`` for "all" — that must mean no filter."""
    from app.agents.routes import list_runs

    conn = _wire(monkeypatch)
    result = await list_runs(user=principal(), status="")
    assert conn.calls[0]["status"] is None
    assert result["total"] == 2


@pytest.mark.asyncio
async def test_pagination_is_clamped(monkeypatch) -> None:
    from app.agents.routes import list_runs

    conn = _wire(monkeypatch)
    await list_runs(user=principal(), limit=9999, offset=-5)
    assert conn.calls[0]["limit"] == 100  # clamped down
    assert conn.calls[0]["offset"] == 0  # clamped up
