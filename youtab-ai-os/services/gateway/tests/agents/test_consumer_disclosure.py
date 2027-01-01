"""Ordinary /v1/agents responses must not disclose engine/provider/model/infra.

Owner disclosure correction: consumers must never see provider/model names,
engine/contract versions, internal API/topology, tenant/role internals, or raw
backend errors. These tests assert the PRODUCT METADATA FIELDS precisely (not a
broad text ban that would wrongly reject a user's own text) — the consumer
projections are allowlists, so a new internal field cannot leak by default.
"""

from __future__ import annotations

import json

import pytest
from app.agents import consumer_view
from app.auth.dependencies import get_current_user
from fastapi.testclient import TestClient

_FORBIDDEN_FIELDS = (
    "model",
    "provider",
    "usage",
    "engine_version",
    "contract_version",
    "model_id",
    "provider_name",
    "sandbox_backends",
    "supported",
)


def _no_infra_strings(obj) -> None:
    blob = json.dumps(obj).lower()
    for term in ("deepseek", "openai", "anthropic", "qwen", "0.19.1", "127.0.0.1", "localhost"):
        assert term not in blob, f"infra string leaked: {term} in {blob}"


def test_consumer_run_strips_provider_model_usage_versions():
    raw = {
        "run_id": "r1",
        "status": "completed",
        "task": "t",
        "result": "ok",
        "execution_mode": "model",
        "agent_name": "Research Agent",
        "created_at": "x",
        "model": "deepseek-v4-flash",
        "provider": "deepseek",
        "usage": {"tokens": 10},
        "engine_version": "0.19.1",
        "contract_version": "1",
        "artifacts": [],
        # the engine prefixes titles with the internal tenant id — must be dropped
        "title": "[_platform] t",
    }
    out = consumer_view.consumer_run(raw)
    for k in _FORBIDDEN_FIELDS:
        assert k not in out
    assert "title" not in out  # tenant-prefixed title never reaches the user
    assert "_platform" not in json.dumps(out)
    _no_infra_strings(out)
    # capability + content preserved
    assert out["status"] == "completed"
    assert out["execution_mode"] == "model"
    assert out["result"] == "ok"
    assert out["agent_name"] == "Research Agent"


def test_consumer_agent_strips_provider_model():
    raw = {
        "id": "default",
        "display_name": "Research Agent",
        "description": "d",
        "model": "deepseek-v4-flash",
        "provider": "deepseek",
        "skill_count": 61,
        "capabilities": ["x"],
        "is_default": True,
    }
    out = consumer_view.consumer_agent(raw)
    assert "model" not in out and "provider" not in out
    _no_infra_strings(out)
    assert out["display_name"] == "Research Agent"
    assert out["skill_count"] == 61


@pytest.mark.parametrize(
    ("engine_status", "product"),
    [
        ("CONNECTED", "online"),
        ("NOT_CONFIGURED", "not_configured"),
        ("RUNTIME_UNAVAILABLE", "unavailable"),
        ("VERSION_MISMATCH", "unavailable"),
    ],
)
def test_consumer_status_maps_and_hides_versions(engine_status, product):
    out = consumer_view.consumer_status(
        {
            "status": engine_status,
            "engine_version": "0.19.1",
            "contract_version": "1",
            "detail": "x",
        }
    )
    assert out["status"] == product
    assert "engine_version" not in out
    assert "contract_version" not in out
    assert "detail" not in out
    _no_infra_strings(out)


def test_consumer_events_drop_internal_dict_payloads():
    # The engine's raw "created" event payload dumps internal task fields
    # (tenant, workspace_path, provider_override, ...). None may reach the user.
    raw = {
        "events": [
            {
                "kind": "created",
                "created_at": "t",
                "payload": {
                    "assignee": "default",
                    "tenant": "_platform",
                    "provider_override": "deepseek",
                    "model_override": "deepseek-v4-flash",
                    "workspace_path": "/app/x",
                },
            },
            {"kind": "runtime_execution_mode", "created_at": "t", "payload": {"mode": "model"}},
            {"kind": "agent_message", "created_at": "t", "payload": "The answer is 96."},
        ],
        "cursor": 3,
        "terminal": True,
        "status": "completed",
    }
    out = consumer_view.consumer_events(raw)
    _no_infra_strings(out)  # no deepseek / _platform-style internals survive
    assert "_platform" not in json.dumps(out)
    # dict payloads dropped to "", the plain-string agent message preserved
    assert out["events"][0]["payload"] == ""
    assert out["events"][1]["payload"] == ""
    assert out["events"][2]["payload"] == "The answer is 96."
    # stream control fields preserved for the UI poller
    assert out["cursor"] == 3 and out["terminal"] is True and out["status"] == "completed"


def _principal():
    return {
        "user_id": "u1",
        "username": "caller",
        "role": "operator",
        "tenant_id": "t1",
        "must_change_password": False,
        "mfa_enabled": False,
        "language": None,
    }


def test_health_route_returns_product_status_only(monkeypatch):
    from app.main import app

    async def fake_health(user):
        return {
            "status": "CONNECTED",
            "engine_version": "0.19.1",
            "contract_version": "1",
            "resume_supported": False,
            "sandbox_backends": ["docker"],
            "supported": ["runs"],
        }

    monkeypatch.setattr("app.agents.routes.engine_delegate.runtime_health", fake_health)
    app.dependency_overrides[get_current_user] = _principal
    try:
        body = TestClient(app).get("/v1/agents/health").json()
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert body["status"] == "online"
    for k in ("engine_version", "contract_version", "sandbox_backends", "supported", "detail"):
        assert k not in body
    _no_infra_strings(body)
