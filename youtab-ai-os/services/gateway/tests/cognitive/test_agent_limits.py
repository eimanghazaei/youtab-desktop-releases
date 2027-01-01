"""Phase 6.5.1 — property tests for app.cognitive.agents.limits."""

from __future__ import annotations

import importlib

import pytest

from app.cognitive.agents import limits


def test_max_roles_per_tenant_default() -> None:
    assert limits.MAX_ROLES_PER_TENANT == 50


def test_max_tools_per_tenant_default() -> None:
    assert limits.MAX_TOOLS_PER_TENANT == 200


def test_max_workflow_chain_depth_default() -> None:
    assert limits.MAX_WORKFLOW_CHAIN_DEPTH == 12


def test_max_tool_name_bytes_default() -> None:
    assert limits.MAX_TOOL_NAME_BYTES == 64


# ---------------------------------------------------------------------------
# Env-var override.
# ---------------------------------------------------------------------------


def test_env_var_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_ROLES_PER_TENANT", "100")
    reloaded = importlib.reload(limits)
    try:
        assert reloaded.MAX_ROLES_PER_TENANT == 100
    finally:
        monkeypatch.delenv("AGENT_MAX_ROLES_PER_TENANT", raising=False)
        importlib.reload(limits)


def test_invalid_env_value_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_TOOLS_PER_TENANT", "not-a-number")
    reloaded = importlib.reload(limits)
    try:
        assert reloaded.MAX_TOOLS_PER_TENANT == 200
    finally:
        monkeypatch.delenv("AGENT_MAX_TOOLS_PER_TENANT", raising=False)
        importlib.reload(limits)


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


_EXPECTED_EXCEPTIONS: tuple[str, ...] = (
    "AgentLimitExceeded",
    "RolesPerTenantExceeded",
    "ToolsPerTenantExceeded",
    "WorkflowChainDepthExceeded",
    "ToolNameTooLong",
)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTIONS)
def test_exception_class_exists(name: str) -> None:
    assert hasattr(limits, name)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTIONS[1:])
def test_exception_inherits_from_base(name: str) -> None:
    cls = getattr(limits, name)
    assert issubclass(cls, limits.AgentLimitExceeded)


def test_base_exception_has_error_code_and_http_status() -> None:
    assert limits.AgentLimitExceeded.error_code == "agent_limit_exceeded"
    assert limits.AgentLimitExceeded.http_status == 413
