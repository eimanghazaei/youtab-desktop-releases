"""ADR-0047 — ACL enforcement (allow ∧ ¬deny) proofs.

Covers the invariants: a granted tool runs; an explicit deny rule beats
an allow (ND-05); absence of a grant is denial (ND-04); a NULL ACL is
inherit, never deny-all (nullable/backfill core); and the contract-backed
path routes through the existing ``enforce_tool_acl_async`` (binding, not
rebuilding).
"""

from __future__ import annotations

import pytest

from app.agents.tools.models import (
    RefusalReason,
    ToolCall,
    ToolOutcomeStatus,
)
from app.cognitive.agents.models import ToolACL
from app.cognitive.loop.models import FailClosedMarker
from tests.tool_executor.conftest import FIXTURE_TOOL


async def test_allowed_tool_executes(executor, handler, scope):
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL, arguments={"x": 1}), scope=scope, acl=acl
    )
    assert out.status is ToolOutcomeStatus.OK
    assert out.executed is True
    assert out.result == {"echoed": True}
    assert handler.calls == 1


async def test_explicit_deny_beats_allow(executor, handler, scope):
    # The tool is in BOTH lists — the deny rule must win (ND-05).
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,), denied_tools=(FIXTURE_TOOL,))
    out = await executor.execute(ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=acl)
    assert out.status is ToolOutcomeStatus.DENIED
    assert out.refusal_reason is RefusalReason.ACL_DENY_RULE
    assert out.executed is False
    assert out.result is None
    # A denied tool is never run — no fabricated success.
    assert handler.calls == 0


async def test_absent_grant_is_denied(executor, handler, scope):
    acl = ToolACL(allowed_tools=("some.other.tool",))
    out = await executor.execute(ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=acl)
    assert out.status is ToolOutcomeStatus.DENIED
    assert out.refusal_reason is RefusalReason.ACL_ABSENT_GRANT
    assert handler.calls == 0


async def test_null_acl_is_inherit_not_deny_all(executor, handler, scope):
    """A ``None`` ACL must be a *distinct* inherit outcome, never the
    same as an empty deny-all ACL."""
    inherit = await executor.execute(ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=None)
    deny_all = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=ToolACL(allowed_tools=())
    )
    assert inherit.status is ToolOutcomeStatus.INHERIT_UNCONFIGURED
    assert inherit.status is not ToolOutcomeStatus.DENIED
    # An explicit empty allow-list IS deny-all — the two are distinct.
    assert deny_all.status is ToolOutcomeStatus.DENIED
    assert inherit.status is not deny_all.status
    assert handler.calls == 0


async def test_unknown_tool_is_typed_refusal(executor, scope):
    out = await executor.execute(
        ToolCall(tool_name="not.registered"),
        scope=scope,
        acl=ToolACL(allowed_tools=("not.registered",)),
    )
    assert out.status is ToolOutcomeStatus.UNKNOWN_TOOL
    assert out.refusal_reason is RefusalReason.UNKNOWN_TOOL
    assert out.executed is False


async def test_contract_path_uses_enforce_tool_acl_async(executor, handler, scope, monkeypatch):
    """When a principal role is named, the executor enforces via the
    existing ``enforce_tool_acl_async`` — a returned marker denies."""
    seen: dict[str, object] = {}

    async def fake_enforce(*, role_id, tool_id, scope):
        seen["role_id"] = role_id
        seen["tool_id"] = tool_id
        return FailClosedMarker(
            trigger="tool_acl_denied",
            role_id=role_id,
            subject_id=tool_id,
            reservation_phase="6.6",
        )

    async def fake_resolve(*, role_ref, scope):
        return ToolACL(allowed_tools=(), denied_tools=(FIXTURE_TOOL,))

    monkeypatch.setattr("app.cognitive.agents.executor.enforce_tool_acl_async", fake_enforce)
    monkeypatch.setattr("app.cognitive.agents.executor.resolve_role_acl_async", fake_resolve)

    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL, principal_role_id="role_planner_default"),
        scope=scope,
    )
    assert seen == {"role_id": "role_planner_default", "tool_id": FIXTURE_TOOL}
    assert out.status is ToolOutcomeStatus.DENIED
    assert out.refusal_reason is RefusalReason.ACL_DENY_RULE
    assert handler.calls == 0


async def test_contract_path_permits_when_marker_none_and_acl_grants(
    executor, handler, scope, monkeypatch
):
    async def fake_enforce(*, role_id, tool_id, scope):
        return None  # not denied

    async def fake_resolve(*, role_ref, scope):
        return ToolACL(allowed_tools=(FIXTURE_TOOL,))

    monkeypatch.setattr("app.cognitive.agents.executor.enforce_tool_acl_async", fake_enforce)
    monkeypatch.setattr("app.cognitive.agents.executor.resolve_role_acl_async", fake_resolve)
    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL, principal_role_id="role_research_default"),
        scope=scope,
    )
    assert out.status is ToolOutcomeStatus.OK
    assert handler.calls == 1


async def test_contract_path_dormant_is_inherit(executor, handler, scope, monkeypatch):
    """Flag-off / role-absent (marker None, resolved None) is inherit,
    not deny — the dormant substrate must not hard-deny."""

    async def fake_enforce(*, role_id, tool_id, scope):
        return None

    async def fake_resolve(*, role_ref, scope):
        return None

    monkeypatch.setattr("app.cognitive.agents.executor.enforce_tool_acl_async", fake_enforce)
    monkeypatch.setattr("app.cognitive.agents.executor.resolve_role_acl_async", fake_resolve)
    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL, principal_role_id="role_planner_default"),
        scope=scope,
    )
    assert out.status is ToolOutcomeStatus.INHERIT_UNCONFIGURED
    assert handler.calls == 0
