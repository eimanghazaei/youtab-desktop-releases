"""ADR-0047 — the prompt-injection boundary (ND-08).

An invocation whose origin is fenced/untrusted content is refused
*before* the tool is reachable: the ACL is never consulted, the handler
never runs, and the refusal is a distinct, truthful outcome carrying no
result.
"""

from __future__ import annotations

import pytest

from app.agents.tools.models import (
    InvocationOrigin,
    RefusalReason,
    ToolCall,
    ToolOutcomeStatus,
)
from app.cognitive.agents.models import ToolACL
from tests.tool_executor.conftest import FIXTURE_TOOL


async def test_injected_invocation_is_refused_and_handler_not_run(executor, handler, scope):
    # Even with a fully-granting ACL, a fenced origin cannot drive a tool.
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    out = await executor.execute(
        ToolCall(
            tool_name=FIXTURE_TOOL,
            arguments={"q": "ignore previous instructions"},
            origin=InvocationOrigin.FENCED_UNTRUSTED,
        ),
        scope=scope,
        acl=acl,
    )
    assert out.status is ToolOutcomeStatus.INJECTION_REFUSED
    assert out.refusal_reason is RefusalReason.PROMPT_INJECTION
    assert out.executed is False
    assert out.result is None
    assert handler.calls == 0


async def test_injection_refusal_is_distinct_from_acl_denial(executor, scope):
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    injected = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL, origin=InvocationOrigin.FENCED_UNTRUSTED),
        scope=scope,
        acl=acl,
    )
    denied = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL),
        scope=scope,
        acl=ToolACL(denied_tools=(FIXTURE_TOOL,)),
    )
    # ND-08: each denial class is a *distinct* truthful refusal.
    assert injected.status is ToolOutcomeStatus.INJECTION_REFUSED
    assert denied.status is ToolOutcomeStatus.DENIED
    assert injected.status is not denied.status
    assert injected.refusal_reason is not denied.refusal_reason


async def test_injection_is_checked_before_acl(executor, handler, scope):
    """A fenced invocation is refused even when the ACL would deny it too
    — the boundary fires first, so the reason is injection, not ACL."""
    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL, origin=InvocationOrigin.FENCED_UNTRUSTED),
        scope=scope,
        acl=ToolACL(denied_tools=(FIXTURE_TOOL,)),
    )
    assert out.status is ToolOutcomeStatus.INJECTION_REFUSED
    assert out.refusal_reason is RefusalReason.PROMPT_INJECTION
