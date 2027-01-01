"""ADR-0047 — a handler timeout is a typed failure, not a hang.

The executor runs every handler under the descriptor's timeout. A slow
handler yields a typed ``TIMEOUT`` outcome (retryable) in bounded time,
never an unbounded wait.
"""

from __future__ import annotations

import asyncio

import pytest

from app.agents.tools.models import (
    RetryClass,
    ToolCall,
    ToolOutcomeStatus,
)
from app.cognitive.agents.executor import ToolExecutor
from app.cognitive.agents.models import ToolACL
from tests.tool_executor.conftest import (
    CountingHandler,
    FIXTURE_TOOL,
    build_registry,
    make_descriptor,
)


async def test_handler_timeout_is_typed_failure_not_a_hang(scope):
    # Handler sleeps 5s; descriptor timeout is 0.05s.
    slow = CountingHandler(sleep_s=5.0)
    desc = make_descriptor(timeout_s=0.05)
    ex = ToolExecutor(registry=build_registry(desc, slow))
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))

    out = await asyncio.wait_for(
        ex.execute(ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=acl),
        timeout=2.0,  # the executor must return well within this
    )
    assert out.status is ToolOutcomeStatus.TIMEOUT
    assert out.executed is False
    assert out.result is None
    assert out.retry_class is RetryClass.RETRYABLE
    # It is audited as an attempt.
    assert any(r.status == "timeout" for r in ex.audit.records)
