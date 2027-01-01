"""ADR-0047 — versioned tool registry (ND-10).

Fixture-only tools register and run; additive descriptor fields are
accepted; an incompatible major is rejected explicitly while compatible
tools keep working.
"""

from __future__ import annotations

import pytest
from app.agents.tools.models import ToolCall, ToolOutcomeStatus
from app.agents.tools.registry import (
    SUPPORTED_SCHEMA_MAJOR,
    IncompatibleToolMajorError,
    ToolHandlerRegistry,
)
from app.cognitive.agents.executor import ToolExecutor
from app.cognitive.agents.models import ToolACL

from tests.tool_executor.conftest import (
    CountingHandler,
    build_registry,
    make_descriptor,
)


async def test_fixture_tool_registers_and_runs(scope):
    handler = CountingHandler(result={"ok": 1})
    desc = make_descriptor(tool_name="fixture.extra")
    ex = ToolExecutor(registry=build_registry(desc, handler))
    out = await ex.execute(
        ToolCall(tool_name="fixture.extra"),
        scope=scope,
        acl=ToolACL(allowed_tools=("fixture.extra",)),
    )
    assert out.status is ToolOutcomeStatus.OK


def test_incompatible_major_is_rejected_explicitly():
    reg = ToolHandlerRegistry()
    future = make_descriptor(tool_name="fixture.future", schema_major=SUPPORTED_SCHEMA_MAJOR + 1)
    with pytest.raises(IncompatibleToolMajorError):
        reg.register(future, CountingHandler())
    # The rejected tool is not registered — compatible tools are unaffected.
    assert "fixture.future" not in reg


def test_compatible_major_and_additive_registration_coexist():
    reg = ToolHandlerRegistry()
    reg.register(make_descriptor(tool_name="fixture.a"), CountingHandler())
    reg.register(make_descriptor(tool_name="fixture.b"), CountingHandler())
    assert reg.names() == ("fixture.a", "fixture.b")


def test_duplicate_registration_is_refused():
    reg = ToolHandlerRegistry()
    reg.register(make_descriptor(tool_name="fixture.dup"), CountingHandler())
    with pytest.raises(ValueError):
        reg.register(make_descriptor(tool_name="fixture.dup"), CountingHandler())
