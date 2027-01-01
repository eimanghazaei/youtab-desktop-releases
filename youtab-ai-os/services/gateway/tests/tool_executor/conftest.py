"""Shared fixtures for the ADR-0047 Tool Executor proofs.

These are pure-Python: no database, no memory stack. A test constructs
an executor over a registry that binds a controllable fixture handler,
so every ACL / injection / sandbox / egress / timeout / idempotency
branch is exercised offline. The one test that proves the *real*
``rag.search`` handler injects a fake retrieval port and asserts the
handler's own logic runs (it is not a stub).
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

import pytest

from app.agents.tools.base import ToolExecContext
from app.agents.tools.models import (
    EgressPolicy,
    RESTRICTED_READONLY,
    RetryClass,
    SandboxProfile,
    ToolCapability,
    ToolDescriptor,
)
from app.agents.tools.registry import ToolHandlerRegistry
from app.cognitive.agents.models import ToolCategory, ToolRiskClass
from app.cognitive.agents.executor import ToolExecutor
from app.cognitive.protocols.tenant_scope import TenantScope

FIXTURE_TOOL = "fixture.echo"


class CountingHandler:
    """A configurable async handler that records how often it ran."""

    def __init__(
        self,
        *,
        result: dict[str, Any] | None = None,
        sleep_s: float = 0.0,
        raises: BaseException | None = None,
    ) -> None:
        self.calls = 0
        self.seen_args: list[dict[str, Any]] = []
        self._result = result if result is not None else {"echoed": True}
        self._sleep_s = sleep_s
        self._raises = raises

    async def __call__(self, ctx: ToolExecContext) -> dict[str, Any]:
        self.calls += 1
        self.seen_args.append(dict(ctx.arguments))
        if self._sleep_s:
            await asyncio.sleep(self._sleep_s)
        if self._raises is not None:
            raise self._raises
        return dict(self._result)


def make_descriptor(
    *,
    tool_name: str = FIXTURE_TOOL,
    sandbox: SandboxProfile = RESTRICTED_READONLY,
    egress: EgressPolicy | None = None,
    timeout_s: float = 10.0,
    schema_major: int = 1,
    retry: RetryClass = RetryClass.TERMINAL,
    category: ToolCategory = ToolCategory.MEMORY_OP,
) -> ToolDescriptor:
    return ToolDescriptor(
        tool_name=tool_name,
        capability=ToolCapability(name=tool_name, auth_required=True),
        category=category,
        risk_class=ToolRiskClass.LOW,
        sandbox=sandbox,
        egress=egress or EgressPolicy(),
        timeout_s=timeout_s,
        schema_major=schema_major,
        default_retry_on_error=retry,
        description="fixture tool",
    )


def build_registry(
    descriptor: ToolDescriptor,
    handler: Callable[[ToolExecContext], Awaitable[dict[str, Any]]],
) -> ToolHandlerRegistry:
    reg = ToolHandlerRegistry()
    reg.register(descriptor, handler)
    return reg


@pytest.fixture
def scope() -> TenantScope:
    return TenantScope(tenant_id="org_youtab", user_id="u1")


@pytest.fixture
def handler() -> CountingHandler:
    return CountingHandler()


@pytest.fixture
def executor(handler: CountingHandler) -> ToolExecutor:
    """An executor over a single fixture tool with in-memory sinks."""
    reg = build_registry(make_descriptor(), handler)
    return ToolExecutor(registry=reg)
