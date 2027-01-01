"""ADR-0047 — sandbox selection + egress control (ND-04, ND-07, ND-11).

Network destinations are allow-listed per capability: an unlisted
destination is refused rather than dialed. The sandbox is least-privilege
and is selected + recorded on every run, and it is never de-escalated to
meet a latency target.
"""

from __future__ import annotations

from app.agents.tools.models import (
    EgressPolicy,
    RefusalReason,
    SandboxProfile,
    ToolCall,
    ToolOutcomeStatus,
)
from app.cognitive.agents.executor import ToolExecutor
from app.cognitive.agents.models import ToolACL

from tests.tool_executor.conftest import (
    FIXTURE_TOOL,
    CountingHandler,
    build_registry,
    make_descriptor,
)

NET_TOOL = FIXTURE_TOOL


async def _fixture_boundary(ctx, handler):
    # No socket exists in this unit fixture; the production default has no boundary.
    return await handler(ctx)


def _network_executor(handler: CountingHandler, *, boundary=None) -> ToolExecutor:
    desc = make_descriptor(
        egress=EgressPolicy(
            requires_network=True,
            allowed_destinations=frozenset({"api.internal.svc:443"}),
        )
    )
    return ToolExecutor(registry=build_registry(desc, handler), network_boundary=boundary)


async def test_unlisted_egress_is_refused_not_dialed(scope):
    handler = CountingHandler()
    ex = _network_executor(handler)
    acl = ToolACL(allowed_tools=(NET_TOOL,), network_egress_allowed=True)
    out = await ex.execute(
        ToolCall(tool_name=NET_TOOL, arguments={"destination": "evil.example.com:443"}),
        scope=scope,
        acl=acl,
    )
    assert out.status is ToolOutcomeStatus.EGRESS_REFUSED
    assert out.refusal_reason is RefusalReason.UNLISTED_EGRESS
    assert out.executed is False
    assert handler.calls == 0  # refused rather than dialed


async def test_egress_denied_when_acl_forbids_network(scope):
    handler = CountingHandler()
    ex = _network_executor(handler)
    # ACL grants the tool but NOT egress — even an allow-listed host is refused.
    acl = ToolACL(allowed_tools=(NET_TOOL,), network_egress_allowed=False)
    out = await ex.execute(
        ToolCall(tool_name=NET_TOOL),
        scope=scope,
        acl=acl,
    )
    assert out.status is ToolOutcomeStatus.EGRESS_REFUSED
    assert handler.calls == 0


async def test_allowlisted_egress_is_permitted(scope):
    handler = CountingHandler()
    ex = _network_executor(handler, boundary=_fixture_boundary)
    acl = ToolACL(allowed_tools=(NET_TOOL,), network_egress_allowed=True)
    out = await ex.execute(
        ToolCall(tool_name=NET_TOOL),
        scope=scope,
        acl=acl,
    )
    assert out.status is ToolOutcomeStatus.OK
    assert out.provenance.egress_permitted is True
    assert handler.calls == 1


async def test_registered_destination_without_enforcing_boundary_refuses(scope):
    handler = CountingHandler()
    ex = _network_executor(handler)
    acl = ToolACL(allowed_tools=(NET_TOOL,), network_egress_allowed=True)
    out = await ex.execute(
        ToolCall(tool_name=NET_TOOL),
        scope=scope,
        acl=acl,
    )
    assert out.status is ToolOutcomeStatus.EGRESS_REFUSED
    assert out.refusal_reason is RefusalReason.EGRESS_BOUNDARY_UNAVAILABLE
    assert out.result is None and handler.calls == 0


async def test_network_destination_cannot_be_selected_by_caller(scope):
    handler = CountingHandler()
    ex = _network_executor(handler, boundary=_fixture_boundary)
    out = await ex.execute(
        ToolCall(tool_name=NET_TOOL, arguments={"destination": "api.internal.svc:443"}),
        scope=scope,
        acl=ToolACL(allowed_tools=(NET_TOOL,), network_egress_allowed=True),
    )
    assert out.status is ToolOutcomeStatus.EGRESS_REFUSED
    assert out.refusal_reason is RefusalReason.UNLISTED_EGRESS
    assert out.result is None and handler.calls == 0


async def test_single_registered_destination_needs_no_caller_argument(scope):
    handler = CountingHandler()
    ex = _network_executor(handler, boundary=_fixture_boundary)
    out = await ex.execute(
        ToolCall(tool_name=NET_TOOL), scope=scope,
        acl=ToolACL(allowed_tools=(NET_TOOL,), network_egress_allowed=True),
    )
    assert out.status is ToolOutcomeStatus.OK
    assert handler.calls == 1


async def test_multiple_registered_destinations_refuse_ambiguous_network_tool(scope):
    handler = CountingHandler()
    descriptor = make_descriptor(egress=EgressPolicy(
        requires_network=True,
        allowed_destinations=frozenset({"first.example:443", "second.example:443"}),
    ))
    ex = ToolExecutor(registry=build_registry(descriptor, handler), network_boundary=_fixture_boundary)
    out = await ex.execute(
        ToolCall(tool_name=NET_TOOL), scope=scope,
        acl=ToolACL(allowed_tools=(NET_TOOL,), network_egress_allowed=True),
    )
    assert out.status is ToolOutcomeStatus.EGRESS_REFUSED
    assert handler.calls == 0


async def test_blank_registered_destination_refuses_network_tool(scope):
    handler = CountingHandler()
    descriptor = make_descriptor(egress=EgressPolicy(
        requires_network=True, allowed_destinations=frozenset({" "}),
    ))
    ex = ToolExecutor(registry=build_registry(descriptor, handler), network_boundary=_fixture_boundary)
    out = await ex.execute(
        ToolCall(tool_name=NET_TOOL), scope=scope,
        acl=ToolACL(allowed_tools=(NET_TOOL,), network_egress_allowed=True),
    )
    assert out.status is ToolOutcomeStatus.EGRESS_REFUSED
    assert handler.calls == 0


async def test_sandbox_profile_is_selected_and_recorded(executor, scope):
    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL),
        scope=scope,
        acl=ToolACL(allowed_tools=(FIXTURE_TOOL,)),
    )
    assert out.provenance.sandbox_profile == "restricted_readonly"


async def test_sandbox_required_is_escalated_never_dropped(scope):
    """If the tool's own profile does not require a sandbox but the ACL
    does, the executor escalates to required (least-privilege), never the
    other way (ND-11)."""
    handler = CountingHandler()
    unsandboxed = SandboxProfile(name="loose", required=False, network_isolated=False)
    desc = make_descriptor(sandbox=unsandboxed)
    ex = ToolExecutor(registry=build_registry(desc, handler))
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,), sandbox_required=True)
    out = await ex.execute(ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=acl)
    assert out.status is ToolOutcomeStatus.OK
    # The recorded profile is the escalated (required) one.
    assert out.provenance.sandbox_profile == "loose"
    # And the effective decision was "required" — proven by the descriptor
    # being copied with required=True rather than run unsandboxed.
    sel = ex._select_sandbox(desc, acl)
    assert sel.required is True
