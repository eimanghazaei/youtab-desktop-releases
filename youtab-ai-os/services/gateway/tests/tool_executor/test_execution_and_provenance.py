"""ADR-0047 — execution, provenance, and typed-failure proofs.

A tool executes and returns provenance (ND-01); provenance is
Engine-neutral (ND-02) and carries no raw arguments; a handler fault is
a typed outcome, never a raised exception or a fabricated success
(ND-08); and the canonical ``rag.search`` seed is a real handler bound
to a retrieval port, not a stub returning canned text.
"""

from __future__ import annotations

from app.agents.tools.base import RagHit
from app.agents.tools.models import (
    RetryClass,
    ToolCall,
    ToolOutcomeStatus,
)
from app.agents.tools.registry import build_default_registry
from app.cognitive.agents.executor import ToolExecutor
from app.cognitive.agents.models import ToolACL

from tests.tool_executor.conftest import (
    FIXTURE_TOOL,
    CountingHandler,
    build_registry,
    make_descriptor,
)


async def test_tool_executes_and_returns_provenance(executor, scope):
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL, arguments={"q": "hi"}), scope=scope, acl=acl
    )
    assert out.status is ToolOutcomeStatus.OK
    prov = out.provenance
    assert prov.tool_name == FIXTURE_TOOL
    assert prov.capability == FIXTURE_TOOL
    assert prov.status is ToolOutcomeStatus.OK
    assert prov.sandbox_profile == "restricted_readonly"
    assert prov.scope_key == '["org_youtab","u1",null,null]'
    assert prov.attempt_id  # a non-empty attempt id
    assert prov.started_at and prov.finished_at


async def test_provenance_is_engine_neutral(executor, scope):
    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=ToolACL(allowed_tools=(FIXTURE_TOOL,))
    )
    # Capability binding is Engine-neutral (ND-02): no Engine identity is
    # baked into the provenance.
    assert out.provenance.engine_tag == "engine_neutral"


async def test_provenance_and_audit_exclude_raw_arguments(executor, scope):
    secret_args = {"query": "SECRET-TOKEN-8f3a", "api_key": "sk-do-not-log"}
    out = await executor.execute(
        ToolCall(tool_name=FIXTURE_TOOL, arguments=secret_args),
        scope=scope,
        acl=ToolACL(allowed_tools=(FIXTURE_TOOL,)),
    )
    # No provenance field may carry a raw argument value.
    blob = out.provenance.model_dump_json()
    assert "SECRET-TOKEN-8f3a" not in blob
    assert "sk-do-not-log" not in blob
    audit_blob = "".join(r.model_dump_json() for r in executor.audit.records)
    assert "SECRET-TOKEN-8f3a" not in audit_blob
    assert "sk-do-not-log" not in audit_blob


async def test_handler_error_is_typed_not_raised(scope):
    boom = CountingHandler(raises=RuntimeError("kaboom"))
    reg = build_registry(make_descriptor(retry=RetryClass.TERMINAL), boom)
    ex = ToolExecutor(registry=reg)
    out = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=ToolACL(allowed_tools=(FIXTURE_TOOL,))
    )
    assert out.status is ToolOutcomeStatus.HANDLER_ERROR
    assert out.executed is False
    assert out.result is None
    assert out.retry_class is RetryClass.TERMINAL
    # The classified message names the fault class, not a fabricated result.
    assert out.error_message == "RuntimeError"
    assert boom.calls == 1


async def test_no_non_ok_outcome_fabricates_a_result(scope):
    """Every refusal / failure path is result-free and executed=False."""
    boom = CountingHandler(raises=ValueError("x"))
    reg = build_registry(make_descriptor(), boom)
    ex = ToolExecutor(registry=reg)

    # deny, absent-grant, inherit, injection-free unknown, and handler error
    from app.agents.tools.models import InvocationOrigin

    cases = [
        # (call, acl)
        (ToolCall(tool_name=FIXTURE_TOOL), ToolACL(denied_tools=(FIXTURE_TOOL,))),
        (ToolCall(tool_name=FIXTURE_TOOL), ToolACL(allowed_tools=())),
        (ToolCall(tool_name=FIXTURE_TOOL), None),
        (ToolCall(tool_name="ghost"), ToolACL(allowed_tools=("ghost",))),
        (
            ToolCall(tool_name=FIXTURE_TOOL, origin=InvocationOrigin.FENCED_UNTRUSTED),
            ToolACL(allowed_tools=(FIXTURE_TOOL,)),
        ),
        (ToolCall(tool_name=FIXTURE_TOOL), ToolACL(allowed_tools=(FIXTURE_TOOL,))),  # handler error
    ]
    for call, acl in cases:
        out = await ex.execute(call, scope=scope, acl=acl)
        assert out.status is not ToolOutcomeStatus.OK
        assert out.executed is False
        assert out.result is None


async def test_rag_search_is_a_real_handler_not_a_stub(scope, monkeypatch):
    """The canonical ``rag.search`` seed runs real retrieval logic: it
    calls the injected port with the caller's scope + query and shapes
    the real hits — it does not return canned text."""
    seen: dict[str, object] = {}

    class FakePort:
        async def search(self, *, scope, query, limit):
            seen["tenant"] = scope.tenant_id
            seen["query"] = query
            seen["limit"] = limit
            return [
                RagHit(id="mem-1", score=0.87, snippet="a real snippet", kind="episodic"),
                RagHit(id="mem-2", score=0.42, snippet="another", kind="semantic"),
            ]

    monkeypatch.setattr("app.agents.tools.handlers.rag_search.default_rag_port", lambda: FakePort())
    ex = ToolExecutor(registry=build_default_registry())
    out = await ex.execute(
        ToolCall(tool_name="rag.search", arguments={"query": "invoices", "limit": 5}),
        scope=scope,
        acl=ToolACL(allowed_tools=("rag.search",)),
    )
    assert out.status is ToolOutcomeStatus.OK
    assert seen == {"tenant": "org_youtab", "query": "invoices", "limit": 5}
    assert out.result["count"] == 2
    assert out.result["hits"][0]["id"] == "mem-1"
    assert out.result["hits"][0]["score"] == 0.87
