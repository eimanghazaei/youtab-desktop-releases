"""ADR-0047 — idempotency + append-only audit (ND-03, ND-06, ND-09, ND-11).

A repeated idempotency key resolves to the first recorded outcome and
the handler runs at most once (no second effect). The key is scoped, so
two tenants reusing the same client key do not collide. Every attempt —
permitted or refused — is audited, and no fabricated success is recorded.
"""

from __future__ import annotations

from app.agents.tools.models import EgressPolicy, RefusalReason, ToolCall, ToolOutcomeStatus
from app.cognitive.agents.executor import ToolExecutor
from app.cognitive.agents.models import ToolACL
from app.cognitive.protocols.tenant_scope import TenantScope
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope

from tests.tool_executor.conftest import (
    FIXTURE_TOOL,
    CountingHandler,
    build_registry,
    make_descriptor,
)


def _effect_executor():
    handler = CountingHandler(result={"receipt": "once"})
    ex = ToolExecutor(registry=build_registry(make_descriptor(), handler))
    return ex, handler


async def test_idempotency_key_dedups_and_runs_handler_once(scope):
    ex, handler = _effect_executor()
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    key = "effect-key-1"

    first = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, idempotency_key=key), scope=scope, acl=acl
    )
    second = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, idempotency_key=key), scope=scope, acl=acl
    )

    # Same result both times, but the effect ran exactly once.
    assert first.status is ToolOutcomeStatus.OK
    assert second.status is ToolOutcomeStatus.OK
    assert first.result == second.result == {"receipt": "once"}
    assert handler.calls == 1  # no second effect
    # The replay is flagged as deduplicated; the first is not.
    assert first.provenance.deduplicated is False
    assert second.provenance.deduplicated is True


async def test_idempotency_key_is_scoped_per_tenant(scope):
    ex, handler = _effect_executor()
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    key = "shared-client-key"

    other = TenantScope(tenant_id="org_other", user_id="u9")
    await ex.execute(ToolCall(tool_name=FIXTURE_TOOL, idempotency_key=key), scope=scope, acl=acl)
    out_other = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, idempotency_key=key), scope=other, acl=acl
    )
    # A different tenant reusing the same key is NOT deduped — its effect
    # runs independently (cross-tenant isolation, ND-09).
    assert out_other.provenance.deduplicated is False
    assert handler.calls == 2


async def test_refusal_does_not_write_an_idempotency_effect(scope):
    ex, handler = _effect_executor()
    key = "denied-then-allowed"
    # First attempt is denied — must NOT record a dedup effect that would
    # shadow a later legitimate attempt with the same key.
    denied = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, idempotency_key=key),
        scope=scope,
        acl=ToolACL(denied_tools=(FIXTURE_TOOL,)),
    )
    assert denied.status is ToolOutcomeStatus.DENIED
    allowed = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, idempotency_key=key),
        scope=scope,
        acl=ToolACL(allowed_tools=(FIXTURE_TOOL,)),
    )
    assert allowed.status is ToolOutcomeStatus.OK
    assert allowed.provenance.deduplicated is False
    assert handler.calls == 1


async def test_every_attempt_including_refusals_is_audited(scope):
    ex, _handler = _effect_executor()
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    await ex.execute(ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=acl)  # ok
    await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=ToolACL(denied_tools=(FIXTURE_TOOL,))
    )  # denied
    await ex.execute(ToolCall(tool_name=FIXTURE_TOOL), scope=scope, acl=None)  # inherit

    statuses = [r.status for r in ex.audit.records]
    assert statuses == ["ok", "denied", "inherit_unconfigured"]
    # The audit carries the scope key and capability but never a result.
    for r in ex.audit.records:
        assert r.scope_key == '["org_youtab","u1",null,null]'
        assert r.capability == FIXTURE_TOOL


async def test_idempotency_replay_is_stable_across_engine_provenance(scope):
    """ND-03: the idempotency record is unchanged when the caller's
    Engine differs — a replay resolves to the first outcome regardless."""
    ex, handler = _effect_executor()
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    key = "swap-stable"
    first = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, idempotency_key=key), scope=scope, acl=acl
    )
    # Simulate an Engine swap by changing nothing the ACL/idempotency layer
    # depends on; the second call with the same key still dedups.
    second = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, idempotency_key=key), scope=scope, acl=acl
    )
    assert first.result == second.result
    assert handler.calls == 1
    assert second.provenance.deduplicated is True


async def test_same_key_changed_arguments_never_replays_old_success(scope):
    ex, handler = _effect_executor()
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    first = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, arguments={"account": "A"}, idempotency_key="same"),
        scope=scope, acl=acl,
    )
    second = await ex.execute(
        ToolCall(tool_name=FIXTURE_TOOL, arguments={"account": "B"}, idempotency_key="same"),
        scope=scope, acl=acl,
    )
    assert first.ok
    assert second.status is ToolOutcomeStatus.DENIED
    assert second.refusal_reason is RefusalReason.IDEMPOTENCY_MISMATCH
    assert second.result is None and not second.executed
    assert handler.calls == 1


async def test_replay_rechecks_current_deny(scope):
    ex, handler = _effect_executor()
    call = ToolCall(tool_name=FIXTURE_TOOL, idempotency_key="revoked")
    assert (await ex.execute(call, scope=scope, acl=ToolACL(allowed_tools=(FIXTURE_TOOL,)))).ok
    denied = await ex.execute(call, scope=scope, acl=ToolACL(denied_tools=(FIXTURE_TOOL,)))
    assert denied.status is ToolOutcomeStatus.DENIED
    assert denied.refusal_reason is RefusalReason.ACL_DENY_RULE
    assert denied.result is None and handler.calls == 1


async def test_same_key_isolated_across_workspaces(scope):
    ex, handler = _effect_executor()
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    def scoped(workspace_id):
        return scope.model_copy(update={"workspace": WorkspaceScope(
            tenant_id=scope.tenant_id, workspace_id=workspace_id,
            user_id=scope.user_id, membership_id="member-1",
            membership_generation=1, authorization_version=1, workspace_epoch=1,
            workspace_kind=WorkspaceKind.ORGANIZATION,
            capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
        )})
    call = ToolCall(tool_name=FIXTURE_TOOL, idempotency_key="shared")
    a = await ex.execute(call, scope=scoped("workspace-a"), acl=acl)
    b = await ex.execute(call, scope=scoped("workspace-b"), acl=acl)
    assert a.ok and b.ok and handler.calls == 2
    stale = scoped("workspace-a")
    stale = stale.model_copy(update={"workspace": stale.workspace.model_copy(
        update={"authorization_version": 2},
    )})
    changed = await ex.execute(call, scope=stale, acl=acl)
    assert changed.status is ToolOutcomeStatus.DENIED
    assert changed.refusal_reason is RefusalReason.IDEMPOTENCY_MISMATCH
    assert handler.calls == 2


async def test_delimiter_shaped_tenant_ids_cannot_share_replay():
    ex, handler = _effect_executor()
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL,))
    call = ToolCall(tool_name=FIXTURE_TOOL, idempotency_key="k::v")
    a = TenantScope(tenant_id="alpha:beta", user_id="gamma")
    b = TenantScope(tenant_id="alpha", user_id="beta:gamma")
    assert (await ex.execute(call, scope=a, acl=acl)).ok
    assert (await ex.execute(call, scope=b, acl=acl)).ok
    assert handler.calls == 2


async def test_same_key_changed_tool_refuses_without_second_handler(scope):
    handler = CountingHandler(result={"receipt": "once"})
    registry = build_registry(make_descriptor(), handler)
    registry.register(make_descriptor(tool_name="fixture.other"), handler)
    ex = ToolExecutor(registry=registry)
    acl = ToolACL(allowed_tools=(FIXTURE_TOOL, "fixture.other"))
    assert (await ex.execute(ToolCall(tool_name=FIXTURE_TOOL, idempotency_key="same"), scope=scope, acl=acl)).ok
    wrong = await ex.execute(ToolCall(tool_name="fixture.other", idempotency_key="same"), scope=scope, acl=acl)
    assert wrong.status is ToolOutcomeStatus.DENIED
    assert wrong.refusal_reason is RefusalReason.IDEMPOTENCY_MISMATCH
    assert handler.calls == 1


async def test_replay_rechecks_current_egress(scope):
    handler = CountingHandler(result={"receipt": "once"})
    descriptor = make_descriptor(egress=EgressPolicy(
        requires_network=True, allowed_destinations=frozenset({"source.example"}),
    ))
    async def fixture_boundary(ctx, network_handler):
        return await network_handler(ctx)

    ex = ToolExecutor(registry=build_registry(descriptor, handler), network_boundary=fixture_boundary)
    call = ToolCall(tool_name=FIXTURE_TOOL, idempotency_key="replay")
    allowed = ToolACL(allowed_tools=(FIXTURE_TOOL,), network_egress_allowed=True)
    denied = ToolACL(allowed_tools=(FIXTURE_TOOL,), network_egress_allowed=False)
    assert (await ex.execute(call, scope=scope, acl=allowed)).ok
    replay = await ex.execute(call, scope=scope, acl=denied)
    assert replay.status is ToolOutcomeStatus.EGRESS_REFUSED
    assert replay.result is None and handler.calls == 1


async def test_unserializable_keyed_arguments_refuse_before_handler(scope):
    ex, handler = _effect_executor()
    call = ToolCall(tool_name=FIXTURE_TOOL, arguments={"opaque": object()}, idempotency_key="opaque")
    out = await ex.execute(call, scope=scope, acl=ToolACL(allowed_tools=(FIXTURE_TOOL,)))
    assert out.status is ToolOutcomeStatus.DENIED
    assert out.refusal_reason is RefusalReason.INVALID_ARGUMENTS
    assert out.result is None and handler.calls == 0
