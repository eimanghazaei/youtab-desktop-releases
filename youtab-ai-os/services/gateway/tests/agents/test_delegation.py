from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.agents.delegation import (
    DelegationLeaseExpiredError,
    DelegationRefusalError,
    derive_child_lease,
    mint_root_lease,
    require_active_lease,
)
from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    GoalContract,
    VerifierPolicy,
)

NOW = datetime(2026, 8, 18, 12, 0, tzinfo=UTC)
AGENT = {
    "id": "agent-parent",
    "tenant_id": "tenant-001",
    "version": 7,
    "permissions": ["read_rag", "read_memory", "write_memory"],
    "tool_acl": ["memory.recall", "rag.search"],
    "token_budget": 2_000,
    "cost_budget_cents": 100,
    "latency_budget_ms": 60_000,
}
CHILD_AGENT = {
    "id": "agent-child",
    "tenant_id": "tenant-001",
    "version": 3,
    "permissions": ["read_rag", "read_memory"],
    "tool_acl": ["memory.recall"],
    "token_budget": 2_000,
    "cost_budget_cents": 100,
    "latency_budget_ms": 60_000,
}


def policy(**updates: int) -> BoundedExecutionPolicy:
    values = {
        "max_iterations": 5,
        "max_elapsed_seconds": 60,
        "max_cost_microunits": 1_000,
        "max_input_tokens": 1_000,
        "max_output_tokens": 1_000,
        "max_retries": 2,
    }
    values.update(updates)
    return BoundedExecutionPolicy(**values)


def contract(
    *,
    capabilities: tuple[str, ...] = ("read_rag", "read_memory"),
    tools: tuple[str, ...] = ("memory.recall",),
    execution_policy: BoundedExecutionPolicy | None = None,
    ttl_seconds: int = 60,
) -> GoalContract:
    return GoalContract(
        tenant_id="tenant-001",
        user_id="user-001",
        goal_id="goal-001",
        objective_sha256="0" * 64,
        agent_id="agent-parent",
        delegation=DelegationRequest(
            lease_id="lease-parent",
            capabilities=capabilities,
            tools=tools,
            ttl_seconds=ttl_seconds,
        ),
        execution_policy=execution_policy or policy(),
        verifier_policy=VerifierPolicy(
            verifier_id="verifier-001",
            verifier_version="verifier-v1",
            policy_version="policy-v1",
            max_evidence_age_seconds=30,
        ),
        success_postconditions=(BooleanPostcondition(criterion_id="done", expected=True),),
        failure_postconditions=(BooleanPostcondition(criterion_id="unsafe-effect", expected=True),),
    )


def test_runtime_mints_only_a_registry_backed_attenuation() -> None:
    lease = mint_root_lease(contract(), agent=AGENT, now=NOW)
    assert lease.tenant_id == "tenant-001"
    assert lease.user_id == "user-001"
    assert lease.agent_id == "agent-parent"
    assert lease.capabilities == ("read_memory", "read_rag")
    assert lease.tools == ("memory.recall",)
    assert lease.authority_epoch == 7


@pytest.mark.parametrize(
    ("capabilities", "tools", "reason"),
    [
        (("read_rag", "mint_credentials"), (), "capability_expansion"),
        (("read_rag",), ("shell.exec",), "tool_expansion"),
    ],
)
def test_scope_or_tool_escalation_is_refused(
    capabilities: tuple[str, ...], tools: tuple[str, ...], reason: str
) -> None:
    with pytest.raises(DelegationRefusalError, match=reason):
        mint_root_lease(
            contract(capabilities=capabilities, tools=tools),
            agent=AGENT,
            now=NOW,
        )


def test_registry_authority_from_another_tenant_is_refused() -> None:
    wrong_tenant = {**AGENT, "tenant_id": "tenant-002"}
    with pytest.raises(DelegationRefusalError, match="tenant_mismatch"):
        mint_root_lease(contract(), agent=wrong_tenant, now=NOW)


def test_root_memory_recall_without_read_memory_is_refused() -> None:
    with pytest.raises(DelegationRefusalError, match="memory_recall_requires_read_memory"):
        mint_root_lease(
            contract(capabilities=("read_rag",), tools=("memory.recall",)),
            agent=AGENT,
            now=NOW,
        )


def test_expiry_and_revocation_fail_closed() -> None:
    lease = mint_root_lease(contract(), agent=AGENT, now=NOW)
    require_active_lease(lease, now=NOW + timedelta(seconds=60))
    with pytest.raises(DelegationLeaseExpiredError, match="expired"):
        require_active_lease(lease, now=NOW + timedelta(seconds=61))
    with pytest.raises(DelegationLeaseExpiredError, match="revoked"):
        require_active_lease(lease, now=NOW, revoked_lease_ids=frozenset({lease.lease_id}))


def test_child_lease_must_strictly_reduce_parent_authority() -> None:
    parent = mint_root_lease(contract(), agent=AGENT, now=NOW)
    child = derive_child_lease(
        parent,
        request=DelegationRequest(
            lease_id="lease-child",
            capabilities=("read_rag",),
            tools=(),
            ttl_seconds=30,
        ),
        child_agent=CHILD_AGENT,
        execution_policy=policy(max_iterations=2, max_elapsed_seconds=30),
        now=NOW,
    )
    assert child.parent_lease_id == parent.lease_id
    assert child.delegated_by_actor_id == parent.agent_id
    assert set(child.capabilities) < set(parent.capabilities)
    assert child.expires_at < parent.expires_at


def test_equal_or_stronger_child_grants_are_refused() -> None:
    parent = mint_root_lease(contract(), agent=AGENT, now=NOW)
    same = DelegationRequest(
        lease_id="lease-child",
        capabilities=parent.capabilities,
        tools=parent.tools,
        ttl_seconds=60,
    )
    with pytest.raises(DelegationRefusalError, match="strictly_attenuate"):
        derive_child_lease(
            parent,
            request=same,
            child_agent=AGENT,
            execution_policy=parent.execution_policy,
            now=NOW,
        )

    stronger = same.model_copy(update={"capabilities": (*parent.capabilities, "mint_credentials")})
    with pytest.raises(DelegationRefusalError, match="capability_expansion"):
        derive_child_lease(
            parent,
            request=stronger,
            child_agent=AGENT,
            execution_policy=parent.execution_policy,
            now=NOW,
        )


def test_child_cannot_use_parent_as_a_confused_deputy() -> None:
    parent = mint_root_lease(
        contract(capabilities=("read_rag", "read_memory", "write_memory")),
        agent=AGENT,
        now=NOW,
    )
    request = DelegationRequest(
        lease_id="lease-child",
        capabilities=("read_rag", "write_memory"),
        tools=(),
        ttl_seconds=30,
    )
    with pytest.raises(DelegationRefusalError, match="confused_deputy"):
        derive_child_lease(
            parent,
            request=request,
            child_agent=CHILD_AGENT,
            execution_policy=policy(max_elapsed_seconds=30),
            now=NOW,
        )

    wrong_tenant_child = {**CHILD_AGENT, "tenant_id": "tenant-002"}
    with pytest.raises(DelegationRefusalError, match="tenant_confused_deputy"):
        derive_child_lease(
            parent,
            request=DelegationRequest(
                lease_id="lease-cross-tenant",
                capabilities=("read_rag",),
                ttl_seconds=30,
            ),
            child_agent=wrong_tenant_child,
            execution_policy=policy(max_elapsed_seconds=30),
            now=NOW,
        )


def test_child_memory_recall_without_read_memory_is_refused() -> None:
    parent = mint_root_lease(contract(), agent=AGENT, now=NOW)
    with pytest.raises(DelegationRefusalError, match="memory_recall_requires_read_memory"):
        derive_child_lease(
            parent,
            request=DelegationRequest(
                lease_id="lease-child",
                capabilities=("read_rag",),
                tools=("memory.recall",),
                ttl_seconds=30,
            ),
            child_agent=CHILD_AGENT,
            execution_policy=policy(max_elapsed_seconds=30),
            now=NOW,
        )


@pytest.mark.parametrize(
    ("policy_updates", "agent_updates"),
    [
        ({}, {"token_budget": 1_999}),
        ({"max_cost_microunits": 10_001}, {"cost_budget_cents": 1}),
        ({"max_elapsed_seconds": 30}, {"latency_budget_ms": 29_999}),
    ],
)
def test_child_execution_policy_cannot_exceed_trusted_agent_budgets(
    policy_updates: dict[str, int], agent_updates: dict[str, int]
) -> None:
    child_policy = policy(**policy_updates)
    parent = mint_root_lease(
        contract(
            execution_policy=child_policy,
            ttl_seconds=min(60, child_policy.max_elapsed_seconds),
        ),
        agent=AGENT,
        now=NOW,
    )
    with pytest.raises(DelegationRefusalError, match="child_agent_budget_expansion"):
        derive_child_lease(
            parent,
            request=DelegationRequest(
                lease_id="lease-child",
                capabilities=("read_rag",),
                tools=(),
                ttl_seconds=30,
            ),
            child_agent={**CHILD_AGENT, **agent_updates},
            execution_policy=child_policy,
            now=NOW,
        )
