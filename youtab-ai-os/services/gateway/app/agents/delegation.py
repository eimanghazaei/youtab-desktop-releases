"""Server-minted, monotonically attenuated Agent delegation leases."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from app.agents.goal_contracts import (
    BoundedExecutionPolicy,
    DelegationRequest,
    GoalContract,
    Identifier,
    StrictGoalModel,
)
from pydantic import Field, field_validator


class DelegationRefusalError(RuntimeError):
    """A lease request would mint, expand, replay, or misuse authority."""


class DelegationLeaseExpiredError(DelegationRefusalError):
    """The trusted clock or revocation projection ended this lease."""


class DelegationLease(StrictGoalModel):
    schema_version: Literal["1.0"] = "1.0"
    lease_id: Identifier
    tenant_id: Identifier
    user_id: Identifier
    agent_id: Identifier
    delegated_by_actor_id: Identifier
    parent_lease_id: Identifier | None = None
    capabilities: tuple[Identifier, ...] = Field(min_length=1, max_length=256)
    tools: tuple[Identifier, ...] = Field(default=(), max_length=256)
    execution_policy: BoundedExecutionPolicy
    authority_epoch: int = Field(ge=1)
    issued_at: datetime
    expires_at: datetime

    @field_validator("issued_at", "expires_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("delegation_timestamp_must_be_timezone_aware")
        return value


def _canonical(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(values))


def _require_memory_recall_capability(capabilities: set[str], tools: set[str]) -> None:
    # Tool ACL membership alone must not grant access to durable user memory.
    if "memory.recall" in tools and "read_memory" not in capabilities:
        raise DelegationRefusalError("memory_recall_requires_read_memory_capability")


def mint_root_lease(
    contract: GoalContract,
    *,
    agent: dict[str, Any],
    now: datetime | None = None,
) -> DelegationLease:
    """Mint only an attenuation of the authenticated, Registry-backed Agent."""

    issued_at = now or datetime.now(UTC)
    if str(agent.get("tenant_id")) != contract.tenant_id:
        raise DelegationRefusalError("delegation_tenant_mismatch")
    if contract.agent_id != str(agent["id"]):
        raise DelegationRefusalError("delegation_agent_mismatch")
    requested_capabilities = set(contract.delegation.capabilities)
    granted_capabilities = set(agent.get("permissions") or ())
    if not requested_capabilities <= granted_capabilities:
        raise DelegationRefusalError("delegation_capability_expansion_refused")
    requested_tools = set(contract.delegation.tools)
    granted_tools = set(agent.get("tool_acl") or ())
    if not requested_tools <= granted_tools:
        raise DelegationRefusalError("delegation_tool_expansion_refused")
    _require_memory_recall_capability(requested_capabilities, requested_tools)
    return DelegationLease(
        lease_id=contract.delegation.lease_id,
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        agent_id=contract.agent_id,
        delegated_by_actor_id=contract.user_id,
        capabilities=_canonical(contract.delegation.capabilities),
        tools=_canonical(contract.delegation.tools),
        execution_policy=contract.execution_policy,
        authority_epoch=int(agent["version"]),
        issued_at=issued_at,
        expires_at=issued_at + timedelta(seconds=contract.delegation.ttl_seconds),
    )


def require_active_lease(
    lease: DelegationLease,
    *,
    now: datetime | None = None,
    revoked_lease_ids: frozenset[str] = frozenset(),
) -> None:
    checked_at = now or datetime.now(UTC)
    if lease.lease_id in revoked_lease_ids:
        raise DelegationLeaseExpiredError("delegation_lease_revoked")
    if checked_at < lease.issued_at:
        raise DelegationRefusalError("delegation_lease_not_yet_valid")
    if checked_at > lease.expires_at:
        raise DelegationLeaseExpiredError("delegation_lease_expired")


def derive_child_lease(
    parent: DelegationLease,
    *,
    request: DelegationRequest,
    child_agent: dict[str, Any],
    execution_policy: BoundedExecutionPolicy,
    now: datetime | None = None,
    revoked_lease_ids: frozenset[str] = frozenset(),
) -> DelegationLease:
    """Create a traceable child only when at least one authority dimension shrinks."""

    issued_at = now or datetime.now(UTC)
    require_active_lease(parent, now=issued_at, revoked_lease_ids=revoked_lease_ids)
    if str(child_agent.get("tenant_id")) != parent.tenant_id:
        raise DelegationRefusalError("child_agent_tenant_confused_deputy_refused")
    if request.lease_id == parent.lease_id:
        raise DelegationRefusalError("child_lease_id_replay_refused")
    capabilities = set(request.capabilities)
    tools = set(request.tools)
    if not capabilities <= set(parent.capabilities):
        raise DelegationRefusalError("child_capability_expansion_refused")
    if not tools <= set(parent.tools):
        raise DelegationRefusalError("child_tool_expansion_refused")
    if not capabilities <= set(child_agent.get("permissions") or ()):
        raise DelegationRefusalError("child_agent_capability_confused_deputy_refused")
    if not tools <= set(child_agent.get("tool_acl") or ()):
        raise DelegationRefusalError("child_agent_tool_confused_deputy_refused")
    _require_memory_recall_capability(capabilities, tools)

    parent_policy = parent.execution_policy
    if (
        execution_policy.max_iterations > parent_policy.max_iterations
        or execution_policy.max_elapsed_seconds > parent_policy.max_elapsed_seconds
        or execution_policy.max_cost_microunits > parent_policy.max_cost_microunits
        or execution_policy.max_input_tokens > parent_policy.max_input_tokens
        or execution_policy.max_output_tokens > parent_policy.max_output_tokens
        or execution_policy.max_retries > parent_policy.max_retries
    ):
        raise DelegationRefusalError("child_budget_expansion_refused")
    # Registry budgets are trusted ceilings; cents use the runtime's microunit scale.
    if (
        execution_policy.max_input_tokens + execution_policy.max_output_tokens
        > int(child_agent.get("token_budget") or 0)
        or execution_policy.max_cost_microunits
        > int(child_agent.get("cost_budget_cents") or 0) * 10_000
        or execution_policy.max_elapsed_seconds * 1000
        > int(child_agent.get("latency_budget_ms") or 0)
    ):
        raise DelegationRefusalError("child_agent_budget_expansion_refused")
    expires_at = issued_at + timedelta(seconds=request.ttl_seconds)
    if expires_at > parent.expires_at:
        raise DelegationRefusalError("child_lifetime_expansion_refused")
    if request.ttl_seconds > execution_policy.max_elapsed_seconds:
        raise DelegationRefusalError("child_lease_outlives_execution_policy")

    strictly_attenuated = (
        capabilities < set(parent.capabilities)
        or tools < set(parent.tools)
        or execution_policy != parent_policy
        or expires_at < parent.expires_at
    )
    if not strictly_attenuated:
        raise DelegationRefusalError("child_lease_must_strictly_attenuate")

    return DelegationLease(
        lease_id=request.lease_id,
        tenant_id=parent.tenant_id,
        user_id=parent.user_id,
        agent_id=str(child_agent["id"]),
        delegated_by_actor_id=parent.agent_id,
        parent_lease_id=parent.lease_id,
        capabilities=_canonical(request.capabilities),
        tools=_canonical(request.tools),
        execution_policy=execution_policy,
        authority_epoch=int(child_agent["version"]),
        issued_at=issued_at,
        expires_at=expires_at,
    )
