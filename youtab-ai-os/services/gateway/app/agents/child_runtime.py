"""Recursive child goal-run spawner, continuation driver, and orphan reaper.

WP-10 (ADR-0042) shipped a durable, verified, bounded *single*-run driver
(:func:`app.agents.goal_runtime.drive_verified_goal`) and the *stateless*
attenuation math for a child lease (:func:`app.agents.delegation.derive_child_lease`),
but deliberately deferred the recursion itself: there is no ``parent_run_id`` on
``agent_goal_runs``, ``derive_child_lease`` has no runtime caller, and a spawned
child would mint a fresh full budget from its own contract.  This module is the
deferred half (ADR-0045): a parent goal-run spawns child goal-runs whose budgets
are *carved out of the parent's remaining grant*, driven by the very same WP-10
loop, and recovered when a worker dies — so authority is conserved across the
whole recursive tree instead of multiplied at every hop.

Three operations, and nothing else creates a lineage edge:

* :func:`spawn_child_run` — reserve a share off the parent and create the linked
  child row, atomically.  The reservation (a debit on the parent) and the child
  row commit together or not at all.
* :func:`run_child_goal` — the continuation driver: spawn, drive the child
  through WP-10's own :func:`drive_verified_goal`, then settle the unused share
  back to the parent.
* :func:`reap_orphaned_child_grants` — recovery: a child whose worker died, or
  whose parent went terminal underneath it, is made honestly ``orphaned`` and its
  unused share is returned to the parent exactly once.

Conservation, not depth, is the bound.  ``spawn_depth`` is carried only as a
well-founded ordering (a child is strictly deeper than its parent), never
compared against a ceiling.  A tree terminates because its resources are finite.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from app.agents.goal_contracts import GoalContract
from app.agents.goal_db_models import TERMINAL_GOAL_RUN_STATES, AgentGoalRun
from app.agents.goal_runtime import (
    GoalLoopResult,
    GoalStagePolicy,
    IterationDriver,
    drive_verified_goal,
)
from app.agents.goal_store import SessionFactory, contract_digest
from app.agents.grants import (
    GrantExhaustedError,
    _release_into,
    _reserve_into,
    grant_state,
    settle_child_grant,
    share_ceiling,
)
from app.agents.runtime_verifier import (
    RuntimeEvidenceAuthority,
    get_runtime_evidence_authority,
)
from app.db.database import SessionLocal
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session


class ChildDelegationRefusedError(RuntimeError):
    """A child run could not be spawned without weakening authority or tenancy."""


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _carved_contract(contract: GoalContract, *, cost: int, inp: int, out: int) -> GoalContract:
    """The child contract with its conserved budgets narrowed to the carved share.

    Only the three conserved dimensions move; iterations, elapsed time and retry
    count are governed policy already fenced below the parent's by
    ``derive_child_lease``, and are carried through unchanged.
    """

    narrowed_policy = contract.execution_policy.model_copy(
        update={
            "max_cost_microunits": cost,
            "max_input_tokens": inp,
            "max_output_tokens": out,
        }
    )
    return contract.model_copy(update={"execution_policy": narrowed_policy})


def _persisted_contract(contract: GoalContract, row: AgentGoalRun) -> GoalContract:
    """Constrain a replay to the identity and allowance already persisted.

    The run projection intentionally stores a contract digest instead of the
    objective and postconditions.  Consequently this function cannot recreate
    arbitrary caller-supplied contract content.  It restores every persisted
    authority/accounting field; ``drive_verified_goal`` remains the fail-closed
    cryptographic boundary and refuses execution unless the resulting complete
    contract still matches ``row.goal_digest``.
    """

    policy = contract.execution_policy.model_copy(
        update={
            "max_iterations": int(row.max_iterations),
            "max_elapsed_seconds": int(row.max_elapsed_seconds),
            "max_cost_microunits": int(row.max_cost_microunits),
            "max_input_tokens": int(row.max_input_tokens),
            "max_output_tokens": int(row.max_output_tokens),
            "max_retries": int(row.max_attempts) - 1,
        }
    )
    ttl_seconds = max(
        1,
        int((_aware(row.delegation_expires_at) - _aware(row.delegation_issued_at)).total_seconds()),
    )
    delegation = contract.delegation.model_copy(
        update={
            "lease_id": row.delegation_lease_id,
            "ttl_seconds": ttl_seconds,
        }
    )
    verifier = contract.verifier_policy.model_copy(
        update={
            "verifier_id": row.verifier_name,
            "verifier_version": row.verifier_version,
            "policy_version": row.verifier_policy_version,
        }
    )
    return contract.model_copy(
        update={
            "goal_id": row.goal_id,
            "agent_id": row.agent_id,
            "execution_policy": policy,
            "delegation": delegation,
            "verifier_policy": verifier,
        }
    )


def spawn_child_run(
    parent_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    child_contract: GoalContract,
    idempotency_key: str,
    authority_epoch: int = 1,
    session_factory: SessionFactory = SessionLocal,
) -> tuple[str, bool, GoalContract]:
    """Reserve a share off the parent and create the linked child run, atomically.

    Returns ``(child_run_id, created, effective_child_contract)``.  ``created`` is
    ``False`` on idempotent replay — a second spawn for the same obligation
    converges on the one accounted child rather than charging the grant twice, and
    in that case *no* new reservation is made.

    The child's requested budget is capped to the parent's *remaining* grant
    (:func:`share_ceiling`) and then reserved by the one linearizable conditional
    UPDATE.  If the parent has no headroom in a token dimension the child needs,
    the reservation is refused with :class:`GrantExhaustedError` carrying the
    remainder — never a fresh allowance, never a silent zero.
    """

    if child_contract.tenant_id != tenant_id or child_contract.user_id != user_id:
        raise ChildDelegationRefusedError("child_contract_principal_mismatch")

    # Re-enqueue/resume must converge before attempting another grant draw.  The
    # persisted row is the authority/accounting source; restoring its persisted
    # identity and allowance prevents a changing live parent remainder from
    # authorising a second draw for an already-created unresolved obligation.
    with session_factory() as read_db:
        existing = read_db.scalar(
            select(AgentGoalRun).where(
                AgentGoalRun.tenant_id == tenant_id,
                AgentGoalRun.user_id == user_id,
                AgentGoalRun.idempotency_key == idempotency_key,
            )
        )
        if existing is not None:
            return str(existing.id), False, _persisted_contract(child_contract, existing)

    requested = child_contract.execution_policy
    carved_cost, carved_input, carved_output = share_ceiling(
        parent_run_id,
        tenant_id=tenant_id,
        user_id=user_id,
        requested_cost_microunits=requested.max_cost_microunits,
        requested_input_tokens=requested.max_input_tokens,
        requested_output_tokens=requested.max_output_tokens,
        session_factory=session_factory,
    )
    # WP-10 requires a run to hold at least one input and one output token; a
    # parent that cannot fund even that has nothing left to delegate.
    if carved_input < 1 or carved_output < 1:
        state = grant_state(
            parent_run_id, tenant_id=tenant_id, user_id=user_id, session_factory=session_factory
        )
        raise GrantExhaustedError(
            "parent grant is exhausted; no token headroom remains for a child",
            ledger_run_id=parent_run_id,
            requested={
                "cost_microunits": requested.max_cost_microunits,
                "input_tokens": requested.max_input_tokens,
                "output_tokens": requested.max_output_tokens,
            },
            remaining=state.remaining() if state is not None else {},
        )

    effective = _carved_contract(
        child_contract, cost=carved_cost, inp=carved_input, out=carved_output
    )
    digest = contract_digest(effective)
    now = _now()

    db: Session
    with session_factory() as db:
        parent = db.scalar(
            select(AgentGoalRun)
            .where(
                AgentGoalRun.id == parent_run_id,
                AgentGoalRun.tenant_id == tenant_id,
                AgentGoalRun.user_id == user_id,
            )
            .with_for_update()
        )
        if parent is None:
            raise ChildDelegationRefusedError("parent_run_not_found")
        if str(parent.state) in TERMINAL_GOAL_RUN_STATES:
            # A terminal parent can fund nothing; its grant is closed.
            raise ChildDelegationRefusedError("parent_run_terminal")

        won = _reserve_into(
            db,
            parent_run_id,
            tenant_id=tenant_id,
            user_id=user_id,
            cost_microunits=carved_cost,
            input_tokens=carved_input,
            output_tokens=carved_output,
        )
        if not won:
            db.rollback()
            state = grant_state(
                parent_run_id,
                tenant_id=tenant_id,
                user_id=user_id,
                session_factory=session_factory,
            )
            raise GrantExhaustedError(
                "the parent's remaining grant shrank below the child's carved share",
                ledger_run_id=parent_run_id,
                requested={
                    "cost_microunits": carved_cost,
                    "input_tokens": carved_input,
                    "output_tokens": carved_output,
                },
                remaining=state.remaining() if state is not None else {},
            )

        child_run_id = str(uuid.uuid4())
        policy = effective.execution_policy
        db.add(
            AgentGoalRun(
                id=child_run_id,
                tenant_id=tenant_id,
                user_id=user_id,
                goal_id=effective.goal_id,
                agent_id=effective.agent_id,
                delegation_lease_id=effective.delegation.lease_id,
                delegation_issued_at=now,
                delegation_expires_at=now + timedelta(seconds=effective.delegation.ttl_seconds),
                authority_epoch=authority_epoch,
                verifier_name=effective.verifier_policy.verifier_id,
                verifier_version=effective.verifier_policy.verifier_version,
                verifier_policy_version=effective.verifier_policy.policy_version,
                idempotency_key=idempotency_key,
                goal_digest=digest,
                state="queued",
                version=1,
                parent_run_id=parent_run_id,
                spawn_depth=int(parent.spawn_depth) + 1,
                grant_settled=False,
                max_attempts=policy.max_retries + 1,
                max_iterations=policy.max_iterations,
                max_elapsed_seconds=policy.max_elapsed_seconds,
                max_cost_microunits=policy.max_cost_microunits,
                max_input_tokens=policy.max_input_tokens,
                max_output_tokens=policy.max_output_tokens,
                created_at=now,
                updated_at=now,
            )
        )
        try:
            db.commit()
        except IntegrityError:
            # A concurrent or earlier spawn already created this obligation's child.
            # Roll back — which releases the share we just reserved — and converge
            # on the existing child without charging the grant a second time.
            db.rollback()
            existing = db.scalar(
                select(AgentGoalRun).where(
                    AgentGoalRun.tenant_id == tenant_id,
                    AgentGoalRun.user_id == user_id,
                    AgentGoalRun.idempotency_key == idempotency_key,
                )
            )
            if existing is None:
                raise
            return str(existing.id), False, _persisted_contract(child_contract, existing)
    return child_run_id, True, effective


async def run_child_goal(
    parent_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    child_contract: GoalContract,
    idempotency_key: str,
    worker_id: str,
    execute_iteration: IterationDriver,
    authority_epoch: int = 1,
    session_factory: SessionFactory = SessionLocal,
    evidence_authority: RuntimeEvidenceAuthority | None = None,
    stage_policy: GoalStagePolicy | None = None,
    continuation_executor_payload: dict[str, object] | None = None,
) -> GoalLoopResult:
    """Spawn a child off the parent's grant, drive it, and settle the remainder.

    The continuation driver WP-10 deferred.  It composes three durable steps:
    :func:`spawn_child_run` (carve + link), WP-10's own
    :func:`drive_verified_goal` (which finds the pre-created queued child by its
    principal idempotency key and drives it within the carved budget), and
    :func:`settle_child_grant` (return the unused share, once).  Settlement runs
    in ``finally`` so an exception mid-drive still returns the remainder — and if
    the process dies before it does, the reaper is the backstop.
    """

    # A child goal is subject to the SAME trusted-evidence gate as any goal
    # (ADR-0056): default to the process authority so a child can never
    # complete on executor-only observations. The parent may thread its own.
    if evidence_authority is None:
        evidence_authority = get_runtime_evidence_authority()
    child_run_id, _created, effective = spawn_child_run(
        parent_run_id,
        tenant_id=tenant_id,
        user_id=user_id,
        child_contract=child_contract,
        idempotency_key=idempotency_key,
        authority_epoch=authority_epoch,
        session_factory=session_factory,
    )
    try:
        return await drive_verified_goal(
            effective,
            idempotency_key=idempotency_key,
            worker_id=worker_id,
            execute_iteration=execute_iteration,
            authority_epoch=authority_epoch,
            session_factory=session_factory,
            evidence_authority=evidence_authority,
            stage_policy=stage_policy,
            continuation_executor_payload=continuation_executor_payload,
        )
    finally:
        settle_child_grant(
            child_run_id,
            tenant_id=tenant_id,
            user_id=user_id,
            session_factory=session_factory,
        )


def reap_orphaned_child_grants(
    *,
    tenant_id: str,
    user_id: str,
    session_factory: SessionFactory = SessionLocal,
    limit: int = 100,
) -> tuple[str, ...]:
    """Recover the grants of children whose owner died or whose parent went away.

    One principal's rows only — never a cross-tenant mutation.  A child is reaped
    when it holds an unsettled share *and* one of:

    * its lease expired while it was ``running`` (its worker died);
    * its parent is already terminal (it was severed from its funder);
    * it is already terminal but its share was never returned (a settle that a
      crash interrupted).

    In the first two cases the child is made honestly ``orphaned`` (a terminal
    state, lease released) in the same transaction that returns its unused share
    to the parent.  Every release is fenced by the ``grant_settled`` flag, so a
    second pass over the same child returns nothing: no double refund, no leak.
    """

    if not 1 <= limit <= 1000:
        raise ValueError("reaper_limit_invalid")
    now = _now()
    settled: list[str] = []
    db: Session
    with session_factory() as db:
        candidates = db.scalars(
            select(AgentGoalRun)
            .where(
                AgentGoalRun.tenant_id == tenant_id,
                AgentGoalRun.user_id == user_id,
                AgentGoalRun.parent_run_id.is_not(None),
                AgentGoalRun.grant_settled.is_(False),
            )
            .order_by(AgentGoalRun.spawn_depth.desc())
            .limit(limit)
            .with_for_update(skip_locked=True)
        ).all()
        for child in candidates:
            state = str(child.state)
            lease_dead = (
                state == "running"
                and child.lease_expires_at is not None
                and _aware(child.lease_expires_at) <= now
            )
            parent = db.scalar(
                select(AgentGoalRun).where(
                    AgentGoalRun.id == child.parent_run_id,
                    AgentGoalRun.tenant_id == tenant_id,
                    AgentGoalRun.user_id == user_id,
                )
            )
            parent_gone = parent is not None and str(parent.state) in TERMINAL_GOAL_RUN_STATES
            already_terminal = state in TERMINAL_GOAL_RUN_STATES

            if not (lease_dead or parent_gone or already_terminal):
                continue

            if not already_terminal:
                # Sever it honestly: it did not succeed, fail on its own merits,
                # get cancelled, or outlive a deadline — its authority went away.
                child.state = "orphaned"
                child.terminal_at = now
                child.failure_code = (
                    "lease_expired_orphaned" if lease_dead else "parent_terminated_orphaned"
                )
                child.lease_owner = None
                child.lease_token = None
                child.lease_expires_at = None
                child.heartbeat_at = None
                child.updated_at = now
                child.version = int(child.version) + 1

            unused_cost = max(0, int(child.max_cost_microunits) - int(child.cost_microunits))
            unused_input = max(0, int(child.max_input_tokens) - int(child.input_tokens))
            unused_output = max(0, int(child.max_output_tokens) - int(child.output_tokens))
            child.grant_settled = True
            _release_into(
                db,
                str(child.parent_run_id),
                tenant_id=tenant_id,
                user_id=user_id,
                cost_microunits=unused_cost,
                input_tokens=unused_input,
                output_tokens=unused_output,
            )
            settled.append(str(child.id))
        db.commit()
    return tuple(settled)


__all__ = [
    "ChildDelegationRefusedError",
    "ChildDelegationRefused",
    "reap_orphaned_child_grants",
    "run_child_goal",
    "spawn_child_run",
]


# ---------------------------------------------------------------------------
# Backward-compatibility aliases (pre-#551 public names).
#
# The canonical names carry the ``Error`` suffix (ruff N818 / PEP 8). The
# historical names below are retained INDEFINITELY as aliases bound to the
# exact same class object: ``Old is NewError`` is True, so old imports keep
# resolving and ``except Old`` catches an instance raised as ``NewError`` and
# vice versa. Do not remove these aliases.
# ---------------------------------------------------------------------------
ChildDelegationRefused = ChildDelegationRefusedError
