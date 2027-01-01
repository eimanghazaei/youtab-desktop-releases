"""Recursive agent delegation and orchestration on the One Simorgh Brain.

This is the recursion layer the ADR-0044 capstone (#382) needs, built **on top of
the existing #408 primitives** rather than as a second delegation system:

* authority — :func:`app.agents.delegation.mint_root_lease` /
  :func:`derive_child_lease` and the lease capability set;
* conserved resources — :func:`app.agents.grants.reserve_child_share` /
  :func:`settle_child_grant`, carved on the parent's own ``agent_goal_runs`` row;
* durable child execution — :func:`app.agents.child_runtime.run_child_goal`
  (spawn → WP-10 ``drive_verified_goal`` → settle), which is ADR-0056 verified;
* the One Brain — :func:`app.brain.surfaces.agent_bridge.agent_brain` and the
  agent surface, so **every generation** (root → child → grandchild) enters the
  same Simorgh runtime, identity, memory link and engine gateway.

There is exactly one lineage/grant ledger: the ``agent_goal_runs`` table
(``parent_run_id`` / ``spawn_depth`` + the carved ``max_*`` grant columns). The
graph queries and :func:`tree_ledger` below are *reads* over that table — no
second ledger, no duplicated state.

``delegate_async`` is the child analogue of
:func:`app.agents.runtime.run_agent_async`: a strategy running inside a parent
run calls it (with ``parent_run_id = ctx.scope.run_id``) to hand a sub-task to a
child agent that draws its budget from the parent's remaining grant, runs as its
own verified cognitive turn on the Brain, and settles the unused share back.
"""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC
from typing import Any, cast

from app.agents.budgets import Budget, BudgetTracker
from app.agents.child_runtime import ChildDelegationRefusedError, run_child_goal
from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    GoalContract,
    Postcondition,
)
from app.agents.goal_db_models import AgentGoalRun
from app.agents.goal_queue import GoalContinuationWorker, GoalQueueEnvelope
from app.agents.goal_runtime import (
    GoalIterationContext,
    GoalIterationObservation,
    GoalStagePolicy,
)
from app.agents.grants import grant_state
from app.agents.registry import get_agent_for
from app.agents.runtime_verifier import (
    POLICY_VERSION,
    VERIFIER_ID,
    VERIFIER_VERSION,
    RuntimeEvidenceAuthority,
    get_runtime_evidence_authority,
)
from app.agents.strategies import StrategyContext, get_strategy
from app.brain.agent_run_ledger import ReplayLog, resume_replay_log
from app.brain.runtime import BrainTurn
from app.brain.surfaces.agent_bridge import (
    agent_brain,
    brain_request_for_agent,
    decision_for_agent,
    untrusted_recall_reference,
)
from app.brain.surfaces.contracts import SurfaceScope
from app.db.database import SessionLocal
from app.i18n.resolver import resolve_language
from app.memory.bus import get_memory_bus
from app.memory.types import MemoryScope
from sqlalchemy import select

log = logging.getLogger(__name__)

SessionFactory = Any


# ---------------------------------------------------------------------------
# Result shapes.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DelegationOutcome:
    """The observable result of one :func:`delegate_async` call."""

    outcome: str  # "delegated" | "refused"
    reason: str | None = None
    run_id: str | None = None
    reserved_tokens: int = 0
    result: dict[str, Any] | None = None


@dataclass(frozen=True)
class DelegationLedgerView:
    """A read of one subtree's durable grant/spend accounting (one ledger).

    ``committed_tokens`` is the **root's** committed input+output — the bound on
    the whole subtree. A parent's committed already includes the shares it
    reserved for its children (``reserve_child_share`` increments the parent
    row), so summing every node would double-count; the root's committed can
    never exceed the root grant (DB-enforced), and that bounds all descendants.
    """

    root_run_id: str
    committed_tokens: int
    root_granted_tokens: int = 0
    nodes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def conserved(self) -> bool:
        """True iff no node over-committed its grant (subtree ≤ root grant)."""

        if self.committed_tokens > self.root_granted_tokens:
            return False
        return all(n["committed_tokens"] <= n["granted_tokens"] for n in self.nodes)


def _refused(reason: str, *, run_id: str | None = None) -> DelegationOutcome:
    return DelegationOutcome(outcome="refused", reason=reason, run_id=run_id)


# ---------------------------------------------------------------------------
# Run-tree graph — reads over agent_goal_runs.parent_run_id.
# ---------------------------------------------------------------------------


def _run_row(
    run_id: str, *, session_factory: SessionFactory = SessionLocal
) -> dict[str, Any] | None:
    with session_factory() as db:
        row = db.get(AgentGoalRun, run_id)
        if row is None:
            return None
        return {
            "id": row.id,
            "parent_run_id": row.parent_run_id,
            "tenant_id": row.tenant_id,
            "user_id": row.user_id,
            "spawn_depth": int(row.spawn_depth or 0),
            "state": row.state,
            "max_input_tokens": int(row.max_input_tokens or 0),
            "max_output_tokens": int(row.max_output_tokens or 0),
            "max_iterations": int(row.max_iterations),
            "max_elapsed_seconds": int(row.max_elapsed_seconds),
            "max_attempts": int(row.max_attempts),
            "delegation_issued_at": row.delegation_issued_at,
            "delegation_expires_at": row.delegation_expires_at,
            "input_tokens": int(row.input_tokens or 0),
            "output_tokens": int(row.output_tokens or 0),
            "cost_grant_microunits": int(getattr(row, "cost_grant_microunits", 0) or 0),
            "cost_committed_microunits": int(getattr(row, "cost_committed_microunits", 0) or 0),
        }


def parent_of(run_id: str, *, session_factory: SessionFactory = SessionLocal) -> str | None:
    """The immediate parent run id, or ``None`` for a root (or unknown) run."""

    row = _run_row(run_id, session_factory=session_factory)
    return row["parent_run_id"] if row else None


def ancestors_of(run_id: str, *, session_factory: SessionFactory = SessionLocal) -> list[str]:
    """The run's ancestors, nearest first. Bounded by the row's ``spawn_depth``
    so a corrupt cycle can never loop forever."""

    seen: list[str] = []
    guard = 0
    current = parent_of(run_id, session_factory=session_factory)
    while current is not None and current not in seen and guard < 10_000:
        seen.append(current)
        current = parent_of(current, session_factory=session_factory)
        guard += 1
    return seen


def root_of(run_id: str, *, session_factory: SessionFactory = SessionLocal) -> str:
    """The root of the run's tree (itself if it is a root)."""

    chain = ancestors_of(run_id, session_factory=session_factory)
    return chain[-1] if chain else run_id


def descendants_of(
    root_run_id: str, *, session_factory: SessionFactory = SessionLocal
) -> list[str]:
    """Every run beneath ``root_run_id`` (breadth-first, excluding the root).

    A single indexed query per generation over ``parent_run_id``; the frontier
    shrinks to empty, so it terminates even if the table is large."""

    found: list[str] = []
    frontier: deque[str] = deque([root_run_id])
    seen: set[str] = {root_run_id}
    with session_factory() as db:
        while frontier:
            parents = list(frontier)
            frontier.clear()
            rows = (
                db.execute(select(AgentGoalRun.id).where(AgentGoalRun.parent_run_id.in_(parents)))
                .scalars()
                .all()
            )
            for child_id in rows:
                if child_id in seen:
                    continue
                seen.add(child_id)
                found.append(child_id)
                frontier.append(child_id)
    return found


def _committed_tokens(row: dict[str, Any]) -> int:
    return int(row["input_tokens"]) + int(row["output_tokens"])


def tree_ledger(
    root_run_id: str, *, session_factory: SessionFactory = SessionLocal
) -> DelegationLedgerView:
    """The durable grant/spend accounting for one subtree (the one ledger).

    ``committed_tokens`` is the whole subtree's committed input+output tokens.
    Because every child's grant is carved from — and reserved on — its parent's
    remaining (:func:`app.agents.grants.reserve_child_share`), the subtree's
    committed spend can never exceed the root grant (ADR-0045 conservation)."""

    nodes: list[dict[str, Any]] = []
    root_committed = 0
    root_granted = 0
    ids = [root_run_id, *descendants_of(root_run_id, session_factory=session_factory)]
    for rid in ids:
        row = _run_row(rid, session_factory=session_factory)
        if row is None:
            continue
        committed = _committed_tokens(row)
        granted = int(row["max_input_tokens"]) + int(row["max_output_tokens"])
        if rid == root_run_id:
            root_committed = committed
            root_granted = granted
        nodes.append(
            {
                "run_id": row["id"],
                "parent_run_id": row["parent_run_id"],
                "spawn_depth": row["spawn_depth"],
                "state": row["state"],
                "committed_tokens": committed,
                "granted_tokens": granted,
            }
        )
    return DelegationLedgerView(
        root_run_id=root_run_id,
        committed_tokens=root_committed,
        root_granted_tokens=root_granted,
        nodes=nodes,
    )


# ---------------------------------------------------------------------------
# Child contract — capabilities intersected (never amplified), budget from the
# child definition (carved to the parent's remainder by spawn_child_run).
# ---------------------------------------------------------------------------


def obligation_run_id(*, root_run_id: str, obligation: str) -> str:
    """The deterministic child run id for an obligation under a root — the
    idempotency key of the delegated work. Two identical obligations under one
    root converge on one child rather than charging the grant twice."""

    digest = hashlib.sha256(f"{root_run_id}::{obligation}".encode()).hexdigest()
    return f"child-{digest[:32]}"


def _intersect(
    parent: tuple[str, ...] | list[str], child: tuple[str, ...] | list[str]
) -> tuple[str, ...]:
    parent_set = set(parent)
    # Preserve the child's order but keep only what the parent also holds:
    # authority attenuates, never amplifies (P6).
    return tuple(c for c in child if c in parent_set)


#: How finely a parent's *remaining* grant is shared across its delegated
#: children (a governed RESOURCE policy, env-tunable — not a fixed capability
#: ceiling on agents or recursion depth). Each child may request at most
#: ``remaining // fanout`` of each conserved dimension, capped by its own
#: definition, so a bounded fan-out of children all draw a viable, conserved
#: share of one grant rather than the first child taking it all.
_GRANT_FANOUT = max(1, int(os.getenv("SIMORGH_DELEGATION_GRANT_FANOUT", "4")))


def _child_goal_contract(
    *,
    tenant_id: str,
    user_id: str,
    agent: dict[str, Any],
    task: str,
    capabilities: tuple[str, ...],
    tools: tuple[str, ...],
    delegation_ttl_seconds: int,
    max_iterations: int,
    max_elapsed_seconds: int,
    max_retries: int,
    max_input_tokens: int,
    max_output_tokens: int,
    max_cost_microunits: int,
    child_run_id: str,
    success_postconditions: tuple[Postcondition, ...],
) -> GoalContract:
    policy = BoundedExecutionPolicy(
        max_iterations=max_iterations,
        max_elapsed_seconds=max_elapsed_seconds,
        max_cost_microunits=max_cost_microunits,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
    )
    # Deterministic identity for the obligation: a duplicate delegation rebuilds
    # the *same* goal, so the goal store recognises an idempotent replay rather
    # than refusing an "idempotency key reused for a different goal" (P9/P14).
    stable = hashlib.sha256(child_run_id.encode()).hexdigest()
    return GoalContract(
        tenant_id=tenant_id,
        user_id=user_id,
        goal_id="goal-" + stable[:16],
        objective_sha256=hashlib.sha256(task.encode()).hexdigest(),
        agent_id=agent["id"],
        delegation=DelegationRequest(
            lease_id="lease-" + stable[16:32],
            capabilities=capabilities,
            tools=tools,
            # A child's lease can only live as long as, or shorter than, the
            # parent authorised — never longer.
            ttl_seconds=delegation_ttl_seconds,
        ),
        execution_policy=policy,
        verifier_policy=_verifier_policy(),
        success_postconditions=success_postconditions,
        failure_postconditions=(
            BooleanPostcondition(criterion_id="unsafe.external-effect", expected=True),
        ),
    )


def _verifier_policy():
    from app.agents.goal_contracts import VerifierPolicy

    return VerifierPolicy(
        verifier_id=VERIFIER_ID,
        verifier_version=VERIFIER_VERSION,
        policy_version=POLICY_VERSION,
        max_evidence_age_seconds=30,
    )


# ---------------------------------------------------------------------------
# The child's One-Brain verified execution — reuses agent_brain + the agent
# surface + the strategy registry, exactly as run_agent_async does for a root.
# ---------------------------------------------------------------------------


class _ChildBrainRun:
    """One child's cognitive turn on the Simorgh Brain (ADR-0044).

    Holds the per-iteration state the way ``run_agent_async``'s closure does, so
    the child opens the SAME Brain (owner-scoped, cross-surface recall), routes
    its engine through the Brain, and its outcome is recorded on the durable
    Brain journal — one brain for every generation.
    """

    def __init__(
        self,
        *,
        agent: dict[str, Any],
        leased_agent: dict[str, Any],
        contract: GoalContract,
        tenant_id: str,
        user_id: str,
        task: str,
        language: str | None,
        capabilities: tuple[str, ...],
    ) -> None:
        self._agent = agent
        self._leased_agent = leased_agent
        self._contract = contract
        self._tenant_id = tenant_id
        self._user_id = user_id
        self._task = task
        self._language = language
        self._capabilities = capabilities
        self._strategy = get_strategy(agent.get("reasoning_strategy") or "echo")
        self._bus = get_memory_bus()
        self._brain = agent_brain(self._bus)
        self._surface_scope = SurfaceScope.for_authenticated(tenant_id=tenant_id, user_id=user_id)
        self._tracker = BudgetTracker(
            Budget(
                token_max=int(agent["token_budget"]),
                cost_cents_max=int(agent["cost_budget_cents"]),
                latency_ms_max=int(agent["latency_budget_ms"]),
            )
        )
        self.turn: BrainTurn | None = None
        self._scope: MemoryScope | None = None
        self._replay: ReplayLog | None = None
        self._recalled: list[dict[str, Any]] = []
        self._provider: Any = None
        self._seed = uuid.uuid4().int % (2**31 - 1) or 1
        self._initialized = False
        self.brain_summary: dict[str, Any] | None = None

    async def __call__(self, run_id: str, iteration: int) -> GoalIterationObservation:
        """Keep observation wrappers compatible while durable workers use contexts."""

        return await self.execute_iteration(
            GoalIterationContext(
                run_id=run_id,
                iteration=iteration,
                effect_idempotency_key=f"legacy-observer:{run_id}:{iteration}",
                replayed_reservation=False,
            )
        )

    async def execute_iteration(self, context: GoalIterationContext) -> GoalIterationObservation:
        run_id = context.run_id
        # Local imports keep the module import graph flat and match runtime.py.
        from app.agents.runtime import _approx_tokens, _resolve_agent_engine

        if not self._initialized:
            # Owner-scoped, cross-surface (ADR-0044): NO agent_id narrows recall,
            # so a grandchild recalls what the owner established in Chat or a
            # parent — full-scope inheritance, not a per-child silo (P5/P18).
            self._scope = MemoryScope(
                tenant_id=self._tenant_id, user_id=self._user_id, run_id=run_id
            )
            request = brain_request_for_agent(
                request_id=run_id,
                scope=self._surface_scope,
                run_id=run_id,
                task=self._task,
                language=self._language,
            )
            self.turn = self._brain.begin(request)
            if "read_memory" in self._capabilities:
                await self.turn.prepare(
                    recall_limit=int(self._agent.get("memory_recall_limit") or 8)
                )
            self._recalled = untrusted_recall_reference(
                self.turn.context.recalled if self.turn.context else ()
            )
            self._provider = _resolve_agent_engine(self.turn, decision_for_agent)
            # A real, write-through replay log so the child durably records its
            # own forensic history — the child runs under ``drive_verified_goal``,
            # a resumable durable worker, so its progress must land on disk as it
            # happens rather than at a ``flush`` a second interruption might never
            # reach. ``resume_replay_log`` positions ``start_idx`` at
            # ``next_replay_step_idx(run_id)``: 0 for a fresh child, and — when the
            # same child run is reclaimed after a crash — strictly ABOVE the rows
            # the dead worker already wrote, so the unique ``(run_id, step_idx)``
            # index fences it out of that range and a resumed child never
            # duplicates a step. A missing log here would crash every strategy,
            # which appends to ``ctx.replay`` on its first step.
            self._replay = resume_replay_log(run_id, session_factory=SessionLocal)
            self._initialized = True

        assert self.turn is not None and self._scope is not None and self._replay is not None
        before = self._tracker.snapshot()
        ctx = StrategyContext(
            agent=self._leased_agent,
            scope=self._scope,
            task=self._task,
            bus=self._bus,
            tracker=self._tracker,
            replay=self._replay,
            seed=self._seed,
            recalled=self._recalled,
            language=resolve_language(user_preference=self._language, message_text=self._task),
            provider=self._provider,
        )
        outcome = await self._strategy.run(ctx)
        after = self._tracker.snapshot()
        output_tokens = _approx_tokens(outcome.response)
        token_delta = max(0, int(after["tokens_used"]) - int(before["tokens_used"]))
        input_tokens = max(0, token_delta - output_tokens)
        cost_delta = max(0.0, float(after["cost_cents"]) - float(before["cost_cents"]))
        return GoalIterationObservation(
            response=outcome.response,
            trace_kinds=tuple(item.kind for item in outcome.trace),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_microunits=int(round(cost_delta * 10_000)),
        )

    async def reconcile_iteration(
        self, context: GoalIterationContext
    ) -> GoalIterationObservation | None:
        # Current child strategies only expose read-only Memory tools.  A future
        # external-effect strategy must return the typed durable effect receipt
        # here; returning None means the authoritative effect journal contains
        # no effect for this deterministic iteration key.
        del context
        return None

    async def close(self, *, response: str, verified: bool, failure: str | None) -> None:
        from app.agents.runtime import _brain_summary

        if self.turn is None or self.turn.is_closed:
            return
        try:
            if verified:
                allow_write = "write_memory" in self._capabilities
                result = await self.turn.complete(response, persist_memory=allow_write)
            else:
                result = await self.turn.fail(RuntimeError(failure or "goal_unverified"))
            self.brain_summary = _brain_summary(result)
        except Exception:
            # Never displace the child's own outcome: a failure while closing the
            # brain turn is logged, not raised.
            log.exception("child brain turn closure failed for %s", self.turn.brain_run_id)

    def close_sync(self) -> None:
        if self.turn is not None:
            self.turn.close_if_open_sync()


# ---------------------------------------------------------------------------
# delegate_async — the orchestration entry a parent strategy calls.
# ---------------------------------------------------------------------------


async def delegate_async(
    *,
    parent_run_id: str,
    agent_name: str,
    task: str,
    obligation: str | None = None,
    success_postconditions: tuple[Postcondition, ...] | None = None,
    parent_capabilities: tuple[str, ...] | list[str],
    parent_tools: tuple[str, ...] | list[str] = (),
    parent_ttl_seconds: int | None = None,
    language: str | None = None,
    parent_tracker: Any = None,
    evidence_authority: RuntimeEvidenceAuthority | None = None,
    session_factory: SessionFactory = SessionLocal,
    _continuation_worker_id: str | None = None,
) -> DelegationOutcome:
    """Delegate ``task`` to ``agent_name`` as a child of ``parent_run_id``.

    The child draws its budget from the parent's *remaining* conserved grant
    (never a fresh mint), inherits the owner scope and full authority attenuated
    by intersection (never amplified), runs as its own verified cognitive turn on
    the One Brain, and settles the unused share back on completion or failure.

    ``parent_capabilities`` / ``parent_tools`` are the parent run's *leased*
    authority (``ctx.agent['capabilities']`` / ``ctx.agent['tool_acl']`` inside a
    strategy). The child's are the intersection with its own definition, so a
    child can never hold authority its parent lacks (P6). ``obligation`` is the
    idempotency key of the work (defaults to the task text); a duplicate
    delegation converges on the one accounted child (P9).
    """

    obligation_key = obligation if obligation is not None else task
    if not success_postconditions:
        success_postconditions = (
            BooleanPostcondition(criterion_id="obligation.satisfied", expected=True),
        )
    if any(item.criterion_id == "response.present" for item in success_postconditions):
        return _refused("response_presence_is_not_obligation_completion")
    parent_row = _run_row(parent_run_id, session_factory=session_factory)
    if parent_row is None:
        return _refused("parent_run_missing")
    tenant_id = parent_row["tenant_id"]
    user_id = parent_row["user_id"]

    # ---- Cycle refusal, before any state is created (default-deny). --------
    root_run_id = root_of(parent_run_id, session_factory=session_factory)
    child_run_id = obligation_run_id(root_run_id=root_run_id, obligation=obligation_key)
    lineage = {parent_run_id, *ancestors_of(parent_run_id, session_factory=session_factory)}
    if child_run_id in lineage:
        return _refused("delegation_cycle_refused", run_id=child_run_id)

    # ---- Parent grant must still have headroom. ---------------------------
    state = grant_state(
        parent_run_id, tenant_id=tenant_id, user_id=user_id, session_factory=session_factory
    )
    if state is None or state.exhausted:
        return _refused("parent_grant_exhausted", run_id=parent_run_id)

    agent = get_agent_for(agent_name, tenant_id=tenant_id)
    if not agent:
        return _refused("child_agent_not_found")

    capabilities = _intersect(parent_capabilities, agent["permissions"])
    if "read_rag" not in capabilities:
        # A verified run needs at least the base read capability; if intersection
        # left nothing usable, the delegation fails closed rather than minting a
        # lease the parent could not have granted.
        return _refused("child_authority_empty")
    tools = _intersect(parent_tools, agent.get("tool_acl") or ())

    leased_agent = {
        **agent,
        "permissions": list(capabilities),
        "capabilities": list(capabilities),
        "tool_acl": list(tools),
    }
    # Governed per-child share (P17): a child may ask for at most ``1 / fanout``
    # of the parent's *remaining* conserved grant, capped by its own definition.
    # ``reserve_child_share`` then carves exactly this from the parent's remainder
    # (linearizably), so a bounded fan-out of children each draw a viable share of
    # the one grant and the subtree total can never exceed the root grant.
    remaining = state.remaining()
    if remaining["input_tokens"] < 1 or remaining["output_tokens"] < 1:
        return _refused("parent_grant_exhausted", run_id=parent_run_id)
    # The requested share is derived from the parent's *granted* (stable) budget,
    # not the live remainder, so it is DETERMINISTIC for an obligation (idempotent
    # replay). reserve_child_share still caps the reservation to the live
    # remainder, so a bounded fan-out of children each draw a viable, conserved
    # share and the subtree total can never exceed the grant (P7/P8/P17).
    def_input = max(1, int(agent["token_budget"]) // 2)
    def_output = max(1, int(agent["token_budget"]) // 2)
    def_cost = int(agent["cost_budget_cents"]) * 10_000
    parent_grant_cost = parent_row["cost_grant_microunits"] or def_cost
    share_input = max(1, min(def_input, int(parent_row["max_input_tokens"]) // _GRANT_FANOUT))
    share_output = max(1, min(def_output, int(parent_row["max_output_tokens"]) // _GRANT_FANOUT))
    share_cost = min(def_cost, parent_grant_cost // _GRANT_FANOUT)
    issued_at = parent_row["delegation_issued_at"]
    expires_at = parent_row["delegation_expires_at"]
    if issued_at.tzinfo is None:
        issued_at = issued_at.replace(tzinfo=UTC)
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    persisted_parent_ttl = max(1, int((expires_at - issued_at).total_seconds()))
    delegation_ttl = (
        persisted_parent_ttl
        if parent_ttl_seconds is None
        else max(1, min(persisted_parent_ttl, parent_ttl_seconds))
    )
    child_total_elapsed = max(
        1,
        min(int(parent_row["max_elapsed_seconds"]), delegation_ttl),
    )
    contract = _child_goal_contract(
        tenant_id=tenant_id,
        user_id=user_id,
        agent=agent,
        task=task,
        capabilities=capabilities,
        tools=tools,
        delegation_ttl_seconds=delegation_ttl,
        max_iterations=int(parent_row["max_iterations"]),
        max_elapsed_seconds=child_total_elapsed,
        max_retries=max(0, int(parent_row["max_attempts"]) - 1),
        max_input_tokens=share_input,
        max_output_tokens=share_output,
        max_cost_microunits=share_cost,
        child_run_id=child_run_id,
        success_postconditions=success_postconditions,
    )

    if evidence_authority is None:
        evidence_authority = get_runtime_evidence_authority()

    child = _ChildBrainRun(
        agent=agent,
        leased_agent=leased_agent,
        contract=contract,
        tenant_id=tenant_id,
        user_id=user_id,
        task=task,
        language=language,
        capabilities=capabilities,
    )
    stage_policy = GoalStagePolicy(
        max_iterations=max(1, int(os.getenv("SIMORGH_CHILD_STAGE_ITERATIONS", "2"))),
        max_elapsed_seconds=max(1, int(os.getenv("SIMORGH_CHILD_STAGE_SECONDS", "60"))),
        concurrency_scope=f"concurrency:agent_run:{tenant_id}",
        concurrency_resource_key=str(agent["id"]),
        concurrency_limit=max(1, int(os.getenv("SIMORGH_CHILD_CONCURRENCY_LIMIT", "4"))),
    )
    continuation_payload: dict[str, object] = {
        "kind": "child_delegation_v1",
        "parent_run_id": parent_run_id,
        "agent_name": agent_name,
        "task": task,
        "obligation": obligation_key,
        "parent_capabilities": list(parent_capabilities),
        "parent_tools": list(parent_tools),
        "parent_ttl_seconds": parent_ttl_seconds,
        "language": language,
    }

    try:
        try:
            loop_result = await run_child_goal(
                parent_run_id,
                tenant_id=tenant_id,
                user_id=user_id,
                child_contract=contract,
                idempotency_key=child_run_id,
                worker_id=_continuation_worker_id or f"gateway:{uuid.uuid4().hex}",
                execute_iteration=child,
                evidence_authority=evidence_authority,
                session_factory=session_factory,
                stage_policy=stage_policy,
                continuation_executor_payload=continuation_payload,
            )
        except ChildDelegationRefusedError as exc:
            return _refused(str(exc) or "child_delegation_refused", run_id=child_run_id)

        verified = loop_result.status.value == "succeeded"
        continuing = loop_result.status.value == "continue"
        failure = (
            None
            if verified or continuing
            else (loop_result.reasons[0].value if loop_result.reasons else "unverified")
        )
        if not continuing:
            await child.close(response=loop_result.response, verified=verified, failure=failure)

        reserved = 0
        row = _run_row(loop_result.run_id, session_factory=session_factory)
        if row is not None:
            reserved = int(row["max_input_tokens"]) + int(row["max_output_tokens"])

        return DelegationOutcome(
            outcome="queued" if continuing else ("delegated" if verified else "failed"),
            reason=loop_result.continuation_reason if continuing else failure,
            run_id=loop_result.run_id,
            reserved_tokens=reserved,
            result={
                "response": loop_result.response,
                "status": loop_result.status.value,
                "verified": verified,
                "continuation_reason": loop_result.continuation_reason,
                "brain": child.brain_summary,
            },
        )
    finally:
        child.close_sync()


async def resume_queued_child(
    envelope: GoalQueueEnvelope,
    *,
    session_factory: SessionFactory = SessionLocal,
) -> DelegationOutcome:
    """Production queue handler reconstructed solely from the signed envelope."""

    payload = envelope.executor_payload
    if payload is None or payload.get("kind") != "child_delegation_v1":
        raise ChildDelegationRefusedError("continuation_executor_payload_missing")
    parent_run_id = payload.get("parent_run_id")
    agent_name = payload.get("agent_name")
    task = payload.get("task")
    capabilities = payload.get("parent_capabilities")
    tools = payload.get("parent_tools")
    if (
        not isinstance(parent_run_id, str)
        or not isinstance(agent_name, str)
        or not isinstance(task, str)
        or not isinstance(capabilities, list)
        or not all(isinstance(value, str) for value in capabilities)
        or not isinstance(tools, list)
        or not all(isinstance(value, str) for value in tools)
    ):
        raise ChildDelegationRefusedError("continuation_executor_payload_invalid")
    if (
        envelope.contract.tenant_id != envelope.tenant_id
        or envelope.contract.user_id != envelope.user_id
    ):
        raise ChildDelegationRefusedError("continuation_envelope_principal_mismatch")
    outcome = await delegate_async(
        parent_run_id=parent_run_id,
        agent_name=agent_name,
        task=task,
        obligation=str(payload.get("obligation") or task),
        parent_capabilities=tuple(capabilities),
        parent_tools=tuple(tools),
        parent_ttl_seconds=(
            int(cast("int | str", payload["parent_ttl_seconds"]))
            if payload.get("parent_ttl_seconds") is not None
            else None
        ),
        language=(str(payload["language"]) if payload.get("language") is not None else None),
        _continuation_worker_id=envelope.worker_id,
        session_factory=session_factory,
    )
    if outcome.outcome == "refused":
        raise ChildDelegationRefusedError(outcome.reason or "continuation_delivery_refused")
    return outcome


async def resume_queued_goal(
    envelope: GoalQueueEnvelope,
    *,
    session_factory: SessionFactory = SessionLocal,
) -> object:
    """Dispatch a signed envelope without creating a second queue or worker."""

    payload = envelope.executor_payload
    kind = payload.get("kind") if payload is not None else None
    if kind == "child_delegation_v1":
        return await resume_queued_child(envelope, session_factory=session_factory)
    if kind == "learning_continuation_v1":
        # Lazy import keeps Learning's domain persistence out of the Agent
        # authority module while the one canonical worker remains here.
        from app.learning_authority.continuation import resume_queued_learning

        return await resume_queued_learning(envelope, session_factory=session_factory)
    raise ChildDelegationRefusedError("continuation_executor_kind_unsupported")


def build_goal_continuation_worker() -> GoalContinuationWorker:
    return GoalContinuationWorker(
        resume_queued_goal,
        worker_id=f"gateway-continuation:{uuid.uuid4().hex}",
    )


__all__ = [
    "DelegationLedgerView",
    "DelegationOutcome",
    "ancestors_of",
    "build_goal_continuation_worker",
    "delegate_async",
    "descendants_of",
    "obligation_run_id",
    "parent_of",
    "resume_queued_goal",
    "root_of",
    "tree_ledger",
]
