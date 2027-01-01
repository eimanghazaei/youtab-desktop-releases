"""A child's allowance is carved out of its parent's, and the tree spends one grant.

These are the *logical* conservation contracts, single-threaded, so they run on
SQLite as well as PostgreSQL: share-ceiling arithmetic, the typed exhaustion
refusal, reserve/settle bookkeeping, inductive recursion (a grandchild draws from
its child, not the root), the well-founded ``spawn_depth`` ordering, and
idempotent obligation convergence.  The claims that need genuine parallelism or
process death live in ``test_grant_linearizability`` and
``test_delegated_kill_and_grant`` and run on real PostgreSQL.
"""

from __future__ import annotations

import uuid

import pytest
from app.agents.child_runtime import (
    ChildDelegationRefusedError,
    run_child_goal,
    spawn_child_run,
)
from app.agents.goal_db_models import AgentGoalRun
from app.agents.goal_runtime import GoalIterationObservation
from app.agents.grants import (
    GrantExhaustedError,
    grant_state,
    release_child_share,
    reserve_child_share,
    settle_child_grant,
    share_ceiling,
)
from app.agents.verification import GoalVerificationStatus

from tests.agents.grant_harness import insert_run, make_child_contract, sqlite_sessions
from tests.agents.runtime_evidence import LocalTestRuntimeObservationEvidenceAuthority

TENANT = "tenant-grant"
USER = "user-grant"


@pytest.fixture
def sessions():
    return sqlite_sessions()


def _grant(factory, run_id: str):
    return grant_state(run_id, tenant_id=TENANT, user_id=USER, session_factory=factory)


def test_a_child_share_is_capped_by_the_parents_remainder(sessions) -> None:
    """share_ceiling never returns more than what is left, per dimension."""

    parent = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=1_000,
        input_grant=800,
        output_grant=500,
        cost_used=600,  # 400 left
        input_used=800,  # 0 left
        output_used=100,  # 400 left
    )
    carved = share_ceiling(
        parent,
        tenant_id=TENANT,
        user_id=USER,
        requested_cost_microunits=1_000,
        requested_input_tokens=1_000,
        requested_output_tokens=300,
        session_factory=sessions,
    )
    # cost capped to 400 left, input capped to 0 left, output honoured at 300 (<400 left).
    assert carved == (400, 0, 300)


def test_reserve_then_release_returns_the_share(sessions) -> None:
    parent = insert_run(
        sessions, tenant_id=TENANT, user_id=USER, cost_grant=100, input_grant=100, output_grant=100
    )
    assert reserve_child_share(
        parent,
        tenant_id=TENANT,
        user_id=USER,
        cost_microunits=40,
        input_tokens=30,
        output_tokens=20,
        session_factory=sessions,
    )
    state = _grant(sessions, parent)
    assert (
        state.cost_committed_microunits,
        state.input_committed_tokens,
        state.output_committed_tokens,
    ) == (40, 30, 20)
    release_child_share(
        parent,
        tenant_id=TENANT,
        user_id=USER,
        cost_microunits=40,
        input_tokens=30,
        output_tokens=20,
        session_factory=sessions,
    )
    state = _grant(sessions, parent)
    assert (
        state.cost_committed_microunits,
        state.input_committed_tokens,
        state.output_committed_tokens,
    ) == (0, 0, 0)


def test_siblings_cannot_jointly_outspend_the_parent_grant(sessions) -> None:
    """Five children of 30 units cannot all fit a grant that holds only 100."""

    parent = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=100,
        input_grant=100,
        output_grant=100,
    )
    admitted = 0
    for _ in range(5):
        if reserve_child_share(
            parent,
            tenant_id=TENANT,
            user_id=USER,
            cost_microunits=30,
            input_tokens=30,
            output_tokens=30,
            session_factory=sessions,
        ):
            admitted += 1
    assert admitted == 3  # 3 * 30 = 90 <= 100; the 4th (120) is refused
    state = _grant(sessions, parent)
    assert state.cost_committed_microunits == 90
    assert state.cost_committed_microunits <= state.cost_grant_microunits


def test_a_child_is_funded_from_the_parents_remaining_not_a_fresh_budget(sessions) -> None:
    """spawn_child_run debits the parent and links the child; the child is no root."""

    parent = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=1_000,
        input_grant=1_000,
        output_grant=1_000,
    )
    contract = make_child_contract(tenant_id=TENANT, user_id=USER, cost=400, inp=400, out=400)
    child_id, created, effective = spawn_child_run(
        parent,
        tenant_id=TENANT,
        user_id=USER,
        child_contract=contract,
        idempotency_key=f"idem-{uuid.uuid4().hex}",
        session_factory=sessions,
    )
    assert created
    # The parent's ledger now holds the child's whole carved share.
    assert _grant(sessions, parent).cost_committed_microunits == 400
    with sessions() as db:
        child = db.get(AgentGoalRun, child_id)
        assert child.parent_run_id == parent
        assert child.spawn_depth == 1
        assert child.max_cost_microunits == 400  # its grant IS the carved share
        assert child.cost_microunits == 0  # it has spent nothing of it yet
        assert effective.execution_policy.max_cost_microunits == 400


def test_an_exhausted_grant_refuses_with_a_type_and_a_remainder(sessions) -> None:
    """A parent with no token headroom refuses a child with a typed error + balance."""

    parent = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=1_000,
        input_grant=500,
        output_grant=500,
        input_used=500,  # no input headroom at all
    )
    contract = make_child_contract(tenant_id=TENANT, user_id=USER, cost=10, inp=10, out=10)
    with pytest.raises(GrantExhaustedError) as excinfo:
        spawn_child_run(
            parent,
            tenant_id=TENANT,
            user_id=USER,
            child_contract=contract,
            idempotency_key=f"idem-{uuid.uuid4().hex}",
            session_factory=sessions,
        )
    assert excinfo.value.remaining["input_tokens"] == 0
    assert excinfo.value.ledger_run_id == parent
    # Nothing was created; the parent's ledger is untouched.
    assert _grant(sessions, parent).cost_committed_microunits == 0


def test_a_grandchild_draws_from_the_child_not_the_root(sessions) -> None:
    """Recursion is uniform: a grandchild's share is debited from its parent (the child)."""

    root = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=1_000,
        input_grant=1_000,
        output_grant=1_000,
    )
    child_contract = make_child_contract(tenant_id=TENANT, user_id=USER, cost=400, inp=400, out=400)
    child_id, _c, _e = spawn_child_run(
        root,
        tenant_id=TENANT,
        user_id=USER,
        child_contract=child_contract,
        idempotency_key=f"idem-{uuid.uuid4().hex}",
        session_factory=sessions,
    )
    gc_contract = make_child_contract(tenant_id=TENANT, user_id=USER, cost=300, inp=300, out=300)
    grandchild_id, _c2, _e2 = spawn_child_run(
        child_id,
        tenant_id=TENANT,
        user_id=USER,
        child_contract=gc_contract,
        idempotency_key=f"idem-{uuid.uuid4().hex}",
        session_factory=sessions,
    )
    # The grandchild debited the CHILD, not the root: the root still shows only the
    # child's 400 share, while the child shows the grandchild's 300.
    assert _grant(sessions, root).cost_committed_microunits == 400
    assert _grant(sessions, child_id).cost_committed_microunits == 300
    with sessions() as db:
        assert db.get(AgentGoalRun, grandchild_id).spawn_depth == 2


def test_the_subtree_never_exceeds_the_root_grant(sessions) -> None:
    """However the tree fans out, the sum of live holds under the root stays <= its grant."""

    root = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=100,
        input_grant=100,
        output_grant=100,
    )
    # Try to spawn many children of 25 units each; only four can be funded.
    funded = 0
    for _ in range(8):
        try:
            spawn_child_run(
                root,
                tenant_id=TENANT,
                user_id=USER,
                child_contract=make_child_contract(
                    tenant_id=TENANT, user_id=USER, cost=25, inp=25, out=25
                ),
                idempotency_key=f"idem-{uuid.uuid4().hex}",
                session_factory=sessions,
            )
            funded += 1
        except GrantExhaustedError:
            pass
    assert funded == 4
    root_state = _grant(sessions, root)
    assert root_state.cost_committed_microunits == 100
    assert root_state.cost_committed_microunits <= root_state.cost_grant_microunits


def test_spawn_depth_is_a_well_founded_ordering(sessions) -> None:
    """Every child sits strictly deeper than its parent, and none is its own parent."""

    root = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=1_000,
        input_grant=1_000,
        output_grant=1_000,
    )
    depths = [0]
    current = root
    for _ in range(4):
        current, _c, _e = spawn_child_run(
            current,
            tenant_id=TENANT,
            user_id=USER,
            child_contract=make_child_contract(
                tenant_id=TENANT, user_id=USER, cost=10, inp=10, out=10
            ),
            idempotency_key=f"idem-{uuid.uuid4().hex}",
            session_factory=sessions,
        )
        with sessions() as db:
            row = db.get(AgentGoalRun, current)
        depths.append(row.spawn_depth)
        assert row.parent_run_id != row.id
    assert depths == [0, 1, 2, 3, 4]  # strictly increasing: a well-founded chain


def test_two_spawns_for_one_obligation_converge_on_a_single_child(sessions) -> None:
    """An idempotent re-spawn returns the existing child and does not charge twice."""

    parent = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=1_000,
        input_grant=1_000,
        output_grant=1_000,
    )
    key = f"obligation-{uuid.uuid4().hex}"
    contract = make_child_contract(tenant_id=TENANT, user_id=USER, cost=300, inp=300, out=300)
    first_id, first_created, _e = spawn_child_run(
        parent,
        tenant_id=TENANT,
        user_id=USER,
        child_contract=contract,
        idempotency_key=key,
        session_factory=sessions,
    )
    second_id, second_created, _e2 = spawn_child_run(
        parent,
        tenant_id=TENANT,
        user_id=USER,
        child_contract=contract,
        idempotency_key=key,
        session_factory=sessions,
    )
    assert first_created and not second_created
    assert first_id == second_id
    # Charged exactly once: 300, not 600.
    assert _grant(sessions, parent).cost_committed_microunits == 300


def test_settlement_returns_only_the_unused_remainder(sessions) -> None:
    """A terminal child returns its unused share; its actual spend stays charged."""

    parent = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=1_000,
        input_grant=1_000,
        output_grant=1_000,
    )
    contract = make_child_contract(tenant_id=TENANT, user_id=USER, cost=400, inp=400, out=400)
    child_id, _c, _e = spawn_child_run(
        parent,
        tenant_id=TENANT,
        user_id=USER,
        child_contract=contract,
        idempotency_key=f"idem-{uuid.uuid4().hex}",
        session_factory=sessions,
    )
    # The child spends 120 of its 400 share, then reaches a terminal state.
    from datetime import UTC, datetime

    with sessions() as db:
        child = db.get(AgentGoalRun, child_id)
        child.cost_microunits = 120
        child.input_tokens = 90
        child.output_tokens = 60
        child.state = "failed"
        child.terminal_at = datetime.now(UTC)
        db.commit()

    assert settle_child_grant(child_id, tenant_id=TENANT, user_id=USER, session_factory=sessions)
    # Parent keeps the 120 the child actually spent; the 280 unused came back.
    assert _grant(sessions, parent).cost_committed_microunits == 120
    # A second settle is a no-op: the share is not returned twice.
    assert not settle_child_grant(
        child_id, tenant_id=TENANT, user_id=USER, session_factory=sessions
    )
    assert _grant(sessions, parent).cost_committed_microunits == 120


def test_a_child_of_another_tenant_is_refused(sessions) -> None:
    """A child contract for a different principal cannot be spawned off this parent."""

    parent = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=1_000,
        input_grant=1_000,
        output_grant=1_000,
    )
    foreign = make_child_contract(tenant_id="other-tenant", user_id=USER, cost=10, inp=10, out=10)
    with pytest.raises(ChildDelegationRefusedError):
        spawn_child_run(
            parent,
            tenant_id=TENANT,
            user_id=USER,
            child_contract=foreign,
            idempotency_key=f"idem-{uuid.uuid4().hex}",
            session_factory=sessions,
        )


@pytest.mark.asyncio
async def test_run_child_goal_drives_the_child_and_settles_the_remainder(sessions) -> None:
    """The continuation driver: spawn -> drive to verified success -> settle unused.

    Exercises the full composition WP-10 deferred, end to end, on one grant.
    """

    parent = insert_run(
        sessions,
        tenant_id=TENANT,
        user_id=USER,
        cost_grant=100_000,
        input_grant=100_000,
        output_grant=100_000,
    )
    child_contract = make_child_contract(
        tenant_id=TENANT,
        user_id=USER,
        cost=10_000,
        inp=10_000,
        out=10_000,
        max_iterations=3,
        runtime_verifiable=True,
        expected_response="done",
    )

    # A child goal is gated by the SAME trusted-evidence authority as any goal
    # (ADR-0056). Inject a local test authority and feed it each iteration's
    # observation, exactly as the top-level runtime does for a parent goal.
    evidence_authority = LocalTestRuntimeObservationEvidenceAuthority()

    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        observation = GoalIterationObservation(
            response="done",
            trace_kinds=("answer",),
            input_tokens=10,
            output_tokens=10,
            cost_microunits=10,
        )
        evidence_authority.record_executor_observation(
            response=observation.response,
            trace_kinds=observation.trace_kinds,
        )
        return observation

    result = await run_child_goal(
        parent,
        tenant_id=TENANT,
        user_id=USER,
        child_contract=child_contract,
        idempotency_key=f"obligation-{uuid.uuid4().hex}",
        worker_id="worker-child",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=evidence_authority,
    )
    assert result.status is GoalVerificationStatus.SUCCEEDED
    # After settlement the parent holds only what the child actually consumed,
    # which is far below the 10_000 share it reserved up front.
    parent_state = _grant(sessions, parent)
    assert 0 < parent_state.cost_committed_microunits < 10_000
    with sessions() as db:
        child = db.query(AgentGoalRun).filter(AgentGoalRun.parent_run_id == parent).one()
        assert child.grant_settled is True
