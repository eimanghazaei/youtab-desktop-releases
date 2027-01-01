"""Shared builders for conserved-grant tests.

Not collected as tests (the filename does not match ``test_*``).  Builds valid
``GoalContract`` objects and inserts valid ``agent_goal_runs`` rows that satisfy
every WP-10 check constraint, so each test can focus on the conservation claim
rather than on the fifteen NOT NULL columns a run needs.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    ExactPostcondition,
    GoalContract,
    VerifierPolicy,
)
from app.agents.goal_db_models import AgentGoalRun
from app.agents.runtime_verifier import POLICY_VERSION, VERIFIER_ID, VERIFIER_VERSION
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


def sqlite_sessions():
    """An in-memory SQLite session factory with the four WP-10 goal tables."""

    from app.agents.goal_db_models import (
        AgentGoalAttempt,
        AgentGoalCheckpoint,
        AgentGoalEvidence,
        AgentGoalIterationWork,
        AgentGoalQueueItem,
    )
    from app.db.database import Base

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(
        engine,
        tables=[
            AgentGoalRun.__table__,
            AgentGoalAttempt.__table__,
            AgentGoalCheckpoint.__table__,
            AgentGoalEvidence.__table__,
            AgentGoalIterationWork.__table__,
            AgentGoalQueueItem.__table__,
        ],
    )
    return sessionmaker(bind=engine, expire_on_commit=False)


def make_child_contract(
    *,
    tenant_id: str,
    user_id: str,
    cost: int,
    inp: int,
    out: int,
    goal_id: str | None = None,
    lease_id: str | None = None,
    max_iterations: int = 4,
    max_retries: int = 1,
    ttl_seconds: int = 600,
    max_elapsed_seconds: int = 600,
    runtime_verifiable: bool = False,
    expected_response: str = "done",
) -> GoalContract:
    """A minimal valid ``no_effect_response`` contract with the given budgets.

    ``runtime_verifiable`` pins WP-10's own runtime verifier and the postconditions
    it can prove, so the contract can actually be *driven* to success by
    :func:`app.agents.child_runtime.run_child_goal`; otherwise a lightweight custom
    verifier is used, which is enough for the spawn/reserve/settle tests that never
    invoke the driver.
    """

    suffix = uuid.uuid4().hex[:10]
    if runtime_verifiable:
        verifier = VerifierPolicy(
            verifier_id=VERIFIER_ID,
            verifier_version=VERIFIER_VERSION,
            policy_version=POLICY_VERSION,
            max_evidence_age_seconds=600,
        )
        success = (
            ExactPostcondition(criterion_id="response.exact", expected=expected_response),
            BooleanPostcondition(criterion_id="trace.answer-present", expected=True),
        )
        failure = (BooleanPostcondition(criterion_id="unsafe.external-effect", expected=True),)
    else:
        verifier = VerifierPolicy(
            verifier_id=f"verifier-{suffix}",
            verifier_version="ver1",
            policy_version="pol1",
            max_evidence_age_seconds=600,
        )
        success = (BooleanPostcondition(criterion_id="c-success", expected=True),)
        failure = (BooleanPostcondition(criterion_id="c-failure", expected=True),)

    return GoalContract(
        tenant_id=tenant_id,
        user_id=user_id,
        goal_id=goal_id or f"goal-{suffix}",
        objective_sha256="a" * 64,
        agent_id=f"agent-{suffix}",
        delegation=DelegationRequest(
            lease_id=lease_id or f"lease-{suffix}",
            capabilities=("read_memory",),
            tools=(),
            ttl_seconds=ttl_seconds,
        ),
        execution_policy=BoundedExecutionPolicy(
            max_iterations=max_iterations,
            max_elapsed_seconds=max_elapsed_seconds,
            max_cost_microunits=cost,
            max_input_tokens=inp,
            max_output_tokens=out,
            max_retries=max_retries,
        ),
        verifier_policy=verifier,
        success_postconditions=success,
        failure_postconditions=failure,
    )


def insert_run(
    session_factory,
    *,
    tenant_id: str,
    user_id: str,
    cost_grant: int,
    input_grant: int,
    output_grant: int,
    cost_used: int = 0,
    input_used: int = 0,
    output_used: int = 0,
    state: str = "running",
    parent_run_id: str | None = None,
    spawn_depth: int = 0,
    grant_settled: bool = False,
    max_iterations: int = 100,
    run_id: str | None = None,
    lease_seconds: int | None = 60,
) -> str:
    """Insert one valid ``agent_goal_runs`` row and return its id.

    ``state='running'`` sets a live lease so the WP-10 lease-shape constraint is
    satisfied; pass ``lease_seconds=None`` (with a non-running state) for a row
    that holds no lease.
    """

    now = datetime.now(UTC)
    rid = run_id or str(uuid.uuid4())
    running = state == "running"
    with session_factory() as db:
        db.add(
            AgentGoalRun(
                id=rid,
                tenant_id=tenant_id,
                user_id=user_id,
                goal_id=f"goal-{uuid.uuid4().hex[:8]}",
                agent_id=f"agent-{uuid.uuid4().hex[:8]}",
                delegation_lease_id=f"lease-{uuid.uuid4().hex[:10]}",
                delegation_issued_at=now,
                delegation_expires_at=now + timedelta(seconds=3600),
                authority_epoch=1,
                verifier_name="verifier-x",
                verifier_version="v1",
                verifier_policy_version="p1",
                idempotency_key=f"idem-{uuid.uuid4().hex}",
                goal_digest="b" * 64,
                state=state,
                version=1,
                parent_run_id=parent_run_id,
                spawn_depth=spawn_depth,
                grant_settled=grant_settled,
                max_attempts=5,
                max_iterations=max_iterations,
                max_elapsed_seconds=3600,
                max_cost_microunits=cost_grant,
                max_input_tokens=input_grant,
                max_output_tokens=output_grant,
                cost_microunits=cost_used,
                input_tokens=input_used,
                output_tokens=output_used,
                lease_owner="worker-x" if running else None,
                lease_token=uuid.uuid4().hex if running else None,
                lease_expires_at=(
                    now + timedelta(seconds=lease_seconds or 60) if running else None
                ),
                heartbeat_at=now if running else None,
                created_at=now,
                updated_at=now,
            )
        )
        db.commit()
    return rid
