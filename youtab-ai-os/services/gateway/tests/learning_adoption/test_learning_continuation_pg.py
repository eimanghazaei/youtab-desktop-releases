"""Real PostgreSQL and OS-process proof for durable Learning continuation."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import signal
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.agents.goal_db_models import (
    AgentGoalCheckpoint,
    AgentGoalQueueItem,
    AgentGoalRun,
)
from app.agents.goal_queue import (
    GoalContinuationWorker,
    claim_next_continuation,
    release_continuation,
)
from app.agents.goal_runtime import GoalIterationContext
from app.agents.orchestration import resume_queued_goal
from app.agents.verification import GoalVerificationStatus
from app.db.learning_adoption_models import (
    LearningContinuationJob,
    LearningContinuationStep,
)
from app.db.principal_context import DatabasePrincipalContext, apply_database_principal
from app.learning_authority.continuation import (
    LearningContinuationExecutor,
    LearningContinuationRefusedError,
    ensure_learning_continuation,
    load_learning_continuation,
    resume_queued_learning,
    start_learning_continuation,
)
from app.learning_authority.contracts import LearningContinuationRequest
from sqlalchemy import create_engine, func, select, text, update
from sqlalchemy.orm import sessionmaker

_GATEWAY_ROOT = Path(__file__).resolve().parents[2]
_PROCESS_WORKER = Path(__file__).with_name("_learning_continuation_process_worker.py")
_MIGRATION_PATH = _GATEWAY_ROOT / "alembic" / "versions" / "0113_learning_continuation.py"


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_migration_0113_learning_continuation", _MIGRATION_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def learning_continuation_pg():
    admin_url = os.getenv("DATABASE_URL", "")
    if not admin_url.startswith(("postgresql://", "postgresql+psycopg://")):
        pytest.fail("DATABASE_URL must be migrated PostgreSQL; skipping is forbidden")
    root_engine = create_engine(admin_url, future=True)
    schema = f"learning_continuation_{uuid.uuid4().hex[:12]}"
    role = f"learning_continuation_test_{uuid.uuid4().hex[:12]}"
    password = f"continuation-{uuid.uuid4().hex}-42"
    agent_tables = (
        "agent_goal_runs",
        "agent_goal_attempts",
        "agent_goal_checkpoints",
        "agent_goal_evidence",
        "agent_goal_iteration_work",
        "agent_goal_queue",
    )
    continuation_tables = (
        "learning_continuation_jobs",
        "learning_continuation_steps",
    )
    with root_engine.begin() as connection:
        # Current single Alembic head. Must be bumped whenever a new migration
        # lands on top: 0115_verify_phase_fence (#555 VERIFY fence) ->
        # 0116_verify_loop_step (WP-11 canonical VERIFY loop-step, #556) ->
        # 0117_memory_claims (ADR-0068 structured memory claims) ->
        # 0118_memory_claim_maintenance_grants (claim-worker ACL closure) ->
        # 0119_contribution_sequence (exact candidate-batch replay ordering).
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
            "0119_contribution_sequence"
        )
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        connection.execute(
            text(
                f'CREATE ROLE "{role}" LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE '
                f"NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD '{password}'"
            )
        )
        database = str(connection.scalar(text("SELECT current_database()"))).replace('"', '""')
        connection.execute(text(f'GRANT CONNECT ON DATABASE "{database}" TO "{role}"'))
        connection.execute(text(f'GRANT USAGE ON SCHEMA public, "{schema}" TO "{role}"'))

    scoped_url = root_engine.url.update_query_dict({"options": f"-csearch_path={schema},public"})
    admin_engine = create_engine(scoped_url, future=True)
    migration = _load_migration()
    with admin_engine.connect() as connection:
        context = MigrationContext.configure(connection)
        previous = migration.op
        migration.op = Operations(context)
        try:
            migration.upgrade()
            connection.commit()
        finally:
            migration.op = previous
        for table_name in continuation_tables:
            assert connection.execute(
                text(
                    "SELECT c.relrowsecurity, c.relforcerowsecurity "
                    "FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
                    "WHERE n.nspname=:schema AND c.relname=:table_name"
                ),
                {"schema": schema, "table_name": table_name},
            ).one() == (True, True)
        for table_name in agent_tables:
            privileges = (
                "SELECT, INSERT, UPDATE"
                if table_name
                in {"agent_goal_runs", "agent_goal_iteration_work", "agent_goal_queue"}
                else "SELECT, INSERT"
            )
            connection.execute(
                text(f'GRANT {privileges} ON TABLE public."{table_name}" TO "{role}"')
            )
        for table_name in continuation_tables:
            connection.execute(
                text(f'GRANT SELECT, INSERT ON TABLE "{schema}"."{table_name}" TO "{role}"')
            )
        connection.commit()
    runtime_url = scoped_url.set(username=role, password=password).render_as_string(
        hide_password=False
    )
    runtime_engine = create_engine(runtime_url, future=True, pool_pre_ping=True)
    factory = sessionmaker(bind=runtime_engine, expire_on_commit=False, future=True)
    try:
        yield admin_engine, runtime_engine, factory, runtime_url
    finally:
        runtime_engine.dispose()
        admin_engine.dispose()
        with root_engine.begin() as connection:
            connection.execute(text(f'DROP OWNED BY "{role}"'))
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
            connection.execute(text(f'DROP ROLE "{role}"'))
        root_engine.dispose()


def _request(suffix: str, *, count: int = 40, stage: int = 7) -> LearningContinuationRequest:
    return LearningContinuationRequest(
        continuation_id=f"continuation-{suffix}",
        tenant_id=f"tenant-{suffix}",
        user_id=f"user-{suffix}",
        idempotency_key=f"learning-idempotency-{suffix}",
        authority_epoch=7,
        source_refs=tuple(f"evidence://source/{suffix}/{index}" for index in range(count)),
        stage_source_limit=stage,
    )


def _wait(path: Path, process: subprocess.Popen[str], timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise AssertionError(f"worker exited {process.returncode}\n{stdout}\n{stderr}")
        time.sleep(0.05)
    process.kill()
    raise AssertionError("Learning continuation process watermark timeout")


async def _drain(request: LearningContinuationRequest, factory) -> None:
    async def handler(envelope):
        return await resume_queued_goal(envelope, session_factory=factory)

    worker = GoalContinuationWorker(
        handler,
        worker_id=f"learning-drain:{uuid.uuid4().hex}",
        run_id=load_learning_continuation(
            continuation_id=request.continuation_id,
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            session_factory=factory,
        ).run_id,
        session_factory=factory,
        poll_seconds=0.01,
    )
    for _ in range(20_000):
        durable = load_learning_continuation(
            continuation_id=request.continuation_id,
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            session_factory=factory,
        )
        if not durable.snapshot.remaining_source_refs:
            return
        if not await worker.run_once():
            await asyncio.sleep(0.01)
    raise AssertionError("Learning continuation did not drain")


@pytest.mark.asyncio
async def test_pg_learning_continuation_survives_real_process_crash_and_restart(
    learning_continuation_pg, tmp_path
) -> None:
    admin_engine, _runtime_engine, factory, runtime_url = learning_continuation_pg
    suffix = uuid.uuid4().hex[:12]
    request = _request(suffix)
    first = await start_learning_continuation(request, session_factory=factory)
    assert first.status is GoalVerificationStatus.CONTINUE
    handshake = tmp_path / "learning-continuation.txt"
    environment = dict(os.environ)
    environment["DATABASE_URL"] = runtime_url
    environment["PYTHONPATH"] = str(_GATEWAY_ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    crashed = subprocess.Popen(  # noqa: ASYNC220 - deliberately replace the OS process
        [
            sys.executable,
            str(_PROCESS_WORKER),
            "crash",
            str(handshake),
            request.continuation_id,
            request.tenant_id,
            request.user_id,
        ],
        cwd=str(_GATEWAY_ROOT),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait(handshake, crashed)
    crashed.wait(timeout=10)
    assert crashed.returncode == -signal.SIGKILL
    assert handshake.read_text(encoding="utf-8").splitlines()[0] == "2"

    durable = load_learning_continuation(
        continuation_id=request.continuation_id,
        tenant_id=request.tenant_id,
        user_id=request.user_id,
        session_factory=factory,
    )
    expired = datetime.now(UTC) - timedelta(seconds=1)
    with admin_engine.begin() as connection:
        connection.execute(
            update(AgentGoalQueueItem)
            .where(
                AgentGoalQueueItem.run_id == durable.run_id,
                AgentGoalQueueItem.state == "leased",
            )
            .values(lease_expires_at=expired)
        )
        connection.execute(
            update(AgentGoalRun)
            .where(AgentGoalRun.id == durable.run_id)
            .values(lease_expires_at=expired)
        )
    handshake.unlink()
    replacement = subprocess.Popen(  # noqa: ASYNC220 - a different OS process resumes
        [
            sys.executable,
            str(_PROCESS_WORKER),
            "resume",
            str(handshake),
            request.continuation_id,
            request.tenant_id,
            request.user_id,
        ],
        cwd=str(_GATEWAY_ROOT),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait(handshake, replacement)
    replacement.wait(timeout=20)
    assert replacement.returncode == 0
    assert handshake.read_text(encoding="utf-8").strip() == "resumed"

    final = load_learning_continuation(
        continuation_id=request.continuation_id,
        tenant_id=request.tenant_id,
        user_id=request.user_id,
        session_factory=factory,
    )
    assert final.snapshot.remaining_source_refs == ()
    assert len(final.snapshot.accumulated_evidence_refs) == len(request.source_refs)
    with factory() as session:
        apply_database_principal(
            session,
            DatabasePrincipalContext(tenant_id=request.tenant_id, user_id=request.user_id),
        )
        run = session.get(AgentGoalRun, final.run_id)
        assert run is not None and run.state == "succeeded" and run.attempts_started == 1
        assert (
            session.scalar(
                select(func.count())
                .select_from(LearningContinuationStep)
                .where(LearningContinuationStep.continuation_id == request.continuation_id)
            )
            == 6
        )
        assert (
            session.scalar(
                select(func.count())
                .select_from(AgentGoalCheckpoint)
                .where(AgentGoalCheckpoint.run_id == final.run_id)
            )
            == 6
        )


@pytest.mark.asyncio
async def test_pg_learning_continuation_tenant_user_and_authority_are_fail_closed(
    learning_continuation_pg,
) -> None:
    _admin, _runtime, factory, _url = learning_continuation_pg
    request = _request(uuid.uuid4().hex[:12], count=21, stage=7)
    first = await start_learning_continuation(request, session_factory=factory)
    assert first.status is GoalVerificationStatus.CONTINUE
    with pytest.raises(LearningContinuationRefusedError, match="not_found_or_unauthorized"):
        load_learning_continuation(
            continuation_id=request.continuation_id,
            tenant_id="tenant-attacker",
            user_id="user-attacker",
            session_factory=factory,
        )
    with factory() as session:
        apply_database_principal(
            session,
            DatabasePrincipalContext(tenant_id=request.tenant_id, user_id="user-attacker"),
        )
        assert (
            session.scalar(
                select(LearningContinuationJob).where(
                    LearningContinuationJob.continuation_id == request.continuation_id
                )
            )
            is None
        )

    envelope = claim_next_continuation(
        worker_id=f"learning-authority-negative:{uuid.uuid4().hex}",
        run_id=first.run_id,
        session_factory=factory,
    )
    assert envelope is not None and envelope.run_id == first.run_id
    forged = replace(
        envelope,
        executor_payload={**(envelope.executor_payload or {}), "authority_epoch": 8},
    )
    with pytest.raises(LearningContinuationRefusedError, match="envelope_binding_mismatch"):
        await resume_queued_learning(forged, session_factory=factory)
    release_continuation(envelope, session_factory=factory)


@pytest.mark.asyncio
async def test_pg_learning_continuation_identity_is_principal_scoped_without_orphan_runs(
    learning_continuation_pg,
) -> None:
    _admin, _runtime, factory, _url = learning_continuation_pg
    suffix = uuid.uuid4().hex[:12]
    first_request = _request(suffix, count=14, stage=7)
    second_request = first_request.model_copy(
        update={
            "tenant_id": f"tenant-second-{suffix}",
            "user_id": f"user-second-{suffix}",
        }
    )
    first = await start_learning_continuation(first_request, session_factory=factory)
    second = await start_learning_continuation(second_request, session_factory=factory)
    assert first.run_id != second.run_id
    await _drain(first_request, factory)
    await _drain(second_request, factory)
    for request, run_id in (
        (first_request, first.run_id),
        (second_request, second.run_id),
    ):
        durable = load_learning_continuation(
            continuation_id=request.continuation_id,
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            session_factory=factory,
        )
        assert durable.run_id == run_id
        assert durable.snapshot.remaining_source_refs == ()
        with factory() as session:
            apply_database_principal(
                session,
                DatabasePrincipalContext(
                    tenant_id=request.tenant_id,
                    user_id=request.user_id,
                ),
            )
            run = session.get(AgentGoalRun, run_id)
            assert run is not None and run.state == "succeeded"


@pytest.mark.asyncio
async def test_pg_learning_continuation_conflict_is_serialized_before_agent_run_claim(
    learning_continuation_pg,
) -> None:
    _admin, _runtime, factory, _url = learning_continuation_pg
    suffix = uuid.uuid4().hex[:12]
    first_request = _request(suffix, count=14, stage=7)
    competing_request = first_request.model_copy(
        update={"idempotency_key": f"competing-idempotency-{suffix}"}
    )

    def start(request: LearningContinuationRequest):
        try:
            return asyncio.run(start_learning_continuation(request, session_factory=factory))
        except Exception as exc:  # outcome is asserted below across both racers
            return exc

    requests = (first_request, competing_request)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(start, requests))
    winners = [
        index for index, outcome in enumerate(outcomes) if not isinstance(outcome, Exception)
    ]
    refusals = [outcome for outcome in outcomes if isinstance(outcome, Exception)]
    assert len(winners) == 1
    assert len(refusals) == 1
    assert isinstance(refusals[0], LearningContinuationRefusedError)
    assert "binding_mismatch" in str(refusals[0])

    winner = requests[winners[0]]
    await _drain(winner, factory)
    with factory() as session:
        apply_database_principal(
            session,
            DatabasePrincipalContext(tenant_id=winner.tenant_id, user_id=winner.user_id),
        )
        assert (
            session.scalar(
                select(func.count())
                .select_from(AgentGoalRun)
                .where(
                    AgentGoalRun.tenant_id == winner.tenant_id,
                    AgentGoalRun.user_id == winner.user_id,
                    AgentGoalRun.goal_id == f"learning:{winner.continuation_id}",
                )
            )
            == 1
        )


@pytest.mark.asyncio
async def test_pg_learning_continuation_idempotency_never_duplicates_a_stage(
    learning_continuation_pg,
) -> None:
    _admin, _runtime, factory, _url = learning_continuation_pg
    request = _request(uuid.uuid4().hex[:12], count=35, stage=5)
    first = await start_learning_continuation(request, session_factory=factory)
    _contract, replay_run_id = ensure_learning_continuation(request, session_factory=factory)
    assert first.run_id == replay_run_id
    await _drain(request, factory)
    final = await start_learning_continuation(request, session_factory=factory)
    assert final.run_id == first.run_id and final.idempotent_replay is True
    with factory() as session:
        apply_database_principal(
            session,
            DatabasePrincipalContext(tenant_id=request.tenant_id, user_id=request.user_id),
        )
        steps = list(
            session.scalars(
                select(LearningContinuationStep)
                .where(LearningContinuationStep.continuation_id == request.continuation_id)
                .order_by(LearningContinuationStep.iteration_number)
            )
        )
        assert [int(step.iteration_number) for step in steps] == list(range(1, 8))
        assert len({str(step.step_digest) for step in steps}) == 7
    altered = request.model_copy(
        update={"source_refs": (*request.source_refs, "evidence://source/extra")}
    )
    with pytest.raises(LearningContinuationRefusedError, match="binding_mismatch"):
        await start_learning_continuation(altered, session_factory=factory)


@pytest.mark.asyncio
async def test_pg_learning_reconciliation_refuses_a_poisoned_persisted_step(
    learning_continuation_pg,
) -> None:
    _admin, _runtime, factory, _url = learning_continuation_pg
    request = _request(uuid.uuid4().hex[:12], count=12, stage=5)
    _contract, run_id = ensure_learning_continuation(request, session_factory=factory)
    durable = load_learning_continuation(
        continuation_id=request.continuation_id,
        tenant_id=request.tenant_id,
        user_id=request.user_id,
        session_factory=factory,
    )
    poisoned_refs = request.source_refs[: request.stage_source_limit]
    with factory() as session:
        apply_database_principal(
            session,
            DatabasePrincipalContext(
                tenant_id=request.tenant_id,
                user_id=request.user_id,
            ),
        )
        session.add(
            LearningContinuationStep(
                step_id="learning-step:" + ("a" * 48),
                continuation_id=request.continuation_id,
                run_id=run_id,
                tenant_id=request.tenant_id,
                user_id=request.user_id,
                iteration_number=1,
                # These offsets satisfy the database shape constraint but do
                # not describe iteration one. Reconciliation must validate the
                # complete expected stage, not merely trust a present row.
                start_offset=1,
                end_offset=1 + len(poisoned_refs),
                processed_source_refs=list(poisoned_refs),
                evidence_refs=[
                    f"evidence://poisoned/{index}" for index in range(len(poisoned_refs))
                ],
                step_digest="a" * 64,
                created_at=datetime.now(UTC),
            )
        )
        session.commit()

    executor = LearningContinuationExecutor(durable, session_factory=factory)
    with pytest.raises(
        LearningContinuationRefusedError,
        match="learning_continuation_step_replay_mismatch",
    ):
        await executor.reconcile_iteration(
            GoalIterationContext(
                run_id=run_id,
                iteration=1,
                effect_idempotency_key="poisoned-reconciliation-proof",
                replayed_reservation=True,
            )
        )


@pytest.mark.asyncio
async def test_pg_learning_continuation_preserves_complete_no_loss_horizon(
    learning_continuation_pg,
) -> None:
    _admin, _runtime, factory, _url = learning_continuation_pg
    request = _request(uuid.uuid4().hex[:12], count=257, stage=7)
    # A source URI may legitimately exceed the compact cursor contract. The
    # complete URI remains durable; progress is represented by an offset.
    request = request.model_copy(
        update={
            "source_refs": (
                *request.source_refs[:-1],
                "evidence://source/long/" + ("semantic-context-" * 80),
            )
        }
    )
    await start_learning_continuation(request, session_factory=factory)
    await _drain(request, factory)
    durable = load_learning_continuation(
        continuation_id=request.continuation_id,
        tenant_id=request.tenant_id,
        user_id=request.user_id,
        session_factory=factory,
    )
    assert durable.snapshot.remaining_source_refs == ()
    assert len(durable.snapshot.accumulated_evidence_refs) == 257
    with factory() as session:
        apply_database_principal(
            session,
            DatabasePrincipalContext(tenant_id=request.tenant_id, user_id=request.user_id),
        )
        job = session.get(
            LearningContinuationJob,
            (request.continuation_id, request.tenant_id, request.user_id),
        )
        assert job is not None
        assert tuple(job.source_refs) == request.source_refs
        processed = tuple(
            ref
            for step in session.scalars(
                select(LearningContinuationStep)
                .where(LearningContinuationStep.continuation_id == request.continuation_id)
                .order_by(LearningContinuationStep.iteration_number)
            )
            for ref in step.processed_source_refs
        )
        assert processed == request.source_refs


@pytest.mark.asyncio
async def test_pg_learning_continuation_migration_refuses_to_destroy_retained_horizon(
    learning_continuation_pg,
) -> None:
    admin_engine, runtime_engine, factory, _url = learning_continuation_pg
    request = _request(uuid.uuid4().hex[:12], count=15, stage=5)
    await start_learning_continuation(request, session_factory=factory)
    migration = _load_migration()
    with runtime_engine.connect() as runtime_connection:
        migration_role = str(runtime_connection.scalar(text("SELECT current_user")))
    with admin_engine.connect() as connection:
        connection.execute(
            text(f'ALTER TABLE learning_continuation_steps OWNER TO "{migration_role}"')
        )
        connection.execute(
            text(f'ALTER TABLE learning_continuation_jobs OWNER TO "{migration_role}"')
        )
        connection.execute(text(f'SET ROLE "{migration_role}"'))
        context = MigrationContext.configure(connection)
        previous = migration.op
        migration.op = Operations(context)
        try:
            with pytest.raises(RuntimeError, match="downgrade refused.*continuation"):
                migration.downgrade()
        finally:
            migration.op = previous
            connection.rollback()
            connection.execute(text("RESET ROLE"))
        assert (
            connection.scalar(
                text(
                    "SELECT count(*) FROM learning_continuation_jobs "
                    "WHERE continuation_id=:continuation_id"
                ),
                {"continuation_id": request.continuation_id},
            )
            == 1
        )
