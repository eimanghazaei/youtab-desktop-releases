"""PostgreSQL proofs for autonomous, signed Agent continuation delivery."""

from __future__ import annotations

import os
import pathlib
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    ExactPostcondition,
    GoalContract,
    VerifierPolicy,
)
from app.agents.goal_db_models import (
    AgentGoalAttempt,
    AgentGoalEvidence,
    AgentGoalIterationWork,
    AgentGoalQueueItem,
    AgentGoalRun,
)
from app.agents.goal_queue import GoalContinuationWorker, GoalQueueEnvelope
from app.agents.goal_runtime import (
    GoalIterationContext,
    GoalIterationObservation,
    GoalStagePolicy,
    drive_verified_goal,
)
from app.agents.goal_store import GoalStoreRefused
from app.agents.orchestration import _child_goal_contract
from app.agents.runtime_verifier import POLICY_VERSION, VERIFIER_ID, VERIFIER_VERSION
from app.agents.verification import GoalVerificationStatus
from app.db.user_models import User
from app.effects.db_models import EffectIntentRow, EffectReceiptRow
from sqlalchemy import create_engine, func, select, text, update
from sqlalchemy.orm import sessionmaker

from tests.agents.runtime_evidence import LocalTestRuntimeObservationEvidenceAuthority

_PROCESS_WORKER = pathlib.Path(__file__).with_name("_agent_continuation_process_worker.py")
_GATEWAY_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MAIN = _GATEWAY_ROOT / "app" / "main.py"
_REQUIRED_PG_URL = os.getenv("AGENT_CONTINUATION_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not _REQUIRED_PG_URL.startswith("postgresql"),
    reason="dedicated continuation PostgreSQL proof runs in its blocking CI step",
)


@pytest.fixture()
def pg():
    url = os.getenv("AGENT_CONTINUATION_TEST_DATABASE_URL", "")
    if not url.startswith("postgresql"):
        pytest.fail("AGENT_CONTINUATION_TEST_DATABASE_URL must be real migrated PostgreSQL")
    engine = create_engine(url, future=True)
    with engine.connect() as connection:
        assert (
            connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            == "0093_agent_continuation_queue"
        )
        for table in (
            "agent_goal_queue",
            "agent_goal_iteration_work",
            "effect_intents",
            "effect_receipts",
        ):
            assert connection.execute(text("SELECT to_regclass(:n)"), {"n": table}).scalar_one()
    yield engine, sessionmaker(bind=engine, expire_on_commit=False, future=True)
    engine.dispose()


@pytest.fixture(autouse=True)
def _isolate_continuation_case(pg):
    """Each worker proof must claim only the envelope created by that case."""

    engine, _factory = pg
    with engine.begin() as connection:
        # TRUNCATE is intentional in this dedicated disposable database: the
        # append-only trigger correctly forbids DELETE, while cross-case queue
        # residue would let a worker claim another test's valid envelope.
        connection.execute(text("TRUNCATE agent_goal_runs CASCADE"))


def _contract(factory, suffix: str, iterations: int = 6) -> GoalContract:
    tenant, user = f"continuation-tenant-{suffix}", f"continuation-user-{suffix}"
    with factory() as db:
        db.add(
            User(
                id=user,
                org_id=tenant,
                username=f"continuation-{suffix}",
                hashed_password="not-login",
                role="viewer",
                permissions=[],
                active=True,
            )
        )
        db.commit()
    return GoalContract(
        tenant_id=tenant,
        user_id=user,
        goal_id=f"goal-{suffix}",
        objective_sha256="a" * 64,
        agent_id=f"agent-{suffix}",
        delegation=DelegationRequest(
            lease_id=f"lease-{suffix}", capabilities=("read_rag",), ttl_seconds=600
        ),
        execution_policy=BoundedExecutionPolicy(
            max_iterations=iterations,
            max_elapsed_seconds=600,
            max_cost_microunits=60_000,
            max_input_tokens=60_000,
            max_output_tokens=60_000,
            max_retries=1,
        ),
        verifier_policy=VerifierPolicy(
            verifier_id=VERIFIER_ID,
            verifier_version=VERIFIER_VERSION,
            policy_version=POLICY_VERSION,
            max_evidence_age_seconds=60,
        ),
        success_postconditions=(
            ExactPostcondition(criterion_id="response.exact", expected="done"),
            BooleanPostcondition(criterion_id="trace.answer-present", expected=True),
        ),
        failure_postconditions=(
            BooleanPostcondition(criterion_id="unsafe.external-effect", expected=True),
        ),
    )


class ReadOnlyExecutor:
    def __init__(self, authority, succeed_at: int):
        self.authority, self.succeed_at = authority, succeed_at

    async def execute_iteration(self, context: GoalIterationContext) -> GoalIterationObservation:
        response = "done" if context.iteration >= self.succeed_at else "pending"
        self.authority.record_executor_observation(response=response, trace_kinds=("answer",))
        return GoalIterationObservation(
            response=response,
            trace_kinds=("answer",),
            input_tokens=10,
            output_tokens=10,
            cost_microunits=10,
        )

    async def reconcile_iteration(
        self, _context: GoalIterationContext
    ) -> GoalIterationObservation | None:
        return None


async def _initial(contract, key, factory, authority, succeed_at, payload):
    return await drive_verified_goal(
        contract,
        idempotency_key=key,
        worker_id=f"initial-{uuid.uuid4().hex}",
        execute_iteration=ReadOnlyExecutor(authority, succeed_at),
        stage_policy=GoalStagePolicy(max_iterations=1, max_elapsed_seconds=60),
        session_factory=factory,
        evidence_authority=authority,
        continuation_executor_payload=payload,
    )


@pytest.mark.asyncio
async def test_replacement_workers_drain_signed_chain_to_terminal(pg):
    _engine, factory = pg
    suffix = uuid.uuid4().hex[:12]
    contract = _contract(factory, suffix)
    key = f"obligation-{suffix}"
    authority = LocalTestRuntimeObservationEvidenceAuthority()
    first = await _initial(
        contract, key, factory, authority, 5, {"kind": "test_read_only_v1", "idempotency_key": key}
    )
    assert first.status is GoalVerificationStatus.CONTINUE
    for stage in range(2, 6):
        stage_authority = LocalTestRuntimeObservationEvidenceAuthority()
        executor = ReadOnlyExecutor(stage_authority, 5)

        async def handle(envelope: GoalQueueEnvelope, *, _a=stage_authority, _e=executor):
            await drive_verified_goal(
                envelope.contract,
                idempotency_key=key,
                worker_id=envelope.worker_id,
                execute_iteration=_e,
                stage_policy=GoalStagePolicy(max_iterations=1, max_elapsed_seconds=60),
                session_factory=factory,
                evidence_authority=_a,
                continuation_executor_payload=envelope.executor_payload,
            )

        assert await GoalContinuationWorker(
            handle, worker_id=f"replacement-{stage}-{uuid.uuid4().hex}", session_factory=factory
        ).run_once()
    with factory() as db:
        run = db.get(AgentGoalRun, first.run_id)
        assert (
            run
            and run.state == "succeeded"
            and run.attempts_started == 1
            and run.iterations_completed == 5
        )
        assert (
            db.scalar(
                select(func.count())
                .select_from(AgentGoalAttempt)
                .where(AgentGoalAttempt.run_id == run.id)
            )
            == 1
        )
        queue = list(
            db.scalars(
                select(AgentGoalQueueItem)
                .where(AgentGoalQueueItem.run_id == run.id)
                .order_by(AgentGoalQueueItem.stage_number)
            )
        )
        assert (
            len(queue) == 4
            and all(q.state == "completed" for q in queue)
            and queue[0].previous_envelope_digest == "0" * 64
        )
        assert all(
            queue[i].previous_envelope_digest == queue[i - 1].envelope_digest
            for i in range(1, len(queue))
        )
        assert all(q.spawn_depth == run.spawn_depth for q in queue)


@pytest.mark.asyncio
async def test_rotation_verifies_old_envelopes_but_signs_new_work_with_current_key(pg, monkeypatch):
    _engine, factory = pg
    old_key = "old-continuation-pg-key-" + "a" * 40
    new_key = "new-continuation-pg-key-" + "b" * 40
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY", old_key)
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY_VERSION", "1")
    suffix = uuid.uuid4().hex[:12]
    old_contract = _contract(factory, suffix, 2)
    old_authority = LocalTestRuntimeObservationEvidenceAuthority()
    old_first = await _initial(
        old_contract,
        f"rotation-old-{suffix}",
        factory,
        old_authority,
        2,
        {"kind": "test_read_only_v1", "idempotency_key": f"rotation-old-{suffix}"},
    )

    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY", new_key)
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY_VERSION", "2")
    monkeypatch.setenv("AGENT_CONTINUATION_VERIFY_KEYS", '{"1":"' + old_key + '"}')
    resumed_authority = LocalTestRuntimeObservationEvidenceAuthority()

    async def handle(envelope: GoalQueueEnvelope):
        await drive_verified_goal(
            envelope.contract,
            idempotency_key=f"rotation-old-{suffix}",
            worker_id=envelope.worker_id,
            execute_iteration=ReadOnlyExecutor(resumed_authority, 2),
            stage_policy=GoalStagePolicy(max_iterations=1, max_elapsed_seconds=60),
            session_factory=factory,
            evidence_authority=resumed_authority,
            continuation_executor_payload=envelope.executor_payload,
        )

    assert await GoalContinuationWorker(
        handle, worker_id=f"rotation-{uuid.uuid4().hex}", session_factory=factory
    ).run_once()
    with factory() as db:
        old_item = db.scalar(
            select(AgentGoalQueueItem).where(AgentGoalQueueItem.run_id == old_first.run_id)
        )
        assert old_item and old_item.signing_key_version == 1 and old_item.state == "completed"

    new_suffix = uuid.uuid4().hex[:12]
    new_contract = _contract(factory, new_suffix, 3)
    new_authority = LocalTestRuntimeObservationEvidenceAuthority()
    new_first = await _initial(
        new_contract,
        f"rotation-new-{new_suffix}",
        factory,
        new_authority,
        3,
        {"kind": "test_read_only_v1", "idempotency_key": f"rotation-new-{new_suffix}"},
    )
    with factory() as db:
        new_item = db.scalar(
            select(AgentGoalQueueItem).where(AgentGoalQueueItem.run_id == new_first.run_id)
        )
        assert new_item and new_item.signing_key_version == 2


_SIGNED_BOUNDARY_TAMPERS = (
    "identity",
    "tenant",
    "user",
    "parent",
    "spawn_depth",
    "frontier",
    "unresolved_obligation",
    "goal",
    "idempotency",
    "executor_payload",
    "cost_counter",
    "input_counter",
    "output_counter",
    "authority_epoch",
    "predecessor_chain",
    "contract_payload",
    "envelope_digest",
    "signature",
    "signing_key_version",
)


def _tamper_signed_boundary(engine, *, queue_id: str, boundary: str) -> None:
    assignments = {
        "identity": "id = :text_value",
        "tenant": "tenant_id = :text_value",
        "user": "user_id = :text_value",
        "parent": "parent_run_id = :text_value",
        "spawn_depth": "spawn_depth = spawn_depth + 1",
        "frontier": "iteration_frontier = iteration_frontier + 1",
        "unresolved_obligation": "reason_code = 'continuation_worker_recovery'",
        "goal": "goal_digest = :digest_value",
        "idempotency": "idempotency_key = :text_value",
        "executor_payload": (
            "executor_payload_ciphertext = "
            "(CASE WHEN left(executor_payload_ciphertext, 1) = 'A' THEN 'B' ELSE 'A' END) "
            "|| substr(executor_payload_ciphertext, 2)"
        ),
        "cost_counter": "cost_microunits = cost_microunits + 1",
        "input_counter": "input_tokens = input_tokens + 1",
        "output_counter": "output_tokens = output_tokens + 1",
        "authority_epoch": "authority_epoch = authority_epoch + 1",
        "predecessor_chain": "previous_envelope_digest = :digest_value",
        "contract_payload": (
            "contract_payload = jsonb_set(contract_payload::jsonb, "
            "'{objective_sha256}', to_jsonb(CAST(:digest_value AS text)))::json"
        ),
        "envelope_digest": "envelope_digest = :digest_value",
        "signature": "envelope_signature = :digest_value",
        "signing_key_version": "signing_key_version = signing_key_version + 1",
    }
    with engine.begin() as connection:
        # Disable all row triggers only inside this adversarial proof. The test
        # is specifically proving cryptographic/admission rejection even if the
        # database immutability and FK layer were bypassed by a privileged actor.
        connection.execute(text("ALTER TABLE agent_goal_queue DISABLE TRIGGER ALL"))
        try:
            connection.execute(
                text(
                    f"UPDATE agent_goal_queue SET {assignments[boundary]} " "WHERE id = :queue_id"
                ),
                {
                    "queue_id": queue_id,
                    "text_value": f"tampered-{uuid.uuid4().hex}",
                    "digest_value": "f" * 64,
                },
            )
        finally:
            connection.execute(text("ALTER TABLE agent_goal_queue ENABLE TRIGGER ALL"))


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", _SIGNED_BOUNDARY_TAMPERS)
async def test_every_signed_boundary_tamper_is_refused_before_admission(pg, boundary):
    engine, factory = pg
    suffix = uuid.uuid4().hex[:12]
    contract = _contract(factory, suffix, 3)
    key = f"tamper-{suffix}"
    authority = LocalTestRuntimeObservationEvidenceAuthority()
    first = await _initial(
        contract, key, factory, authority, 3, {"kind": "test", "idempotency_key": key}
    )
    with factory() as db:
        queue_id = db.scalar(
            select(AgentGoalQueueItem.id).where(AgentGoalQueueItem.run_id == first.run_id)
        )
        assert queue_id is not None
    _tamper_signed_boundary(engine, queue_id=str(queue_id), boundary=boundary)

    async def forbidden(_envelope):
        raise AssertionError("tamper reached executor")

    with pytest.raises(GoalStoreRefused):
        await GoalContinuationWorker(
            forbidden, worker_id=f"tamper-{uuid.uuid4().hex}", session_factory=factory
        ).run_once()
    with factory() as db:
        assert (
            db.scalar(
                select(func.count())
                .select_from(AgentGoalEvidence)
                .where(
                    AgentGoalEvidence.run_id == first.run_id,
                    AgentGoalEvidence.evidence_kind == "continuation_admission",
                )
            )
            == 0
        )


def _wait(path, proc, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text().strip():
            return
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise AssertionError(f"worker exited {proc.returncode}\n{out}\n{err}")
        time.sleep(0.1)
    proc.kill()
    raise AssertionError("worker watermark timeout")


@pytest.mark.asyncio
async def test_kill_after_effect_reconciles_in_replacement_process_exactly_once(
    pg, tmp_path, monkeypatch
):
    # A replacement OS process must verify the same independently authoritative
    # envelope; pin the dedicated secret exactly as production configuration does.
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY", "continuation-test-key-" + "9" * 48)
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY_VERSION", "9")
    engine, factory = pg
    suffix = uuid.uuid4().hex[:12]
    contract = _contract(factory, suffix, 3)
    key = f"effect-{suffix}"
    authority = LocalTestRuntimeObservationEvidenceAuthority()
    first = await _initial(
        contract, key, factory, authority, 99, {"kind": "test_effect_v1", "idempotency_key": key}
    )
    assert first.status is GoalVerificationStatus.CONTINUE
    handshake = tmp_path / "effect.txt"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_GATEWAY_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # The replacement worker reads DATABASE_URL directly. Bind both OS
    # processes to the same dedicated migrated database as this fixture;
    # inheriting CI's general youtab_ai DSN would make the crash/restart proof
    # observe a different queue and effect journal.
    env["DATABASE_URL"] = engine.url.render_as_string(hide_password=False)
    crashed = subprocess.Popen(  # noqa: ASYNC220 - deliberately replace the OS process
        [sys.executable, str(_PROCESS_WORKER), "crash", str(handshake)],
        cwd=str(_GATEWAY_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait(handshake, crashed)
    crashed.wait(timeout=10)
    assert crashed.returncode == -signal.SIGKILL
    intent_id, receipt_id = handshake.read_text().splitlines()[:2]
    expired = datetime.now(UTC) - timedelta(seconds=1)
    with factory() as db:
        db.execute(
            update(AgentGoalQueueItem)
            .where(AgentGoalQueueItem.run_id == first.run_id, AgentGoalQueueItem.state == "leased")
            .values(lease_expires_at=expired)
        )
        db.execute(
            update(AgentGoalRun)
            .where(AgentGoalRun.id == first.run_id)
            .values(lease_expires_at=expired)
        )
        db.commit()
    handshake.unlink()
    replacement = subprocess.Popen(  # noqa: ASYNC220 - prove a new OS process resumes
        [sys.executable, str(_PROCESS_WORKER), "resume", str(handshake)],
        cwd=str(_GATEWAY_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait(handshake, replacement)
    replacement.wait(timeout=10)
    assert replacement.returncode == 0 and handshake.read_text().strip() == "resumed"
    with factory() as db:
        run = db.get(AgentGoalRun, first.run_id)
        assert run and run.state == "succeeded" and run.attempts_started == 1
        work = db.scalar(
            select(AgentGoalIterationWork).where(
                AgentGoalIterationWork.run_id == first.run_id,
                AgentGoalIterationWork.iteration_number == 2,
            )
        )
        assert (
            work
            and work.state == "checkpointed"
            and work.effect_intent_id == intent_id
            and work.effect_receipt_id == receipt_id
        )
        assert (
            db.scalar(
                select(func.count())
                .select_from(EffectIntentRow)
                .where(
                    EffectIntentRow.agent_goal_run_id == first.run_id,
                    EffectIntentRow.idempotency_key == work.effect_idempotency_key,
                )
            )
            == 1
        )
        assert (
            db.scalar(
                select(func.count())
                .select_from(EffectReceiptRow)
                .where(
                    EffectReceiptRow.intent_id == intent_id, EffectReceiptRow.outcome == "applied"
                )
            )
            == 1
        )


def test_child_total_policy_is_not_legacy_two_sixty_one():
    s = uuid.uuid4().hex[:12]
    child = _child_goal_contract(
        tenant_id=f"t-{s}",
        user_id=f"u-{s}",
        agent={"id": f"a-{s}"},
        task="long",
        capabilities=("read_rag",),
        tools=(),
        delegation_ttl_seconds=3600,
        max_iterations=240,
        max_elapsed_seconds=3600,
        max_retries=9,
        max_input_tokens=100000,
        max_output_tokens=100000,
        max_cost_microunits=1000000,
        child_run_id=f"r-{s}",
        success_postconditions=(
            BooleanPostcondition(criterion_id="obligation.satisfied", expected=True),
        ),
    )
    assert (
        child.execution_policy.max_iterations,
        child.execution_policy.max_elapsed_seconds,
        child.execution_policy.max_retries,
    ) == (240, 3600, 9)


def test_gateway_startup_owns_the_autonomous_continuation_consumer():
    source = _MAIN.read_text(encoding="utf-8")
    startup = source.split("async def startup_event():", 1)[1].split(
        '@app.on_event("shutdown")', 1
    )[0]
    shutdown = source.split("async def shutdown_event():", 1)[1]
    assert "build_goal_continuation_worker()" in startup
    assert "validate_continuation_signing_config()" in startup
    assert startup.index("validate_continuation_signing_config()") < startup.index(
        "build_goal_continuation_worker()"
    )
    assert startup.index("validate_continuation_signing_config()") < startup.index(
        "asyncio.create_task(process_calls())"
    )
    assert "goal_continuation_worker.run_forever()" in startup
    assert 'name="agent-goal-continuation-worker"' in startup
    assert "goal_worker.stop()" in shutdown
    assert "await asyncio.wait_for(goal_task" in shutdown
