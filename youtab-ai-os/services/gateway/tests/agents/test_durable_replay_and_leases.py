"""Lease, heartbeat and reaper against real PostgreSQL.

The mechanics the kill-and-resume proof depends on, tested directly against
the database that has to provide them — the compare-and-swap that decides
which of two workers owns a run, the aggregate that distinguishes an
abandoned run from a slow one, and the unique index that keeps a zombie from
overwriting its successor. Mocks cannot establish any of these: a fake
session cannot tell you what ``UPDATE ... WHERE status = 'queued'`` does when
two transactions race for the same row.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from app.agents.db_models import AgentRun
from app.agents.leases import (
    LEASE_TTL_SECONDS,
    acquire_run_lease,
    find_abandoned_runs,
    heartbeat,
    reclaim_abandoned_runs,
    run_liveness,
    worker_identity,
)
from app.brain.agent_run_ledger import (
    CONTROL_REPLAY_KINDS,
    ReplayLog,
    load_run_replay,
    next_replay_step_idx,
    resume_replay_log,
)
from app.db.brain_models import BrainAgentRunEventRow
from app.db.database import SessionLocal, engine

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="CI runs the agent-run lease proofs on PostgreSQL",
)


@pytest.fixture()
def tenant(request) -> str:
    tenant_id = f"org-lease-{uuid.uuid4().hex[:10]}"

    def _cleanup() -> None:
        with SessionLocal() as db:
            ids = [r.id for r in db.query(AgentRun.id).filter(AgentRun.tenant_id == tenant_id)]
            if ids:
                db.execute(
                    sa.delete(BrainAgentRunEventRow).where(BrainAgentRunEventRow.run_id.in_(ids))
                )
            db.execute(sa.delete(AgentRun).where(AgentRun.tenant_id == tenant_id))
            db.commit()

    request.addfinalizer(_cleanup)
    return tenant_id


def _make_run(
    tenant_id: str,
    *,
    status: str = "running",
    started_at: datetime | None = None,
) -> str:
    run_id = str(uuid.uuid4())
    with SessionLocal() as db:
        db.add(
            AgentRun(
                id=run_id,
                tenant_id=tenant_id,
                agent_id="agentdef-lease",
                agent_name="lease-probe",
                agent_version=1,
                user_id="u-lease",
                task="hold a lease",
                status=status,
                seed=4242,
                strategy="echo",
                token_budget=8000,
                cost_budget_cents=100,
                latency_budget_ms=60_000,
                started_at=started_at or datetime.now(UTC),
            )
        )
        db.commit()
    return run_id


def _status(run_id: str) -> str:
    with SessionLocal() as db:
        return db.get(AgentRun, run_id).status


def _backdated_row(run_id: str, *, step_idx: int, seconds_ago: int) -> None:
    """Work the run did before its worker died, timestamped when it happened.

    ``ReplayLog.append`` stamps ``now``, which is right in production and
    useless here: a row written this instant makes the run look alive. These
    tests need progress that is genuinely old.
    """
    with SessionLocal() as db:
        db.add(
            BrainAgentRunEventRow(
                run_id=run_id,
                step_idx=step_idx,
                kind="note",
                payload={"event": "work_done_before_death"},
                occurred_at=datetime.now(UTC) - timedelta(seconds=seconds_ago),
            )
        )
        db.commit()


# ---------------------------------------------------------------------------
# Write-through, against the real table.
# ---------------------------------------------------------------------------


def test_an_appended_entry_is_visible_to_a_different_session(tenant) -> None:
    run_id = _make_run(tenant)
    log = ReplayLog(run_id=run_id, durable=True)
    log.append("model_call", {"tokens": 11})
    assert log.unflushed == 0

    # A different session entirely: the row is committed, not merely pending
    # in the writer's transaction.
    with SessionLocal() as db:
        rows = db.query(BrainAgentRunEventRow).filter(BrainAgentRunEventRow.run_id == run_id).all()
    assert [r.kind for r in rows] == ["model_call"]
    assert rows[0].payload == {"tokens": 11}


def test_next_step_idx_tracks_the_high_water_mark(tenant) -> None:
    run_id = _make_run(tenant)
    assert next_replay_step_idx(run_id) == 0
    log = ReplayLog(run_id=run_id, durable=True)
    for i in range(4):
        log.append("note", {"i": i})
    assert next_replay_step_idx(run_id) == 4
    assert resume_replay_log(run_id).start_idx == 4


def test_control_rows_are_hidden_from_the_trace_by_default(tenant) -> None:
    """Liveness bookkeeping must not appear in a trace an eval diffs."""
    run_id = _make_run(tenant)
    log = ReplayLog(run_id=run_id, durable=True)
    log.append("note", {"event": "real_work"})
    assert heartbeat(run_id, owner="w1", replay=log)
    log.append("model_call", {"tokens": 3})

    trace = load_run_replay(run_id)
    assert [e["kind"] for e in trace] == ["note", "model_call"]
    assert not (CONTROL_REPLAY_KINDS & {e["kind"] for e in trace})

    everything = load_run_replay(run_id, include_control=True)
    assert [e["kind"] for e in everything] == ["note", "heartbeat", "model_call"]


# ---------------------------------------------------------------------------
# Lease — the compare-and-swap.
# ---------------------------------------------------------------------------


def test_the_lease_is_won_by_exactly_one_caller(tenant) -> None:
    run_id = _make_run(tenant, status="queued")
    owners = [worker_identity() for _ in range(5)]
    results = [acquire_run_lease(run_id, owner=o) for o in owners]
    assert results.count(True) == 1
    assert _status(run_id) == "running"


def test_a_running_run_cannot_be_leased_out_from_under_its_worker(tenant) -> None:
    run_id = _make_run(tenant, status="running")
    assert acquire_run_lease(run_id, owner="thief") is False
    assert _status(run_id) == "running"


def test_a_finished_run_is_not_leasable(tenant) -> None:
    for status in ("completed", "failed", "cancelled", "kill_switched"):
        run_id = _make_run(tenant, status=status)
        assert acquire_run_lease(run_id, owner="w") is False, status
        assert _status(run_id) == status


def test_acquiring_a_lease_records_who_took_it(tenant) -> None:
    run_id = _make_run(tenant, status="queued")
    assert acquire_run_lease(run_id, owner="worker-7")
    control = [e for e in load_run_replay(run_id, include_control=True) if e["kind"] == "lease"]
    assert [e["payload"]["event"] for e in control] == ["lease_acquired"]
    assert control[0]["payload"]["owner"] == "worker-7"


# ---------------------------------------------------------------------------
# Liveness and the reaper.
# ---------------------------------------------------------------------------


def test_a_run_killed_before_its_first_append_is_still_detectable(tenant) -> None:
    """No replay rows at all must not mean invisible.

    ``last_seen_at`` falls back to ``started_at``. A run killed a
    microsecond after its row was written is as abandoned as one killed an
    hour in, and the reaper has to see both.
    """
    long_ago = datetime.now(UTC) - timedelta(hours=3)
    run_id = _make_run(tenant, status="running", started_at=long_ago)

    live = {entry.run_id: entry for entry in run_liveness(tenant_id=tenant)}
    assert run_id in live
    assert live[run_id].replay_rows == 0
    assert live[run_id].age_seconds > 3600

    assert run_id in {e.run_id for e in find_abandoned_runs(ttl_seconds=60, tenant_id=tenant)}
    assert run_id in reclaim_abandoned_runs(ttl_seconds=60, tenant_id=tenant)
    assert _status(run_id) == "queued"


def test_a_fresh_run_is_left_alone(tenant) -> None:
    run_id = _make_run(tenant, status="running")
    ReplayLog(run_id=run_id, durable=True).append("note", {"event": "just now"})
    assert run_id not in {e.run_id for e in find_abandoned_runs(tenant_id=tenant)}
    assert run_id not in reclaim_abandoned_runs(tenant_id=tenant)
    assert _status(run_id) == "running"


def test_the_ttl_bounds_silence_and_not_work(tenant) -> None:
    """A run older than the TTL that keeps reporting in is never reclaimed.

    This is the load-bearing property for "no new ceiling": the lease TTL
    cannot refuse or cut short a run that is making progress, however long
    that takes. Only silence is bounded.
    """
    started = datetime.now(UTC) - timedelta(seconds=LEASE_TTL_SECONDS * 20)
    run_id = _make_run(tenant, status="running", started_at=started)

    # Silent: reclaimed.
    assert run_id in {e.run_id for e in find_abandoned_runs(tenant_id=tenant)}

    # Speaking up: not reclaimed, despite being 20 TTLs old.
    assert heartbeat(run_id, owner="patient-worker")
    assert run_id not in {e.run_id for e in find_abandoned_runs(tenant_id=tenant)}
    assert reclaim_abandoned_runs(tenant_id=tenant) == []
    assert _status(run_id) == "running"


def test_reclaiming_never_marks_a_run_failed_and_keeps_its_work(tenant) -> None:
    long_ago = datetime.now(UTC) - timedelta(hours=1)
    run_id = _make_run(tenant, status="running", started_at=long_ago)
    _backdated_row(run_id, step_idx=0, seconds_ago=3000)
    before = load_run_replay(run_id)
    assert len(before) == 1

    assert run_id in reclaim_abandoned_runs(ttl_seconds=1, tenant_id=tenant)

    with SessionLocal() as db:
        row = db.get(AgentRun, run_id)
        assert row.status == "queued", "reclaim resumes; it does not refuse"
        assert row.error_kind is None
        assert row.finished_at is None
        assert row.seed == 4242
        assert row.task == "hold a lease"
    assert load_run_replay(run_id) == before, "the run's work is untouched"


def test_two_reapers_cannot_both_reclaim_the_same_run(tenant) -> None:
    long_ago = datetime.now(UTC) - timedelta(hours=1)
    run_id = _make_run(tenant, status="running", started_at=long_ago)

    first = reclaim_abandoned_runs(ttl_seconds=1, tenant_id=tenant)
    second = reclaim_abandoned_runs(ttl_seconds=1, tenant_id=tenant)
    assert run_id in first
    assert run_id not in second, "the second reaper must find it already queued"
    assert _status(run_id) == "queued"


def test_the_reclaim_is_recorded_with_how_long_the_run_was_silent(tenant) -> None:
    long_ago = datetime.now(UTC) - timedelta(minutes=45)
    run_id = _make_run(tenant, status="running", started_at=long_ago)
    assert run_id in reclaim_abandoned_runs(ttl_seconds=1, tenant_id=tenant)

    control = [
        e["payload"] for e in load_run_replay(run_id, include_control=True) if e["kind"] == "lease"
    ]
    assert len(control) == 1
    assert control[0]["event"] == "lease_reclaimed"
    assert control[0]["reason"] == "heartbeat_expired"
    assert control[0]["reclaimed_to"] == "queued"
    assert control[0]["silent_for_seconds"] > 2400


def test_a_heartbeat_from_a_fenced_worker_reports_failure(tenant) -> None:
    """A zombie's heartbeat must not read as success.

    Its step_idx is already taken by the worker that replaced it, so the
    insert loses and ``heartbeat`` returns False — the zombie can tell it has
    been superseded instead of going on believing it owns the run.
    """
    run_id = _make_run(tenant)
    watermark = next_replay_step_idx(run_id)

    successor = ReplayLog(run_id=run_id, start_idx=watermark, durable=True)
    successor.append("note", {"event": "successor"})

    zombie = ReplayLog(run_id=run_id, start_idx=watermark, durable=True)
    assert heartbeat(run_id, owner="zombie", replay=zombie) is False
    assert zombie.fenced is True
