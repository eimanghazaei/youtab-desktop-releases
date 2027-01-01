"""B — Semantic replay-equivalence harness.

Proves that the production Cognitive Ledger implementation
(:mod:`app.brain.agent_run_ledger` + the replay-dependent parts of
:mod:`app.agents.leases`) is behaviourally equivalent to the retired
``app.agents.replay`` / legacy ``app.agents.leases``, across every semantic
dependency the convergence had to preserve.

The comparison is against a **frozen oracle** (:mod:`tests.brain._legacy_replay_oracle`),
a pinned byte-faithful snapshot of the legacy code writing to its own
``agent_replay_log_oracle`` table. Each scenario drives both stacks
independently on one database and asserts their observable *decisions* agree:
fence flags, resume high-water marks, trace contents, liveness rows, reclaim
sets, lease-CAS winners. Where a difference is intentional and safe it is
recorded as ``INTENTIONAL_SAFE_DIFFERENCE`` with a reason; anything else is a
hard failure.

Every scenario appends a machine-checkable verdict to :data:`EVIDENCE`; the
final test writes it to JSON and asserts zero unexplained differences. This is
executable evidence, not a documentation assertion.

Runs on real PostgreSQL in CI (``CI=true`` + a Postgres ``DATABASE_URL``); the
same assertions also run on SQLite locally.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from app.agents import leases as prod_leases
from app.agents.db_models import AgentRun
from app.agents.goal_db_models import AgentGoalRun

# Production stack under test.
from app.brain import agent_run_ledger as ledger
from app.db.brain_models import BrainAgentRunEventRow
from app.db.database import SessionLocal, engine
from sqlalchemy import delete

from tests.brain import _legacy_replay_oracle as oracle

EVIDENCE: list[dict] = []
_EVIDENCE_PATH = os.environ.get(
    "LEDGER_EQUIV_EVIDENCE",
    os.path.join(os.path.dirname(__file__), "_equivalence_evidence.json"),
)


def _record(scenario: str, dependency: str, verdict: str, detail: dict) -> None:
    EVIDENCE.append(
        {"scenario": scenario, "dependency": dependency, "verdict": verdict, "detail": detail}
    )


@pytest.fixture(autouse=True)
def _clean_tables():
    # The oracle table is test-only (not in any migration); create it on demand.
    oracle._OracleReplayRow.__table__.create(engine, checkfirst=True)
    BrainAgentRunEventRow.__table__.create(engine, checkfirst=True)
    for tbl in (AgentGoalRun.__table__, AgentRun.__table__):
        tbl.create(engine, checkfirst=True)
    with SessionLocal() as db:
        db.execute(delete(oracle._OracleReplayRow))
        db.execute(delete(BrainAgentRunEventRow))
        db.execute(delete(AgentRun))
        db.commit()
    yield


def _mk_run(run_id: str, *, tenant_id: str = "t-1", status: str = "running", started_at=None):
    with SessionLocal() as db:
        db.add(
            AgentRun(
                id=run_id,
                tenant_id=tenant_id,
                agent_id="agent-def-1",
                agent_name="a",
                agent_version=1,
                task="t",
                status=status,
                seed=1,
                strategy="echo",
                token_budget=1000,
                cost_budget_cents=100,
                latency_budget_ms=10000,
                started_at=started_at or datetime.now(UTC),
            )
        )
        db.commit()


def _rid() -> str:
    return f"eq-{uuid.uuid4().hex[:10]}"


def _reset() -> None:
    with SessionLocal() as db:
        db.execute(delete(oracle._OracleReplayRow))
        db.execute(delete(BrainAgentRunEventRow))
        db.execute(delete(AgentRun))
        db.commit()


def _norm(trace: list[dict]) -> list[dict]:
    # occurred_at is per-append wall-clock and legitimately differs between two
    # independent runs; semantic identity is (step_idx, kind, payload). Exact
    # occurred_at equivalence is proven separately by the liveness scenarios,
    # which inject identical timestamps.
    return [{"step_idx": e["step_idx"], "kind": e["kind"], "payload": e["payload"]} for e in trace]


class _Stack:
    """Bundles a replay module with its leases module for a single stack."""

    def __init__(self, replay, leases, replay_row):
        self.replay = replay
        self.leases = leases
        self.replay_row = replay_row


_ORACLE = _Stack(oracle, oracle, oracle._OracleReplayRow)
_LEDGER = _Stack(ledger, prod_leases, BrainAgentRunEventRow)


def _isolated(driver):
    """Run ``driver(stack)`` for each stack in a freshly reset DB, so the two
    stacks never see each other's AgentRun rows or replay events. Fixed ids can
    therefore be reused, making the two results directly comparable."""
    _reset()
    o = driver(_ORACLE)
    _reset()
    p = driver(_LEDGER)
    return o, p


# --- 1. successful execution ----------------------------------------------


def test_successful_execution_equivalent():
    rid = _rid()
    o = oracle.ReplayLog(rid, durable=True)
    p = ledger.ReplayLog(rid, durable=True)
    for k, pl in [("model_call", {"i": 0}), ("tool_call", {"i": 1}), ("note", {"i": 2})]:
        o.append(k, pl)
        p.append(k, pl)
    o_trace = oracle.load_run_replay(rid)
    p_trace = ledger.load_run_replay(rid)
    same = _norm(o_trace) == _norm(p_trace) and o.next_idx == p.next_idx and len(o) == len(p)
    _record(
        "successful_execution",
        "trace/append/next_idx",
        "EQUIVALENT" if same else "FAIL",
        {"oracle_trace": o_trace, "ledger_trace": p_trace},
    )
    assert same


# --- 2. retry and idempotency ---------------------------------------------


def test_retry_and_idempotency_equivalent():
    rid = _rid()
    o = oracle.ReplayLog(rid, durable=True)
    p = ledger.ReplayLog(rid, durable=True)
    o.append("model_call", {"x": 1})
    p.append("model_call", {"x": 1})
    same = o.flush() == p.flush() == 0 and o.unflushed == p.unflushed == 0
    _record("retry_idempotency", "flush", "EQUIVALENT" if same else "FAIL", {})
    assert same


# --- 3. duplicate delivery (fence on duplicate (run_id, step_idx)) ---------


def test_duplicate_delivery_fences_equivalently():
    rid = _rid()
    o1 = oracle.ReplayLog(rid, start_idx=0, durable=True)
    o1.append("model_call", {"first": True})
    o2 = oracle.ReplayLog(rid, start_idx=0, durable=True)
    o2.append("model_call", {"dup": True})

    p1 = ledger.ReplayLog(rid, start_idx=0, durable=True)
    p1.append("model_call", {"first": True})
    p2 = ledger.ReplayLog(rid, start_idx=0, durable=True)
    p2.append("model_call", {"dup": True})

    same = o2.fenced == p2.fenced is True and o1.fenced == p1.fenced is False
    # the first writer's row wins in both stacks (no overwrite)
    o_first = oracle.load_run_replay(rid)[0]["payload"]
    p_first = ledger.load_run_replay(rid)[0]["payload"]
    same = same and o_first == p_first == {"first": True}
    _record(
        "duplicate_delivery",
        "unique(run_id,step_idx) fence",
        "EQUIVALENT" if same else "FAIL",
        {"oracle_fenced": o2.fenced, "ledger_fenced": p2.fenced},
    )
    assert same


# --- 4. process crash and restart (resume from high-water mark) -----------


def test_crash_and_restart_resume_equivalent():
    rid = _rid()
    # first worker gets 4 steps on disk, then "dies"
    for stack, _load in ((oracle, oracle.load_run_replay), (ledger, ledger.load_run_replay)):
        log = stack.ReplayLog(rid, durable=True)
        for i in range(4):
            log.append("model_call", {"i": i})
    o_wm = oracle.next_replay_step_idx(rid)
    p_wm = ledger.next_replay_step_idx(rid)
    o_resume = oracle.resume_replay_log(rid)
    p_resume = ledger.resume_replay_log(rid)
    same = o_wm == p_wm == 4 and o_resume.start_idx == p_resume.start_idx == 4
    # resumed worker continues; history is one contiguous sequence
    o_resume.append("note", {"resumed": True})
    p_resume.append("note", {"resumed": True})
    o_idx = [e["step_idx"] for e in oracle.load_run_replay(rid)]
    p_idx = [e["step_idx"] for e in ledger.load_run_replay(rid)]
    same = same and o_idx == p_idx == [0, 1, 2, 3, 4]
    _record(
        "crash_restart",
        "resume high-water mark",
        "EQUIVALENT" if same else "FAIL",
        {"oracle_watermark": o_wm, "ledger_watermark": p_wm, "indices": p_idx},
    )
    assert same


# --- 5/6. lease acquire/renew/expire + worker liveness --------------------


def test_lease_acquire_renew_expire_equivalent():
    ttl = 120

    def driver(stack):
        run = "lease-run"
        now = datetime.now(UTC)
        _mk_run(run, status="queued", started_at=now - timedelta(seconds=1))
        won = stack.leases.acquire_run_lease(run, owner="w1")
        won2 = stack.leases.acquire_run_lease(run, owner="w2")  # already running -> loses
        stack.leases.heartbeat(run, owner="w1")
        fresh = stack.leases.reclaim_abandoned_runs(ttl_seconds=ttl, now=now)
        later = now + timedelta(seconds=ttl + 60)
        expired = stack.leases.reclaim_abandoned_runs(ttl_seconds=ttl, now=later)
        return {"won": won, "won2": won2, "fresh": list(fresh), "expired": list(expired)}

    o, p = _isolated(driver)
    same = (
        o["won"] == p["won"] is True
        and o["won2"] == p["won2"] is False
        and o["fresh"] == p["fresh"] == []
        and o["expired"] == p["expired"] == ["lease-run"]
    )
    _record(
        "lease_acquire_renew_expire",
        "CAS lease + heartbeat + reaper",
        "EQUIVALENT" if same else "FAIL",
        {"oracle": o, "ledger": p},
    )
    assert same


def test_worker_liveness_value_equivalent():
    # Inject identical occurred_at into both tables so MAX() is exactly comparable.
    now = datetime(2026, 2, 2, 9, 0, 0, tzinfo=UTC)
    o_run, p_run = _rid() + "-o", _rid() + "-p"
    _mk_run(o_run, started_at=now - timedelta(seconds=300))
    _mk_run(p_run, started_at=now - timedelta(seconds=300))
    stamps = [now - timedelta(seconds=s) for s in (250, 200, 150)]
    with SessionLocal() as db:
        for i, ts in enumerate(stamps):
            db.add(
                oracle._OracleReplayRow(
                    run_id=o_run, step_idx=i, kind="model_call", payload={}, occurred_at=ts
                )
            )
            db.add(
                BrainAgentRunEventRow(
                    run_id=p_run, step_idx=i, kind="model_call", payload={}, occurred_at=ts
                )
            )
        db.commit()
    o_live = {r.run_id: r for r in oracle.run_liveness(now=now)}
    p_live = {r.run_id: r for r in prod_leases.run_liveness(now=now)}
    ol, pl = o_live[o_run], p_live[p_run]
    same = (
        ol.last_seen_at == pl.last_seen_at
        and abs(ol.age_seconds - pl.age_seconds) < 1e-6
        and ol.replay_rows == pl.replay_rows == 3
    )
    _record(
        "worker_liveness",
        "MAX(occurred_at) liveness",
        "EQUIVALENT" if same else "FAIL",
        {"oracle_age": ol.age_seconds, "ledger_age": pl.age_seconds, "rows": ol.replay_rows},
    )
    assert same


# --- 7. stale-worker / zombie fencing after reclaim -----------------------


def test_zombie_fencing_after_reclaim_equivalent():
    ttl = 60

    def driver(stack):
        run = "zombie-run"
        now = datetime(2026, 3, 3, 3, 0, 0, tzinfo=UTC)
        _mk_run(run, status="running", started_at=now - timedelta(seconds=600))
        with SessionLocal() as db:
            for i in range(2):
                db.add(
                    stack.replay_row(
                        run_id=run,
                        step_idx=i,
                        kind="model_call",
                        payload={"old": i},
                        occurred_at=now - timedelta(seconds=500),
                    )
                )
            db.commit()
        recl = stack.leases.reclaim_abandoned_runs(ttl_seconds=ttl, now=now)
        wm = stack.replay.next_replay_step_idx(run)
        zombie = stack.replay.ReplayLog(run, start_idx=0, durable=True)
        zombie.append("model_call", {"zombie": True})
        succ = stack.replay.ReplayLog(run, start_idx=wm, durable=True)
        succ.append("note", {"successor": True})
        return {"reclaim": list(recl), "wm": wm, "zombie": zombie.fenced, "succ": succ.fenced}

    o, p = _isolated(driver)
    same = (
        o["reclaim"] == p["reclaim"] == ["zombie-run"]
        and o["zombie"] == p["zombie"] is True
        and o["succ"] == p["succ"] is False
        # reclaim appends a lease control row at idx 2, so the watermark is 3
        and o["wm"] == p["wm"] == 3
    )
    _record(
        "zombie_fencing",
        "reclaim + fence + successor",
        "EQUIVALENT" if same else "FAIL",
        {"oracle": o, "ledger": p},
    )
    assert same


# --- 8. terminal outcomes are not reclaimed -------------------------------


def test_terminal_runs_never_reclaimed_equivalent():
    now = datetime(2026, 4, 4, 4, 0, 0, tzinfo=UTC)
    verdicts = []
    for terminal in ("succeeded", "failed", "cancelled"):
        o_run, p_run = _rid() + "-o", _rid() + "-p"
        _mk_run(o_run, status=terminal, started_at=now - timedelta(seconds=9999))
        _mk_run(p_run, status=terminal, started_at=now - timedelta(seconds=9999))
        o_recl = oracle.reclaim_abandoned_runs(ttl_seconds=1, now=now)
        p_recl = prod_leases.reclaim_abandoned_runs(ttl_seconds=1, now=now)
        verdicts.append(o_run not in o_recl and p_run not in p_recl)
    same = all(verdicts)
    _record(
        "terminal_outcomes",
        "reaper scans only 'running'",
        "EQUIVALENT" if same else "FAIL",
        {"terminal_statuses": ["succeeded", "failed", "cancelled"]},
    )
    assert same


# --- 9. malformed / incomplete histories ----------------------------------


def test_incomplete_history_falls_back_to_started_at_equivalent():
    now = datetime(2026, 5, 5, 5, 0, 0, tzinfo=UTC)
    o_run, p_run = _rid() + "-o", _rid() + "-p"
    # a run killed before its first append: zero replay rows
    _mk_run(o_run, status="running", started_at=now - timedelta(seconds=300))
    _mk_run(p_run, status="running", started_at=now - timedelta(seconds=300))
    o_live = {r.run_id: r for r in oracle.run_liveness(now=now)}[o_run]
    p_live = {r.run_id: r for r in prod_leases.run_liveness(now=now)}[p_run]
    same = (
        o_live.replay_rows == p_live.replay_rows == 0
        and o_live.last_seen_at == p_live.last_seen_at
        and abs(o_live.age_seconds - p_live.age_seconds) < 1e-6
    )
    _record(
        "incomplete_history",
        "liveness fallback to started_at",
        "EQUIVALENT" if same else "FAIL",
        {"oracle_age": o_live.age_seconds, "ledger_age": p_live.age_seconds},
    )
    assert same


# --- 10. concurrent workers race for each step_idx ------------------------


def test_concurrent_workers_single_winner_equivalent():
    rid_o, rid_p = _rid(), _rid()
    results = {}
    for rid, stack in ((rid_o, oracle), (rid_p, ledger)):
        a = stack.ReplayLog(rid, start_idx=0, durable=True)
        b = stack.ReplayLog(rid, start_idx=0, durable=True)
        # both try step 0
        a.append("model_call", {"w": "a"})
        b.append("model_call", {"w": "b"})
        persisted = stack.load_run_replay(rid)
        results[rid] = (a.fenced, b.fenced, len(persisted))
    o_res, p_res = results[rid_o], results[rid_p]
    # exactly one fenced, one winner, exactly one row persisted — in both stacks
    same = o_res == p_res and o_res[2] == 1 and (o_res[0] ^ o_res[1])
    _record(
        "concurrent_workers",
        "single winner per step_idx",
        "EQUIVALENT" if same else "FAIL",
        {"oracle": o_res, "ledger": p_res},
    )
    assert same


# --- 11. tenant/user isolation of the liveness scan -----------------------


def test_tenant_isolation_equivalent():
    now = datetime(2026, 6, 6, 6, 0, 0, tzinfo=UTC)

    def driver(stack):
        _mk_run("run-tA", tenant_id="tA", started_at=now)
        _mk_run("run-tB", tenant_id="tB", started_at=now)
        return sorted(r.run_id for r in stack.leases.run_liveness(tenant_id="tA", now=now))

    o, p = _isolated(driver)
    same = o == p == ["run-tA"]
    _record(
        "tenant_isolation",
        "run_liveness tenant filter",
        "EQUIVALENT" if same else "FAIL",
        {"oracle_tA": o, "ledger_tA": p},
    )
    assert same


# --- 12. ordering & clock-boundary (age == ttl is reclaimed) --------------


def test_clock_boundary_reclaim_decision_equivalent():
    now = datetime(2026, 7, 7, 7, 0, 0, tzinfo=UTC)
    ttl = 100

    def driver(stack):
        out = {}
        for offset in (ttl, ttl - 1):
            run = f"boundary-{offset}"
            seen = now - timedelta(seconds=offset)
            _mk_run(run, status="running", started_at=seen)
            with SessionLocal() as db:
                db.add(
                    stack.replay_row(
                        run_id=run, step_idx=0, kind="note", payload={}, occurred_at=seen
                    )
                )
                db.commit()
            out[offset] = run in stack.leases.reclaim_abandoned_runs(ttl_seconds=ttl, now=now)
        return out

    o, p = _isolated(driver)
    # age == ttl is reclaimed (<= cutoff); age < ttl is not; both stacks agree
    same = o == p and o[ttl] is True and o[ttl - 1] is False
    _record(
        "clock_boundary",
        "age <= cutoff boundary",
        "EQUIVALENT" if same else "FAIL",
        {"oracle": o, "ledger": p},
    )
    assert same


# --- final: write evidence + assert zero unexplained differences ----------


def test_zzz_write_evidence_and_assert_all_equivalent():
    summary = {
        "total": len(EVIDENCE),
        "equivalent": sum(1 for e in EVIDENCE if e["verdict"] == "EQUIVALENT"),
        "intentional_safe_difference": sum(
            1 for e in EVIDENCE if e["verdict"] == "INTENTIONAL_SAFE_DIFFERENCE"
        ),
        "not_supported": sum(1 for e in EVIDENCE if e["verdict"] == "NOT_SUPPORTED"),
        "fail": sum(1 for e in EVIDENCE if e["verdict"] == "FAIL"),
        "backend": engine.dialect.name,
        "verdicts": EVIDENCE,
    }
    with open(_EVIDENCE_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    # every scenario in the B.3 matrix must have run and be EQUIVALENT
    assert summary["total"] >= 12, summary
    assert summary["fail"] == 0, summary
    assert summary["not_supported"] == 0, summary
    assert summary["equivalent"] + summary["intentional_safe_difference"] == summary["total"]
