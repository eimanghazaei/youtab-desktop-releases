"""Cognitive Ledger — corrections as new immutable events (SQLite twin).

Proves the directive's required behaviours: original rows stay byte-identical,
corrections are append-only, cross-scope/invalid-target corrections are refused,
lineage and effective/original projections are deterministic, conflicts stay
visible, and crash/retry is idempotent.
"""

from __future__ import annotations

import pytest
from app.brain.contracts import BrainOutcome, BrainRequest, BrainResult, Principal
from app.brain.journal import STEP_CONTEXT_ASSEMBLED, STEP_ENGINE_SELECTED, BrainJournal
from app.brain.ledger_corrections import (
    CorrectionRefusedError,
    correction_conflicts,
    correction_lineage,
    effective_view,
    original_view,
    record_correction,
)
from app.db.brain_models import BrainRun, BrainTraceCorrectionRow, BrainTraceEventRow
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def factory():
    engine = create_engine(
        "sqlite://",
        future=True,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    BrainRun.__table__.create(engine)
    BrainTraceEventRow.__table__.create(engine)
    BrainTraceCorrectionRow.__table__.create(engine)
    return sessionmaker(bind=engine, future=True)


def _run(factory, run_id, *, tenant="t1", user="u1", extra=1):
    j = BrainJournal(run_id, session_factory=factory)
    j.open_run(
        BrainRequest(
            request_id="r1",
            principal=Principal(tenant_id=tenant, user_id=user, surface="chat"),
            utterance="hi",
            thread_id="th1",
        ),
        identity_revision=1,
    )
    j.append(STEP_CONTEXT_ASSEMBLED, {"n": 1})
    for k in range(extra):
        j.append(STEP_ENGINE_SELECTED, {"k": k})
    j.close_run(BrainResult(brain_run_id=run_id, outcome=BrainOutcome.COMPLETED, content="ok"))
    return j


def _hash_at(factory, run_id, step_index):
    with factory() as db:
        return db.execute(
            text(
                "SELECT event_hash FROM brain_trace_event "
                "WHERE brain_run_id=:r AND step_index=:i"
            ),
            {"r": run_id, "i": step_index},
        ).scalar()


def _correct(factory, run_id, idx, *, tenant="t1", user="u1", detail=None, cid=None, reason="fix"):
    return record_correction(
        brain_run_id=run_id,
        target_step_index=idx,
        target_event_hash=_hash_at(factory, run_id, idx),
        corrected_detail=detail or {"corrected": True},
        reason=reason,
        correcting_tenant_id=tenant,
        correcting_user_id=user,
        authority_decision_id="auth-1",
        correction_id=cid,
        session_factory=factory,
    )


# -- original preserved -----------------------------------------------------


def test_original_event_row_is_byte_identical_after_correction(factory):
    _run(factory, "run-a", extra=1)
    with factory() as db:
        before = db.execute(
            text(
                "SELECT step, detail, event_hash FROM brain_trace_event "
                "WHERE brain_run_id='run-a' AND step_index=1"
            )
        ).one()
    _correct(factory, "run-a", 1, detail={"new": 1})
    with factory() as db:
        after = db.execute(
            text(
                "SELECT step, detail, event_hash FROM brain_trace_event "
                "WHERE brain_run_id='run-a' AND step_index=1"
            )
        ).one()
    assert before == after  # the original event is untouched


def test_original_and_effective_views_differ(factory):
    _run(factory, "run-v", extra=1)
    _correct(factory, "run-v", 1, detail={"was": "corrected"})
    orig = original_view("run-v", session_factory=factory)
    eff = effective_view("run-v", session_factory=factory)
    assert orig.steps[1] == eff[1]["step"]  # same step name
    # original projection carries no corrected detail; effective does
    assert eff[1]["corrected"] is True
    assert eff[1]["detail"] == {"was": "corrected"}
    # index 0 (run_opened) was not corrected
    assert eff[0]["corrected"] is False


# -- append-only ------------------------------------------------------------


def test_corrections_are_append_only(factory):
    _run(factory, "run-imm", extra=1)
    _correct(factory, "run-imm", 1)
    with factory() as db, pytest.raises(Exception):  # noqa: B017 — trigger refusal
        db.execute(
            text("UPDATE brain_trace_correction SET reason='x' WHERE brain_run_id='run-imm'")
        )
        db.commit()


# -- scope fail-closed ------------------------------------------------------


def test_cross_tenant_correction_refused(factory):
    _run(factory, "run-ct", tenant="t1", user="u1", extra=1)
    with pytest.raises(Exception):  # noqa: B017 — DB scope guard fires
        _correct(factory, "run-ct", 1, tenant="t2", user="u1")


def test_cross_user_correction_refused(factory):
    _run(factory, "run-cu", tenant="t1", user="u1", extra=1)
    with pytest.raises(Exception):  # noqa: B017
        _correct(factory, "run-cu", 1, tenant="t1", user="u2")


# -- invalid target ---------------------------------------------------------


def test_invalid_target_hash_refused(factory):
    _run(factory, "run-th", extra=1)
    with pytest.raises(CorrectionRefusedError) as ei:
        record_correction(
            brain_run_id="run-th",
            target_step_index=1,
            target_event_hash="deadbeef" * 8,  # wrong
            corrected_detail={"x": 1},
            reason="fix",
            correcting_tenant_id="t1",
            correcting_user_id="u1",
            authority_decision_id="auth-1",
            session_factory=factory,
        )
    assert ei.value.reason == "target_hash_mismatch"


def test_unknown_target_refused(factory):
    _run(factory, "run-uk", extra=1)
    with pytest.raises(CorrectionRefusedError) as ei:
        record_correction(
            brain_run_id="run-uk",
            target_step_index=99,
            target_event_hash="x" * 64,
            corrected_detail={"x": 1},
            reason="fix",
            correcting_tenant_id="t1",
            correcting_user_id="u1",
            authority_decision_id="auth-1",
            session_factory=factory,
        )
    assert ei.value.reason == "unknown_target"


def test_empty_reason_and_missing_authority_refused(factory):
    _run(factory, "run-req", extra=1)
    h = _hash_at(factory, "run-req", 1)
    with pytest.raises(CorrectionRefusedError):
        record_correction(
            brain_run_id="run-req",
            target_step_index=1,
            target_event_hash=h,
            corrected_detail={},
            reason="  ",
            correcting_tenant_id="t1",
            correcting_user_id="u1",
            authority_decision_id="a",
            session_factory=factory,
        )
    with pytest.raises(CorrectionRefusedError):
        record_correction(
            brain_run_id="run-req",
            target_step_index=1,
            target_event_hash=h,
            corrected_detail={},
            reason="ok",
            correcting_tenant_id="t1",
            correcting_user_id="u1",
            authority_decision_id="",
            session_factory=factory,
        )


# -- idempotency ------------------------------------------------------------


def test_same_correction_id_is_idempotent(factory):
    _run(factory, "run-idem", extra=1)
    r1 = _correct(factory, "run-idem", 1, cid="fixed-id", detail={"v": 1})
    r2 = _correct(factory, "run-idem", 1, cid="fixed-id", detail={"v": 1})
    assert r1.idempotent is False
    assert r2.idempotent is True
    assert r2.correction_hash == r1.correction_hash
    # exactly one row exists
    with factory() as db:
        n = db.execute(
            text("SELECT COUNT(*) FROM brain_trace_correction WHERE correction_id='fixed-id'")
        ).scalar()
    assert n == 1


def test_default_correction_id_is_deterministic_for_same_input(factory):
    _run(factory, "run-det", extra=1)
    r1 = _correct(factory, "run-det", 1, detail={"v": 9})
    r2 = _correct(factory, "run-det", 1, detail={"v": 9})  # same content → same id
    assert r2.idempotent is True
    assert r2.correction_id == r1.correction_id


# -- conflicts / supersession ----------------------------------------------


def test_multiple_corrections_supersede_deterministically_and_stay_visible(factory):
    _run(factory, "run-sup", extra=1)
    _correct(factory, "run-sup", 1, cid="c1", detail={"v": 1})
    _correct(factory, "run-sup", 1, cid="c2", detail={"v": 2})
    _correct(factory, "run-sup", 1, cid="c3", detail={"v": 3})
    # latest wins in the effective view
    eff = effective_view("run-sup", session_factory=factory)
    assert eff[1]["detail"] == {"v": 3}
    # full chain stays visible
    lineage = correction_lineage("run-sup", session_factory=factory)
    seqs = [r.correction_seq for r in lineage if r.target_step_index == 1]
    assert seqs == [0, 1, 2]  # deterministic ordering
    conflicts = correction_conflicts("run-sup", session_factory=factory)
    assert 1 in conflicts and len(conflicts[1]) == 3


def test_lineage_is_deterministically_ordered_across_targets(factory):
    _run(factory, "run-ord", extra=2)  # events at index 1 and 2
    _correct(factory, "run-ord", 2, cid="b", detail={"t": 2})
    _correct(factory, "run-ord", 1, cid="a", detail={"t": 1})
    lineage = correction_lineage("run-ord", session_factory=factory)
    assert [(r.target_step_index, r.correction_seq) for r in lineage] == [(1, 0), (2, 0)]


def test_effective_view_is_deterministic_across_reads(factory):
    _run(factory, "run-stable", extra=1)
    _correct(factory, "run-stable", 1, detail={"v": 7})
    a = effective_view("run-stable", session_factory=factory)
    b = effective_view("run-stable", session_factory=factory)
    assert a == b
