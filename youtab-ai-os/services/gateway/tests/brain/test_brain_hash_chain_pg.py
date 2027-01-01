"""Cognitive Ledger hash chain — proven on real PostgreSQL.

The SQLite twin (``test_brain_hash_chain.py``) locks in the algorithm and the
adversarial matrix. This file reproves the essentials against the real Brain
schema on PostgreSQL — the ``BEFORE UPDATE`` trigger production runs — and pins
migration 0098's backfill algorithm to the app's by asserting they hash
identically (so a backfilled legacy row and a natively written row verify the
same way). CI's migration job proves the upgrade/downgrade/re-upgrade itself.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib

import pytest
from app.brain.contracts import BrainOutcome, BrainRequest, BrainResult, Principal
from app.brain.journal import STEP_CONTEXT_ASSEMBLED, STEP_ENGINE_SELECTED, BrainJournal
from app.brain.ledger_hashchain import event_hash, genesis_root, verify_hash_chain
from app.db.brain_models import BrainRun, BrainTraceEventRow
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

_POSTGRES_URL = os.getenv("DATABASE_URL", "")
_IS_POSTGRES = _POSTGRES_URL.startswith(("postgresql://", "postgresql+psycopg2://"))
pytestmark = pytest.mark.skipif(not _IS_POSTGRES, reason="hash chain PG proof runs on PostgreSQL")


def _request() -> BrainRequest:
    return BrainRequest(
        request_id="r1",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="hi",
        thread_id="th1",
    )


@pytest.fixture()
def pg_factory():
    engine = create_engine(_POSTGRES_URL, future=True)
    BrainRun.__table__.create(engine, checkfirst=True)
    BrainTraceEventRow.__table__.create(engine, checkfirst=True)
    yield sessionmaker(bind=engine, future=True)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM brain_trace_event WHERE brain_run_id LIKE 'hc-%'"))
        conn.execute(text("DELETE FROM brain_run WHERE brain_run_id LIKE 'hc-%'"))
    engine.dispose()


def _build(factory, run_id, *, extra=1):
    j = BrainJournal(run_id, session_factory=factory)
    j.open_run(_request(), identity_revision=1)
    j.append(STEP_CONTEXT_ASSEMBLED, {"n": 1})
    for k in range(extra):
        j.append(STEP_ENGINE_SELECTED, {"k": k})
    j.close_run(BrainResult(brain_run_id=run_id, outcome=BrainOutcome.COMPLETED, content="ok"))


def test_native_run_verifies_intact_on_pg(pg_factory):
    _build(pg_factory, "hc-ok", extra=2)
    assert verify_hash_chain("hc-ok", session_factory=pg_factory).intact is True


def test_in_place_update_refused_by_trigger_on_pg(pg_factory):
    _build(pg_factory, "hc-imm", extra=1)
    with pg_factory() as db, pytest.raises(Exception):  # noqa: B017 — trigger refusal
        db.execute(
            text(
                "UPDATE brain_trace_event SET detail=:d "
                "WHERE brain_run_id='hc-imm' AND step_index=1"
            ),
            {"d": '{"x": 1}'},
        )
        db.commit()
    assert verify_hash_chain("hc-imm", session_factory=pg_factory).intact is True


def test_forced_mutation_is_detected_on_pg(pg_factory):
    _build(pg_factory, "hc-mut", extra=1)
    with pg_factory() as db:
        db.execute(
            text("DROP TRIGGER IF EXISTS trg_brain_trace_row_is_immutable ON brain_trace_event")
        )
        db.commit()
    with pg_factory() as db:
        db.execute(
            text(
                "UPDATE brain_trace_event SET detail=:d "
                "WHERE brain_run_id='hc-mut' AND step_index=1"
            ),
            {"d": '{"tampered": true}'},
        )
        db.commit()
    # Reinstate the trigger so the shared DB is left as production expects.
    with pg_factory() as db:
        db.execute(
            text(
                "CREATE TRIGGER trg_brain_trace_row_is_immutable "
                "BEFORE UPDATE ON brain_trace_event "
                "FOR EACH ROW EXECUTE FUNCTION brain_trace_row_is_immutable()"
            )
        )
        db.commit()
    v = verify_hash_chain("hc-mut", session_factory=pg_factory)
    assert v.intact is False
    assert v.reason == "hash_mismatch"


def test_deletion_is_detected_on_pg(pg_factory):
    _build(pg_factory, "hc-del", extra=2)
    with pg_factory() as db:
        db.execute(
            text("DELETE FROM brain_trace_event WHERE brain_run_id='hc-del' AND step_index=1")
        )
        db.commit()
    v = verify_hash_chain("hc-del", session_factory=pg_factory)
    assert v.intact is False
    assert v.reason == "non_contiguous_index"


def test_migration_backfill_algorithm_matches_the_app_verifier():
    """Migration 0098 duplicates the chaining algorithm (a migration must not
    import app code). Pin the two together: for the same inputs, the migration's
    ``_event_hash`` / ``_genesis_root`` must equal the app's, so rows the
    backfill writes verify under ``app.brain.ledger_hashchain``.
    """

    mig_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "alembic"
        / "versions"
        / "0098_brain_trace_hash_chain.py"
    )
    spec = importlib.util.spec_from_file_location("_mig0098", mig_path)
    mig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig)

    run_id = "hc-equiv"
    assert mig._genesis_root(run_id) == genesis_root(run_id)

    prev = genesis_root(run_id)
    for idx, (step, detail) in enumerate(
        [
            ("run_opened", {"surface": "chat"}),
            ("context_assembled", {"n": 1}),
            ("run_closed", {"o": "x"}),
        ]
    ):
        mig_h = mig._event_hash(
            brain_run_id=run_id, step_index=idx, step=step, detail=detail, prev_hash=prev
        )
        app_h = event_hash(
            brain_run_id=run_id, step_index=idx, step=step, detail=detail, prev_hash=prev
        )
        assert mig_h == app_h, f"algorithm drift at index {idx}"
        prev = app_h
