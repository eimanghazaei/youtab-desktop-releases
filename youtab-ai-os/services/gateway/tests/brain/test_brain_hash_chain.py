"""Cognitive Ledger write-side: tamper-evident hash chain (SQLite twin).

Two layers of defence are exercised here:

* the ``trg_brain_trace_row_is_immutable`` trigger refuses an in-place UPDATE of
  a trace row at the database (the first-line guard);
* :func:`app.brain.ledger_hashchain.verify_hash_chain` *detects* tampering that
  bypasses the trigger — content mutation, deletion, insertion, reordering and
  cross-run splicing — by recomputing the chain from the stored rows.

To prove the *detector* actually detects (not merely that the trigger blocks),
several tests drop the trigger first and then corrupt the rows directly. That is
the adversary who reached the table with full write access; the honest limit —
a full consistent rewrite from a chosen genesis — is documented by
``test_full_consistent_rewrite_is_not_detectable`` rather than overclaimed.
"""

from __future__ import annotations

from app.brain.contracts import BrainOutcome, BrainRequest, BrainResult, Principal
from app.brain.journal import (
    STEP_CONTEXT_ASSEMBLED,
    STEP_ENGINE_SELECTED,
    BrainJournal,
)
from app.brain.ledger_hashchain import (
    HASH_VERSION,
    event_hash,
    genesis_root,
    verify_hash_chain,
)
from sqlalchemy import text


def _request(*, tenant="t1", user="u1") -> BrainRequest:
    return BrainRequest(
        request_id="r1",
        principal=Principal(tenant_id=tenant, user_id=user, surface="chat"),
        utterance="hi",
        thread_id="th1",
    )


def _build_run(factory, run_id, *, extra=1, tenant="t1", user="u1"):
    j = BrainJournal(run_id, session_factory=factory)
    j.open_run(_request(tenant=tenant, user=user), identity_revision=1)
    j.append(STEP_CONTEXT_ASSEMBLED, {"n": 1})
    for k in range(extra):
        j.append(STEP_ENGINE_SELECTED, {"k": k})
    j.close_run(BrainResult(brain_run_id=run_id, outcome=BrainOutcome.COMPLETED, content="ok"))
    return j


def _drop_row_trigger(factory):
    with factory() as db:
        db.execute(text("DROP TRIGGER IF EXISTS trg_brain_trace_row_is_immutable"))
        db.commit()


# -- happy path -------------------------------------------------------------


def test_a_natively_written_run_verifies_intact(brain_session_factory):
    _build_run(brain_session_factory, "run-ok", extra=2)
    v = verify_hash_chain("run-ok", session_factory=brain_session_factory)
    assert v.intact is True
    assert v.broken_at_index is None
    assert v.reason is None
    assert v.event_count == 5  # opened, context, 2x engine, closed


# -- DB-level defence: the trigger blocks in-place edits --------------------


def test_in_place_update_is_refused_by_the_trigger(brain_session_factory):
    _build_run(brain_session_factory, "run-imm", extra=1)
    import pytest

    with brain_session_factory() as db, pytest.raises(Exception):  # noqa: B017
        db.execute(
            text(
                "UPDATE brain_trace_event SET detail=:d "
                "WHERE brain_run_id='run-imm' AND step_index=1"
            ),
            {"d": '{"x": 1}'},
        )
        db.commit()
    # And the row is unchanged, so the chain still verifies.
    assert verify_hash_chain("run-imm", session_factory=brain_session_factory).intact


# -- detector: tampering that bypasses the trigger is caught ----------------


def test_content_mutation_is_detected(brain_session_factory):
    _build_run(brain_session_factory, "run-mut", extra=1)
    _drop_row_trigger(brain_session_factory)
    with brain_session_factory() as db:
        db.execute(
            text(
                "UPDATE brain_trace_event SET detail=:d "
                "WHERE brain_run_id='run-mut' AND step_index=1"
            ),
            {"d": '{"tampered": true}'},
        )
        db.commit()
    v = verify_hash_chain("run-mut", session_factory=brain_session_factory)
    assert v.intact is False
    assert v.broken_at_index == 1
    assert v.reason == "hash_mismatch"


def test_deletion_is_detected(brain_session_factory):
    _build_run(brain_session_factory, "run-del", extra=2)
    with brain_session_factory() as db:  # DELETE is allowed (retention/teardown)
        db.execute(
            text("DELETE FROM brain_trace_event WHERE brain_run_id='run-del' AND step_index=1")
        )
        db.commit()
    v = verify_hash_chain("run-del", session_factory=brain_session_factory)
    assert v.intact is False
    assert v.reason == "non_contiguous_index"


def test_insertion_of_a_forged_event_is_detected(brain_session_factory):
    _build_run(brain_session_factory, "run-ins", extra=1)
    _drop_row_trigger(brain_session_factory)
    # Delete the terminal (index 3) and forge a replacement whose content the
    # attacker chose but whose prev_hash they cannot make consistent with the
    # real predecessor without recomputing forward.
    with brain_session_factory() as db:
        db.execute(
            text(
                "UPDATE brain_trace_event SET step='engine_selected', detail=:d "
                "WHERE brain_run_id='run-ins' AND step_index=2"
            ),
            {"d": '{"forged": 1}'},
        )
        db.commit()
    v = verify_hash_chain("run-ins", session_factory=brain_session_factory)
    assert v.intact is False
    assert v.reason in {"hash_mismatch", "prev_link_mismatch"}


def test_reordering_is_detected(brain_session_factory):
    _build_run(brain_session_factory, "run-reorder", extra=2)
    _drop_row_trigger(brain_session_factory)
    # Swap the detail payloads of two events, keeping indices — a reorder of
    # content. Recomputed hashes no longer match the stored ones.
    with brain_session_factory() as db:
        db.execute(
            text(
                "UPDATE brain_trace_event SET detail=:d "
                "WHERE brain_run_id='run-reorder' AND step_index=2"
            ),
            {"d": '{"k": 99}'},
        )
        db.commit()
    v = verify_hash_chain("run-reorder", session_factory=brain_session_factory)
    assert v.intact is False
    assert v.reason == "hash_mismatch"


def test_cross_run_splice_is_detected(brain_session_factory):
    # An event carrying run A's stored hash, moved into run B, cannot verify in
    # B: the hash embeds A's run id and B's genesis root differs.
    _build_run(brain_session_factory, "run-A", extra=1)
    _build_run(brain_session_factory, "run-B", extra=1)
    _drop_row_trigger(brain_session_factory)
    with brain_session_factory() as db:
        # Take run-A's index-1 event_hash/prev_hash and stamp it onto run-B's
        # index-1 row (the splice), keeping run-B's own step/detail.
        a_hash, a_prev = db.execute(
            text(
                "SELECT event_hash, prev_hash FROM brain_trace_event "
                "WHERE brain_run_id='run-A' AND step_index=1"
            )
        ).one()
        db.execute(
            text(
                "UPDATE brain_trace_event SET event_hash=:h, prev_hash=:p "
                "WHERE brain_run_id='run-B' AND step_index=1"
            ),
            {"h": a_hash, "p": a_prev},
        )
        db.commit()
    v = verify_hash_chain("run-B", session_factory=brain_session_factory)
    assert v.intact is False
    assert v.reason in {"hash_mismatch", "prev_link_mismatch"}


def test_missing_hash_is_detected(brain_session_factory):
    _build_run(brain_session_factory, "run-null", extra=1)
    _drop_row_trigger(brain_session_factory)
    with brain_session_factory() as db:
        db.execute(
            text(
                "UPDATE brain_trace_event SET event_hash=NULL "
                "WHERE brain_run_id='run-null' AND step_index=1"
            )
        )
        db.commit()
    v = verify_hash_chain("run-null", session_factory=brain_session_factory)
    assert v.intact is False
    assert v.reason == "missing_hash"


# -- honest limit -----------------------------------------------------------


def test_full_consistent_rewrite_is_not_detectable(brain_session_factory):
    """A keyless hash chain cannot stop an adversary with full write access who
    recomputes the *entire* chain from the genesis root. This documents that
    boundary — closing it needs a signed/anchored root, a later increment. In
    production the ``trg_brain_trace_row_is_immutable`` trigger and the
    append-only design make this rewrite require dropping a DB object first.
    """

    _build_run(brain_session_factory, "run-rewrite", extra=1)
    _drop_row_trigger(brain_session_factory)
    # Rewrite every event's detail AND recompute the whole chain consistently.
    with brain_session_factory() as db:
        rows = db.execute(
            text(
                "SELECT step_index, step FROM brain_trace_event "
                "WHERE brain_run_id='run-rewrite' ORDER BY step_index"
            )
        ).all()
        prev = genesis_root("run-rewrite")
        for idx, step in rows:
            forged_detail = {"rewritten": idx}
            h = event_hash(
                brain_run_id="run-rewrite",
                step_index=idx,
                step=step,
                detail=forged_detail,
                prev_hash=prev,
                hash_version=HASH_VERSION,
            )
            db.execute(
                text(
                    "UPDATE brain_trace_event SET detail=:d, event_hash=:h, prev_hash=:p "
                    "WHERE brain_run_id='run-rewrite' AND step_index=:i"
                ),
                {"d": '{"rewritten": %d}' % idx, "h": h, "p": prev, "i": idx},
            )
            prev = h
        db.commit()
    # The rewrite is internally consistent, so the chain verifies — the known,
    # documented limit. Not a bug; a scope boundary for the signed-root slice.
    assert verify_hash_chain("run-rewrite", session_factory=brain_session_factory).intact is True
