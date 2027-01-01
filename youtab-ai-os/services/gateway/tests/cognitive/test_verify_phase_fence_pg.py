"""VERIFY-phase durable fence — adversarial real-PostgreSQL proofs.

Reproduces the three independently-confirmed defects of the old lease-in-
``evidence_refs`` scheme and proves them fixed by the typed ``verify_phase_fence``
authority: an atomic ``SELECT ... FOR UPDATE`` compare-and-set, a fence
generation independent of the content-addressed verdict id, and a fence namespace
fully separate from verifier-supplied evidence.

Concurrency is made deterministic with a lock-held barrier hook (no timing
sleeps): one worker holds the fence row lock inside its transaction until the test
releases it, so the other worker provably serializes behind it in PostgreSQL.
"""

from __future__ import annotations

import os
import threading
import uuid

import pytest
from app.cognitive.loop.verify_phase import (
    MAX_LEASE,
    VerifyFenced,
    VerifyPhase,
    VerifyRoute,
)
from app.cognitive.verifier_mesh import (
    PostgresVerdictLedger,
    Verdict,
    VerdictScope,
    VerifierKind,
    VerifierSignal,
)
from app.db.database import SessionLocal, engine
from app.db.verifier_models import VerifierVerdictRow
from app.db.verify_fence_models import VerifyPhaseFenceRow
from sqlalchemy import delete

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="VERIFY-phase fence proofs require real PostgreSQL under CI",
)


@pytest.fixture(autouse=True)
def _clean():
    VerifierVerdictRow.__table__.create(engine, checkfirst=True)
    VerifyPhaseFenceRow.__table__.create(engine, checkfirst=True)
    with SessionLocal() as db:
        db.execute(delete(VerifyPhaseFenceRow))
        db.execute(delete(VerifierVerdictRow))
        db.commit()
    yield


def _phase() -> VerifyPhase:
    return VerifyPhase(session_factory=SessionLocal)


def _scope(t, run="run-1", subject="goal:ship"):
    return VerdictScope(tenant_id=t, subject_ref=subject, run_id=run)


def _pass(required=True, evidence="ev"):
    return [
        VerifierSignal(
            VerifierKind.DETERMINISTIC, Verdict.PASS, required=required, evidence_ref=evidence
        )
    ]


def _fail(required=True, evidence="bad"):
    return [
        VerifierSignal(
            VerifierKind.SECURITY, Verdict.FAIL, required=required, evidence_ref=evidence
        )
    ]


def _uncertain():
    return []  # empty signals fuse to UNCERTAIN (no completion without proof)


def _tenant():
    return "t-" + uuid.uuid4().hex[:8]


def _resume_verdict(t, run="run-1", subject="goal:ship"):
    d = _phase().resume(scope=_scope(t, run, subject))
    return None if d is None else d.verdict


# --- sequential fail-closed ordering (F1 outcome, no concurrency) -------------


def test_older_pass_after_newer_fail_is_fenced():
    t = _tenant()
    ph = _phase()
    ph.verify(scope=_scope(t), signals=_fail(), action_outcome={}, lease_seq=5)
    with pytest.raises(VerifyFenced):
        ph.verify(scope=_scope(t), signals=_pass(), action_outcome={}, lease_seq=3)
    assert _resume_verdict(t) is Verdict.FAIL  # stale PASS never becomes authoritative


def test_older_pass_after_newer_uncertain_is_fenced():
    t = _tenant()
    ph = _phase()
    ph.verify(scope=_scope(t), signals=_uncertain(), action_outcome={}, lease_seq=5)
    with pytest.raises(VerifyFenced):
        ph.verify(scope=_scope(t), signals=_pass(), action_outcome={}, lease_seq=2)
    assert _resume_verdict(t) is Verdict.UNCERTAIN


def test_newer_fail_supersedes_older_pass():
    t = _tenant()
    ph = _phase()
    ph.verify(scope=_scope(t), signals=_pass(), action_outcome={}, lease_seq=1)
    d = ph.verify(scope=_scope(t), signals=_fail(), action_outcome={}, lease_seq=4)
    assert d.verdict is Verdict.FAIL and d.blocks_completion and d.lease_seq == 4
    assert _resume_verdict(t) is Verdict.FAIL


# --- F2: newer lease durable even when verdict content is identical -----------


def test_identical_verdict_lease0_then_lease5_advances_fence():
    t = _tenant()
    ph = _phase()
    sig = _pass(evidence="same")
    d0 = ph.verify(scope=_scope(t), signals=sig, action_outcome={}, lease_seq=0)
    d5 = ph.verify(scope=_scope(t), signals=sig, action_outcome={}, lease_seq=5)
    # identical content -> same content-addressed verdict id (ledger dedups)...
    assert d0.verdict_id == d5.verdict_id
    assert PostgresVerdictLedger(session_factory=SessionLocal).count(tenant_id=t) == 1
    # ...but the durable fence generation MUST have advanced to 5 (the old bug).
    assert d5.lease_seq == 5
    resumed = _phase().resume(scope=_scope(t))
    assert resumed is not None and resumed.lease_seq == 5
    # and an older lease is now fenced.
    with pytest.raises(VerifyFenced):
        ph.verify(scope=_scope(t), signals=sig, action_outcome={}, lease_seq=4)


# --- idempotency & same-lease conflict ----------------------------------------


def test_same_lease_same_verdict_is_idempotent():
    t = _tenant()
    ph = _phase()
    sig = _pass(evidence="e")
    a = ph.verify(scope=_scope(t), signals=sig, action_outcome={}, lease_seq=2)
    b = ph.verify(scope=_scope(t), signals=sig, action_outcome={}, lease_seq=2)
    assert a.verdict_id == b.verdict_id and a.lease_seq == b.lease_seq == 2
    assert PostgresVerdictLedger(session_factory=SessionLocal).count(tenant_id=t) == 1


def test_same_lease_conflicting_verdict_fails_closed_pass_then_fail():
    t = _tenant()
    ph = _phase()
    ph.verify(scope=_scope(t), signals=_pass(), action_outcome={}, lease_seq=3)
    d = ph.verify(scope=_scope(t), signals=_fail(), action_outcome={}, lease_seq=3)
    assert d.verdict is Verdict.FAIL  # adverse dominates at the same generation
    assert _resume_verdict(t) is Verdict.FAIL


def test_same_lease_conflicting_verdict_fails_closed_fail_then_pass():
    t = _tenant()
    ph = _phase()
    ph.verify(scope=_scope(t), signals=_fail(), action_outcome={}, lease_seq=3)
    d = ph.verify(scope=_scope(t), signals=_pass(), action_outcome={}, lease_seq=3)
    assert d.verdict is Verdict.FAIL  # a later PASS cannot overturn an adverse verdict
    assert _resume_verdict(t) is Verdict.FAIL


# --- concurrency with a deterministic lock-held barrier (no sleeps) -----------


class _Barrier:
    """One worker holds the fence lock (locked event set) until released."""

    def __init__(self) -> None:
        self.locked = threading.Event()
        self.release = threading.Event()

    def hook(self) -> None:
        self.locked.set()
        assert self.release.wait(timeout=30), "release barrier timed out"


def _run(phase, scope, signals, lease, hook=None, out=None, key=None):
    try:
        d = phase.verify(
            scope=scope,
            signals=signals,
            action_outcome={},
            lease_seq=lease,
            _fence_locked_hook=hook,
        )
        out[key] = ("ok", d)
    except Exception as exc:  # test captures the worker's thread outcome
        out[key] = ("err", exc)


def _concurrent(t, first_lease, first_sig, second_lease, second_sig):
    """Run two workers where 'first' holds the lock, then 'second' serializes."""
    ph_a, ph_b = _phase(), _phase()
    bar = _Barrier()
    out: dict = {}
    a = threading.Thread(
        target=_run, args=(ph_a, _scope(t), first_sig, first_lease, bar.hook, out, "a")
    )
    a.start()
    assert bar.locked.wait(timeout=30), "first worker never acquired the fence lock"
    b = threading.Thread(
        target=_run, args=(ph_b, _scope(t), second_sig, second_lease, None, out, "b")
    )
    b.start()
    bar.release.set()  # let 'a' commit; 'b' is serialized behind the row lock
    a.join(timeout=30)
    b.join(timeout=30)
    return out


def test_concurrent_old_new_leases_stale_pass_cannot_slip_in():
    # 'first' (newer FAIL, lease5) holds the lock; 'second' (older PASS, lease3)
    # blocks on FOR UPDATE and, once first commits, is fenced. No TOCTOU.
    t = _tenant()
    out = _concurrent(t, 5, _fail(), 3, _pass())
    assert out["a"][0] == "ok"
    assert out["b"][0] == "err" and isinstance(out["b"][1], VerifyFenced)
    assert _resume_verdict(t) is Verdict.FAIL


def test_concurrent_equal_leases_adverse_dominates():
    # both lease5: PASS commits first, FAIL serializes and overrides at the same
    # generation. Authoritative is FAIL regardless of arrival order.
    t = _tenant()
    out = _concurrent(t, 5, _pass(), 5, _fail())
    assert out["a"][0] == "ok" and out["b"][0] == "ok"
    assert _resume_verdict(t) is Verdict.FAIL


def test_concurrent_equal_leases_fail_first_pass_cannot_upgrade():
    t = _tenant()
    _concurrent(t, 5, _fail(), 5, _pass())
    assert _resume_verdict(t) is Verdict.FAIL


# --- tenant isolation (cross-tenant same run id) ------------------------------


def test_cross_tenant_same_run_is_isolated():
    ta, tb = _tenant(), _tenant()
    ph = _phase()
    ph.verify(
        scope=_scope(ta, run="shared", subject="s"), signals=_pass(), action_outcome={}, lease_seq=9
    )
    # tenant B, SAME run id + subject, is a completely separate fence.
    d = ph.verify(
        scope=_scope(tb, run="shared", subject="s"), signals=_fail(), action_outcome={}, lease_seq=0
    )
    assert d.verdict is Verdict.FAIL and d.lease_seq == 0  # B not fenced by A's lease 9
    assert _phase().resume(scope=_scope(ta, run="shared", subject="s")).verdict is Verdict.PASS
    assert _phase().resume(scope=_scope(tb, run="shared", subject="s")).verdict is Verdict.FAIL


# --- F3: verifier evidence 'lease:<int>' is never fence metadata --------------


def test_verifier_evidence_lease_prefix_is_not_fence_metadata():
    t = _tenant()
    ph = _phase()
    # a verifier legitimately uses an evidence ref that looks like a lease token.
    poison = [
        VerifierSignal(
            VerifierKind.DETERMINISTIC, Verdict.PASS, required=True, evidence_ref="lease:5"
        )
    ]
    d = ph.verify(scope=_scope(t), signals=poison, action_outcome={}, lease_seq=0)
    assert d.lease_seq == 0  # fence generation is 0, NOT 5 — evidence is not parsed
    # a legitimate next worker at lease 1 is therefore NOT falsely fenced.
    d2 = ph.verify(scope=_scope(t), signals=_pass(evidence="ev2"), action_outcome={}, lease_seq=1)
    assert d2.lease_seq == 1
    # and the evidence ref is stored verbatim, unmixed with fence state.
    stored = PostgresVerdictLedger(session_factory=SessionLocal).for_run(
        tenant_id=t, run_id="run-1"
    )
    assert any("lease:5" in s.evidence_refs for s in stored)


# --- malformed / negative / overflow / missing lease --------------------------


def test_invalid_lease_values_rejected():
    t = _tenant()
    ph = _phase()
    for bad in (-1, MAX_LEASE + 1, "5", 3.0, True):
        with pytest.raises(ValueError):
            ph.verify(scope=_scope(t), signals=_pass(), action_outcome={}, lease_seq=bad)


def test_missing_run_id_rejected():
    ph = _phase()
    with pytest.raises(ValueError):
        ph.verify(
            scope=VerdictScope(tenant_id=_tenant(), subject_ref="s", run_id=None),
            signals=_pass(),
            action_outcome={},
            lease_seq=0,
        )


# --- resume after restart / authoritative highest generation ------------------


def test_resume_after_restart_reads_authoritative_fence():
    t = _tenant()
    _phase().verify(scope=_scope(t), signals=_fail(), action_outcome={"r": "x"}, lease_seq=2)
    # a brand-new phase instance (fresh process) resumes from durable state only.
    resumed = _phase().resume(scope=_scope(t), action_outcome={"r": "x"})
    assert resumed is not None and resumed.verdict is Verdict.FAIL and resumed.lease_seq == 2
    assert resumed.blocks_completion


def test_completion_reads_highest_valid_generation():
    t = _tenant()
    ph = _phase()
    ph.verify(scope=_scope(t), signals=_fail(), action_outcome={}, lease_seq=0)
    ph.verify(scope=_scope(t), signals=_pass(), action_outcome={}, lease_seq=1)
    ph.verify(scope=_scope(t), signals=_uncertain(), action_outcome={}, lease_seq=2)
    resumed = _phase().resume(scope=_scope(t))
    # highest generation (2) is UNCERTAIN — the authoritative completion read.
    assert resumed.lease_seq == 2 and resumed.verdict is Verdict.UNCERTAIN
    assert resumed.route is VerifyRoute.CONTINUE


# --- deterministic same-generation severity ordering: FAIL > UNCERTAIN > PASS --

# verdict kind -> signal builder producing that fused verdict (distinct evidence
# so each has its own content-addressed verdict_id).
_SIGNALS = {
    Verdict.PASS: lambda ev: _pass(evidence=ev),
    Verdict.FAIL: lambda ev: _fail(evidence=ev),
    Verdict.UNCERTAIN: lambda ev: _uncertain(),  # empty signals -> UNCERTAIN
}
_ORDERED_PAIRS = [
    (Verdict.PASS, Verdict.UNCERTAIN),
    (Verdict.UNCERTAIN, Verdict.PASS),
    (Verdict.PASS, Verdict.FAIL),
    (Verdict.FAIL, Verdict.PASS),
    (Verdict.UNCERTAIN, Verdict.FAIL),
    (Verdict.FAIL, Verdict.UNCERTAIN),
]
_SEV = {Verdict.FAIL: 2, Verdict.UNCERTAIN: 1, Verdict.PASS: 0}


def _expected(a, b):
    return a if _SEV[a] >= _SEV[b] else b


@pytest.mark.parametrize("first,second", _ORDERED_PAIRS)
def test_same_generation_ordered_pair_is_highest_severity(first, second):
    t = _tenant()
    ph = _phase()
    ph.verify(scope=_scope(t), signals=_SIGNALS[first]("e-first"), action_outcome={}, lease_seq=4)
    ph.verify(scope=_scope(t), signals=_SIGNALS[second]("e-second"), action_outcome={}, lease_seq=4)
    assert _resume_verdict(t) is _expected(first, second)


def test_same_generation_is_commutative():
    # every unordered pair yields the same authoritative verdict in both orders.
    for a, b in [
        (Verdict.PASS, Verdict.UNCERTAIN),
        (Verdict.PASS, Verdict.FAIL),
        (Verdict.UNCERTAIN, Verdict.FAIL),
    ]:
        ta, tb = _tenant(), _tenant()
        pha, phb = _phase(), _phase()
        pha.verify(scope=_scope(ta), signals=_SIGNALS[a]("x"), action_outcome={}, lease_seq=1)
        pha.verify(scope=_scope(ta), signals=_SIGNALS[b]("y"), action_outcome={}, lease_seq=1)
        phb.verify(scope=_scope(tb), signals=_SIGNALS[b]("y"), action_outcome={}, lease_seq=1)
        phb.verify(scope=_scope(tb), signals=_SIGNALS[a]("x"), action_outcome={}, lease_seq=1)
        assert _resume_verdict(ta) is _resume_verdict(tb) is _expected(a, b)


def test_winner_reason_and_verdict_id_belong_to_winning_verdict():
    # FAIL arrives second and must fully own the authoritative reason/verdict_id;
    # the losing PASS must not partially overwrite anything.
    t = _tenant()
    ph = _phase()
    d_pass = ph.verify(scope=_scope(t), signals=_pass(evidence="p"), action_outcome={}, lease_seq=2)
    d_fail = ph.verify(scope=_scope(t), signals=_fail(evidence="f"), action_outcome={}, lease_seq=2)
    resumed = _phase().resume(scope=_scope(t))
    assert resumed.verdict is Verdict.FAIL
    assert resumed.verdict_id == d_fail.verdict_id != d_pass.verdict_id
    assert resumed.reason == d_fail.reason
    # and the FAIL worker's own decision already reported the winning verdict.
    assert d_fail.verdict is Verdict.FAIL and d_fail.blocks_completion


def test_loser_does_not_overwrite_winner_when_arriving_second():
    # FAIL arrives FIRST; a later PASS must not touch verdict/verdict_id/reason/gen.
    t = _tenant()
    ph = _phase()
    d_fail = ph.verify(scope=_scope(t), signals=_fail(evidence="f"), action_outcome={}, lease_seq=2)
    d_pass = ph.verify(scope=_scope(t), signals=_pass(evidence="p"), action_outcome={}, lease_seq=2)
    resumed = _phase().resume(scope=_scope(t))
    assert resumed.verdict is Verdict.FAIL
    assert resumed.verdict_id == d_fail.verdict_id
    assert resumed.reason == d_fail.reason
    assert resumed.lease_seq == 2
    # the losing PASS worker's decision reflects the authoritative FAIL, not its own.
    assert d_pass.verdict is Verdict.FAIL and d_pass.verdict_id == d_fail.verdict_id


def test_concurrent_equal_gen_fail_vs_uncertain_fail_wins():
    # UNCERTAIN holds the lock; FAIL serializes behind and must win (replace).
    t = _tenant()
    _concurrent(t, 5, _uncertain(), 5, _fail())
    assert _resume_verdict(t) is Verdict.FAIL


def test_concurrent_equal_gen_uncertain_vs_fail_fail_wins():
    # FAIL holds the lock; a later UNCERTAIN must not overturn it.
    t = _tenant()
    _concurrent(t, 5, _fail(), 5, _uncertain())
    assert _resume_verdict(t) is Verdict.FAIL


def test_concurrent_equal_gen_fail_vs_pass_fail_wins():
    t = _tenant()
    _concurrent(t, 5, _pass(), 5, _fail())
    assert _resume_verdict(t) is Verdict.FAIL


def test_concurrent_equal_gen_uncertain_vs_pass_uncertain_wins():
    # PASS holds the lock; a later UNCERTAIN must replace it (UNCERTAIN > PASS).
    t = _tenant()
    _concurrent(t, 5, _pass(), 5, _uncertain())
    assert _resume_verdict(t) is Verdict.UNCERTAIN
    # and reverse: UNCERTAIN holds, later PASS must not overturn.
    t2 = _tenant()
    _concurrent(t2, 5, _uncertain(), 5, _pass())
    assert _resume_verdict(t2) is Verdict.UNCERTAIN
