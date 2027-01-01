"""Verifier Mesh verdict ledger — real-PostgreSQL proofs.

Runs in the Backend tests CI job (real PostgreSQL). Proves durable record/read,
scope-before-load tenant isolation, cross-tenant denial, idempotency, run
scoping, count, and malformed-input rejection.
"""

from __future__ import annotations

import os
import uuid

import pytest
from app.cognitive.verifier_mesh import (
    FusionPolicy,
    PostgresVerdictLedger,
    Verdict,
    VerdictScope,
    VerifierKind,
    VerifierSignal,
    fuse,
)
from app.db.database import SessionLocal, engine
from app.db.verifier_models import VerifierVerdictRow
from sqlalchemy import delete

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="Verifier Mesh ledger proofs require real PostgreSQL under CI",
)


@pytest.fixture(autouse=True)
def _clean():
    VerifierVerdictRow.__table__.create(engine, checkfirst=True)
    with SessionLocal() as db:
        db.execute(delete(VerifierVerdictRow))
        db.commit()
    yield


def _ledger() -> PostgresVerdictLedger:
    return PostgresVerdictLedger(session_factory=SessionLocal)


def _pass_fused():
    return fuse(
        [
            VerifierSignal(
                VerifierKind.DETERMINISTIC, Verdict.PASS, required=True, evidence_ref="run-42"
            ),
            VerifierSignal(VerifierKind.TEST, Verdict.PASS, evidence_ref="junit-7"),
        ]
    )


def test_record_and_read_roundtrip_preserves_signals_and_conflicts():
    t = "t-" + uuid.uuid4().hex[:6]
    lg = _ledger()
    fused = fuse(
        [
            VerifierSignal(VerifierKind.TEST, Verdict.PASS, required=True, evidence_ref="e1"),
            VerifierSignal(VerifierKind.SEMANTIC, Verdict.FAIL, evidence_ref="e2"),
        ]
    )
    scope = VerdictScope(tenant_id=t, subject_ref="goal:ship-feature", run_id="run-1")
    vid = lg.record(scope, fused)
    got = lg.get(tenant_id=t, verdict_id=vid)
    assert got is not None
    assert got.verdict == Verdict.UNCERTAIN.value  # PASS+FAIL contradiction
    assert got.signal_count == 2
    assert len(got.conflicts) == 2  # no silent reduction persisted
    assert "e1" in got.evidence_refs and "e2" in got.evidence_refs


def test_scope_before_load_tenant_isolation():
    lg = _ledger()
    ta, tb = "t-" + uuid.uuid4().hex[:6], "t-" + uuid.uuid4().hex[:6]
    vid = lg.record(VerdictScope(tenant_id=ta, subject_ref="s", run_id="r"), _pass_fused())
    # tenant B cannot read tenant A's verdict even with the exact id
    assert lg.get(tenant_id=tb, verdict_id=vid) is None
    assert lg.get(tenant_id=ta, verdict_id=vid) is not None


def test_cross_tenant_for_run_denial():
    lg = _ledger()
    ta, tb = "t-" + uuid.uuid4().hex[:6], "t-" + uuid.uuid4().hex[:6]
    lg.record(VerdictScope(tenant_id=ta, subject_ref="s", run_id="shared-run"), _pass_fused())
    assert len(lg.for_run(tenant_id=ta, run_id="shared-run")) == 1
    assert lg.for_run(tenant_id=tb, run_id="shared-run") == []


def test_idempotent_record():
    t = "t-" + uuid.uuid4().hex[:6]
    lg = _ledger()
    scope = VerdictScope(tenant_id=t, subject_ref="s", run_id="r")
    fused = _pass_fused()
    v1 = lg.record(scope, fused)
    v2 = lg.record(scope, fused)
    assert v1 == v2  # same derived id
    assert lg.count(tenant_id=t) == 1  # not duplicated


def test_distinct_verdicts_accumulate_append_only():
    t = "t-" + uuid.uuid4().hex[:6]
    lg = _ledger()
    lg.record(VerdictScope(tenant_id=t, subject_ref="s1", run_id="r"), _pass_fused())
    fail = fuse(
        [VerifierSignal(VerifierKind.SECURITY, Verdict.FAIL, required=True, evidence_ref="x")]
    )
    lg.record(VerdictScope(tenant_id=t, subject_ref="s2", run_id="r"), fail)
    got = lg.for_run(tenant_id=t, run_id="r")
    assert len(got) == 2
    verdicts = {g.verdict for g in got}
    assert verdicts == {Verdict.PASS.value, Verdict.FAIL.value}


def test_missing_required_kind_persists_as_uncertain():
    t = "t-" + uuid.uuid4().hex[:6]
    lg = _ledger()
    policy = FusionPolicy(required_kinds=(VerifierKind.SECURITY,))
    fused = fuse([VerifierSignal(VerifierKind.TEST, Verdict.PASS, evidence_ref="e")], policy)
    vid = lg.record(VerdictScope(tenant_id=t, subject_ref="s"), fused)
    got = lg.get(tenant_id=t, verdict_id=vid)
    assert got.verdict == Verdict.UNCERTAIN.value


def test_malformed_scope_rejected():
    with pytest.raises(ValueError):
        VerdictScope(tenant_id="", subject_ref="s")
    with pytest.raises(ValueError):
        VerdictScope(tenant_id="t", subject_ref="")
    lg = _ledger()
    with pytest.raises(ValueError):
        lg.get(tenant_id="", verdict_id="vv_x")
