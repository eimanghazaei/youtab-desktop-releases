from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from app.agents import runtime
from app.agents.db_models import AgentRun
from app.agents.goal_db_models import AgentGoalEvidence, AgentGoalRun


class _Session:
    def __init__(self, public_row, goal_row, receipt_row=None) -> None:
        self.public_row = public_row
        self.goal_row = goal_row
        self.receipt_row = receipt_row
        self.commits = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def get(self, model, run_id):
        if model is AgentRun:
            assert run_id == "run-001"
            return self.public_row
        if model is AgentGoalRun:
            assert run_id == "run-001"
            return self.goal_row
        if model is AgentGoalEvidence:
            assert run_id == "receipt-001"
            return self.receipt_row
        raise AssertionError(f"unexpected model {model}")

    def commit(self) -> None:
        self.commits += 1


def _public_candidate():
    return SimpleNamespace(
        response="executor says the task is complete",
        status="running",
        error_kind="candidate_only",
        error_message="not verified",
        finished_at=None,
    )


def test_response_candidate_without_verifier_receipt_cannot_become_completed(monkeypatch) -> None:
    public = _public_candidate()
    unverified = SimpleNamespace(
        state="running",
        verified_marker=False,
        verifier_receipt_id=None,
        verifier_receipt_digest=None,
        verified_at=None,
    )
    session = _Session(public, unverified)
    monkeypatch.setattr(runtime, "SessionLocal", lambda: session)

    assert runtime._reconcile_verified_projection("run-001") is False
    assert public.status == "running"
    assert public.finished_at is None
    assert session.commits == 0


def test_exact_durable_verifier_receipt_can_repair_projection(monkeypatch) -> None:
    public = _public_candidate()
    verified = SimpleNamespace(
        id="run-001",
        tenant_id="tenant-001",
        user_id="user-001",
        state="succeeded",
        verified_marker=True,
        verifier_receipt_id="receipt-001",
        verifier_receipt_digest="a" * 64,
        verified_at=datetime(2026, 8, 21, tzinfo=UTC),
        verifier_name="deterministic-verifier",
        verifier_version="1",
        verifier_policy_version="policy-1",
    )
    receipt = SimpleNamespace(
        run_id="run-001",
        tenant_id="tenant-001",
        user_id="user-001",
        evidence_kind="verifier_receipt",
        verdict="verified",
        evidence_digest="a" * 64,
        verifier_name="deterministic-verifier",
        verifier_version="1",
        policy_version="policy-1",
    )
    session = _Session(public, verified, receipt)
    monkeypatch.setattr(runtime, "SessionLocal", lambda: session)

    assert runtime._reconcile_verified_projection("run-001") is True
    assert public.status == "completed"
    assert public.error_kind is None
    assert public.error_message is None
    assert public.finished_at is not None
    assert session.commits == 1


def test_mismatched_receipt_digest_cannot_repair_projection(monkeypatch) -> None:
    public = _public_candidate()
    goal = SimpleNamespace(
        id="run-001",
        tenant_id="tenant-001",
        user_id="user-001",
        state="succeeded",
        verified_marker=True,
        verifier_receipt_id="receipt-001",
        verifier_receipt_digest="a" * 64,
        verified_at=datetime(2026, 8, 21, tzinfo=UTC),
        verifier_name="deterministic-verifier",
        verifier_version="1",
        verifier_policy_version="policy-1",
    )
    receipt = SimpleNamespace(
        run_id="run-001",
        tenant_id="tenant-001",
        user_id="user-001",
        evidence_kind="verifier_receipt",
        verdict="verified",
        evidence_digest="b" * 64,
        verifier_name="deterministic-verifier",
        verifier_version="1",
        policy_version="policy-1",
    )
    session = _Session(public, goal, receipt)
    monkeypatch.setattr(runtime, "SessionLocal", lambda: session)

    assert runtime._reconcile_verified_projection("run-001") is False
    assert public.status == "running"
    assert session.commits == 0


def test_persist_end_refuses_boolean_completed_without_verified_receipt(monkeypatch) -> None:
    public = _public_candidate()
    session = _Session(public, None)
    monkeypatch.setattr(runtime, "SessionLocal", lambda: session)

    try:
        runtime._persist_run_end(
            run_id="run-001",
            status="completed",
            response="model claims success",
            tokens_used=1,
            cost_cents=0.0,
            latency_ms=1,
            error_kind=None,
            error_message=None,
        )
    except RuntimeError as exc:
        assert str(exc) == "completed_projection_requires_verified_goal_receipt"
    else:
        raise AssertionError("unverified completion was accepted")

    assert public.status == "running"
    assert session.commits == 0
