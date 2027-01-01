"""SIGKILL a child mid-run.  Its grant is neither lost nor double-charged.

WP-10 proved an interrupted run keeps its *progress*.  This proves an interrupted
child keeps its *accounting* — the claim that matters once a child's allowance is
carved out of its parent's.  Two ways to get it wrong, both silent:

- **Lost / leaked.** The reservation never comes back, so the parent's grant is
  permanently charged for a child that spent almost none of it.
- **Double-charged.** A re-run reserves a *second* share for the same obligation,
  so the tree consumes twice what it was authorized and the overspend looks like
  ordinary usage.

The worker is a separate OS process killed with SIGKILL from outside, so nothing
in Python runs after the signal.  Every assertion afterwards reads PostgreSQL.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from app.agents.child_runtime import reap_orphaned_child_grants, spawn_child_run
from app.agents.goal_db_models import AgentGoalRun
from app.agents.grants import grant_state
from app.db.database import SessionLocal, engine

from tests.agents._grant_kill_worker import (
    CHILD_COST,
    PARTIAL_COST,
    PARTIAL_INPUT,
    PARTIAL_OUTPUT,
    USER,
)
from tests.agents.grant_harness import make_child_contract

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="the durable grant ledger is a PostgreSQL claim; SQLite cannot prove it",
)

_WORKER = pathlib.Path(__file__).with_name("_grant_kill_worker.py")
_GATEWAY_ROOT = pathlib.Path(__file__).resolve().parents[2]
_HANDSHAKE_TIMEOUT = 90.0


def _await_handshake(path: pathlib.Path, proc: subprocess.Popen) -> tuple[str, str]:
    deadline = time.monotonic() + _HANDSHAKE_TIMEOUT
    while time.monotonic() < deadline:
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= 2 and lines[0].strip() and lines[1].strip():
                return lines[0].strip(), lines[1].strip()
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise AssertionError(
                f"worker exited early with {proc.returncode}\nstdout:\n{out}\nstderr:\n{err}"
            )
        time.sleep(0.2)
    proc.kill()
    raise AssertionError("worker never reached its handshake")


@pytest.fixture()
def killed_delegation(request):
    """Start a real root+child in a subprocess and SIGKILL it inside the child."""

    tenant_id = f"org-kill-{uuid.uuid4().hex[:10]}"
    idempotency_key = f"obligation-{uuid.uuid4().hex}"
    handshake = (
        pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / f"grant-handshake-{uuid.uuid4().hex}.txt"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_GATEWAY_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.Popen(
        [sys.executable, str(_WORKER), tenant_id, str(handshake), idempotency_key],
        cwd=str(_GATEWAY_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        root_id, child_id = _await_handshake(handshake, proc)
        proc.kill()  # SIGKILL. No finally, no atexit, no settle.
        proc.wait(timeout=30)
        assert proc.poll() is not None, "worker did not die"
    finally:
        if proc.poll() is None:  # pragma: no cover — belt and braces
            proc.kill()
            proc.wait(timeout=10)
        handshake.unlink(missing_ok=True)

    def _cleanup() -> None:
        with SessionLocal() as db:
            # Journals reference runs (RESTRICT); clear them, then children, then roots.
            for table in (
                "agent_goal_evidence",
                "agent_goal_checkpoints",
                "agent_goal_attempts",
            ):
                db.execute(sa.text(f"DELETE FROM {table} WHERE tenant_id = :t"), {"t": tenant_id})
            db.execute(
                sa.delete(AgentGoalRun).where(
                    AgentGoalRun.tenant_id == tenant_id, AgentGoalRun.parent_run_id.is_not(None)
                )
            )
            db.execute(sa.delete(AgentGoalRun).where(AgentGoalRun.tenant_id == tenant_id))
            db.commit()

    request.addfinalizer(_cleanup)
    return {
        "tenant_id": tenant_id,
        "root_id": root_id,
        "child_id": child_id,
        "idempotency_key": idempotency_key,
    }


def _age_out_lease(child_id: str) -> None:
    """Make the dead child's lease look expired so the reaper will act now."""

    old = datetime.now(UTC) - timedelta(hours=1)
    with SessionLocal() as db:
        db.execute(
            sa.update(AgentGoalRun).where(AgentGoalRun.id == child_id).values(lease_expires_at=old)
        )
        db.commit()


def test_the_parents_ledger_still_holds_the_dead_childs_share(killed_delegation) -> None:
    """Nothing was lost: after the kill, before any reap, the full share is held.

    The conservative direction, and it has to be: if a kill silently released the
    share, the parent would hand the same allowance to the next child.
    """

    tenant = killed_delegation["tenant_id"]
    child = SessionLocal().get(AgentGoalRun, killed_delegation["child_id"])
    assert child is not None
    assert child.state == "running", "the killed child never left running"
    assert child.grant_settled is False
    assert child.max_cost_microunits == CHILD_COST

    parent_state = grant_state(killed_delegation["root_id"], tenant_id=tenant, user_id=USER)
    # The parent's counter holds the child's whole carved share — undischarged.
    assert parent_state.cost_committed_microunits == CHILD_COST


def test_reaping_returns_the_dead_childs_unused_share_exactly_once(killed_delegation) -> None:
    """Reap: the child is orphaned and its *unused* share returns to the parent, once.

    The partial spend the child got through stays charged; the remainder comes
    back; and a second reap returns nothing — no leak, no double refund.
    """

    tenant = killed_delegation["tenant_id"]
    root_id = killed_delegation["root_id"]
    child_id = killed_delegation["child_id"]

    _age_out_lease(child_id)
    settled = reap_orphaned_child_grants(
        tenant_id=tenant, user_id=USER, session_factory=SessionLocal
    )
    assert child_id in settled

    child = SessionLocal().get(AgentGoalRun, child_id)
    assert child.state == "orphaned"
    assert child.grant_settled is True
    assert child.failure_code == "lease_expired_orphaned"

    parent_state = grant_state(root_id, tenant_id=tenant, user_id=USER)
    # Only the partial spend the child actually made stays charged (400 - 280 back).
    assert parent_state.cost_committed_microunits == PARTIAL_COST
    assert parent_state.input_committed_tokens == PARTIAL_INPUT
    assert parent_state.output_committed_tokens == PARTIAL_OUTPUT

    # Idempotent: a second reap and a direct re-settle return nothing.
    again = reap_orphaned_child_grants(tenant_id=tenant, user_id=USER, session_factory=SessionLocal)
    assert child_id not in again
    assert (
        grant_state(root_id, tenant_id=tenant, user_id=USER).cost_committed_microunits
        == PARTIAL_COST
    )


def test_re_running_the_same_obligation_does_not_double_charge(killed_delegation) -> None:
    """After the child is reaped, re-spawning the same obligation charges nothing new.

    The obligation's idempotency key converges on the existing (now orphaned)
    child, so the parent's grant is not drawn a second time for the same work.
    """

    tenant = killed_delegation["tenant_id"]
    root_id = killed_delegation["root_id"]
    child_id = killed_delegation["child_id"]
    key = killed_delegation["idempotency_key"]

    _age_out_lease(child_id)
    reap_orphaned_child_grants(tenant_id=tenant, user_id=USER, session_factory=SessionLocal)
    committed_after_reap = grant_state(
        root_id, tenant_id=tenant, user_id=USER
    ).cost_committed_microunits

    # Re-spawn the SAME obligation.  It must converge on the existing child and
    # reserve nothing new — the reserve it attempts is rolled back on the
    # idempotency collision.
    contract = make_child_contract(
        tenant_id=tenant, user_id=USER, cost=CHILD_COST, inp=400, out=400
    )
    returned_id, created, _effective = spawn_child_run(
        root_id,
        tenant_id=tenant,
        user_id=USER,
        child_contract=contract,
        idempotency_key=key,
        session_factory=SessionLocal,
    )
    assert returned_id == child_id
    assert created is False
    after = grant_state(root_id, tenant_id=tenant, user_id=USER).cost_committed_microunits
    assert after == committed_after_reap == PARTIAL_COST
