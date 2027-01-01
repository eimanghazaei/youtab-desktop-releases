"""A real OS process that reserves a child share, then waits to be SIGKILLed.

Run as a subprocess by ``test_delegated_kill_and_grant``.  It creates a root
run, spawns a child off it (which debits the parent's grant by the child's whole
carved share), records a *partial* spend on the child's own row, claims it so it
looks like a live worker, writes a handshake file naming both run ids, and then
sleeps.  The test kills it with SIGKILL after the handshake, so nothing in Python
runs after the signal — the accounting left in PostgreSQL is exactly what the
process had committed, and the test drives recovery from there.
"""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

from app.agents.child_runtime import spawn_child_run
from app.agents.goal_store import claim_run
from app.db.database import SessionLocal

from tests.agents.grant_harness import insert_run, make_child_contract

USER = "user-kill"
CHILD_COST = 400
CHILD_INPUT = 400
CHILD_OUTPUT = 400
PARTIAL_COST = 120
PARTIAL_INPUT = 90
PARTIAL_OUTPUT = 60


def main() -> None:
    tenant_id, handshake, idempotency_key = sys.argv[1], Path(sys.argv[2]), sys.argv[3]

    root_id = insert_run(
        SessionLocal,
        tenant_id=tenant_id,
        user_id=USER,
        cost_grant=10_000,
        input_grant=10_000,
        output_grant=10_000,
    )
    child_contract = make_child_contract(
        tenant_id=tenant_id,
        user_id=USER,
        cost=CHILD_COST,
        inp=CHILD_INPUT,
        out=CHILD_OUTPUT,
    )
    child_id, _created, _effective = spawn_child_run(
        root_id,
        tenant_id=tenant_id,
        user_id=USER,
        child_contract=child_contract,
        idempotency_key=idempotency_key,
        session_factory=SessionLocal,
    )

    # Claim it so it looks like a live worker holding a lease, then record a
    # partial spend on the child's own row — less than its carved share, so
    # "the unused share came back" and "the spend was kept" stay distinguishable.
    claim_run(
        run_id=child_id,
        tenant_id=tenant_id,
        user_id=USER,
        worker_id=f"worker-{uuid.uuid4().hex[:8]}",
        session_factory=SessionLocal,
    )
    from app.agents.goal_db_models import AgentGoalRun

    with SessionLocal() as db:
        child = db.get(AgentGoalRun, child_id)
        child.cost_microunits = PARTIAL_COST
        child.input_tokens = PARTIAL_INPUT
        child.output_tokens = PARTIAL_OUTPUT
        db.commit()

    handshake.write_text(f"{root_id}\n{child_id}\n", encoding="utf-8")
    # Wait to be killed.  No finally, no atexit, no settle.
    time.sleep(300)


if __name__ == "__main__":
    main()
