"""The conserved counter is linearizable.  Proved with real concurrent connections.

A single-connection test proves nothing here.  The property under test is that
two *processes* — two siblings of a delegation tree, which is the whole reason
the counter had to leave Python — cannot both stay inside the grant while jointly
exceeding it.  So every test opens its own engine per worker thread, with
``NullPool`` so no connection is ever shared or recycled between them, releases
them simultaneously through a :class:`threading.Barrier`, and reports each
worker's PostgreSQL backend PID.  The backend PIDs being distinct is what makes
the race real; if they ever collide the test says so and fails rather than
quietly proving nothing.

Positive control: sixteen conserved siblings against a ten-seat grant admit
exactly ten.  Negative control: the WP-10 "fresh budget per child" shape — a
child minted without debiting its parent — lets all sixteen through and the
subtree's authorized total overspends the root, which is exactly the defect the
conserved reserve closes.
"""

from __future__ import annotations

import threading
import uuid

import pytest
import sqlalchemy as sa
from app.agents.goal_db_models import AgentGoalRun
from app.agents.grants import grant_state, reserve_child_share
from app.db.database import SessionLocal, engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from tests.agents.grant_harness import insert_run

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="linearizability is a claim about a real database, not about SQLite",
)

TENANT_PREFIX = "org-grant-linz"
USER = "user-linz"


class _Worker:
    """One worker with a connection nobody else can touch."""

    def __init__(self, name: str) -> None:
        self.name = name
        # A fresh engine, NullPool so the connection is opened for this worker and
        # never handed to another.  Sharing a pool would let two "concurrent"
        # workers serialise on one connection and make the race disappear.
        self.engine = sa.create_engine(
            engine.url.render_as_string(hide_password=False), poolclass=NullPool
        )
        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.backend_pid: int | None = None
        self.won: bool | None = None
        self.error: BaseException | None = None

    def identify(self) -> None:
        with self.session_factory() as db:
            self.backend_pid = int(db.execute(sa.text("SELECT pg_backend_pid()")).scalar_one())

    def dispose(self) -> None:
        self.engine.dispose()


@pytest.fixture()
def tenant(request):
    tenant_id = f"{TENANT_PREFIX}-{uuid.uuid4().hex[:10]}"

    def _cleanup() -> None:
        with SessionLocal() as db:
            # Children first: the parent FK is RESTRICT.
            db.execute(
                sa.delete(AgentGoalRun).where(
                    AgentGoalRun.tenant_id == tenant_id,
                    AgentGoalRun.parent_run_id.is_not(None),
                )
            )
            db.execute(sa.delete(AgentGoalRun).where(AgentGoalRun.tenant_id == tenant_id))
            db.commit()

    request.addfinalizer(_cleanup)
    return tenant_id


def _make_root(tenant_id: str, *, cost: int, inp: int, out: int) -> str:
    return insert_run(
        SessionLocal,
        tenant_id=tenant_id,
        user_id=USER,
        cost_grant=cost,
        input_grant=inp,
        output_grant=out,
    )


def _race(workers: list[_Worker], body) -> None:
    barrier = threading.Barrier(len(workers))

    def _run(worker: _Worker) -> None:
        try:
            worker.identify()
            barrier.wait(timeout=30)
            body(worker)
        except BaseException as exc:
            worker.error = exc

    threads = [threading.Thread(target=_run, args=(w,), name=w.name) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    for w in workers:
        assert w.error is None, f"{w.name} raised {w.error!r}"


def test_two_siblings_race_the_last_unit_and_exactly_one_wins(tenant) -> None:
    """One unit left, two siblings, two connections.  One wins.

    The case a per-process tracker gets wrong: each sibling sees its own zeroed
    counter, both proceed, and the grant funds two workers.
    """

    ledger = insert_run(
        SessionLocal,
        tenant_id=tenant,
        user_id=USER,
        cost_grant=100,
        input_grant=100,
        output_grant=100,
        cost_used=99,
        input_used=99,
        output_used=99,
    )
    left, right = _Worker("sibling-A"), _Worker("sibling-B")

    def _body(worker: _Worker) -> None:
        worker.won = reserve_child_share(
            ledger,
            tenant_id=tenant,
            user_id=USER,
            cost_microunits=1,
            input_tokens=1,
            output_tokens=1,
            session_factory=worker.session_factory,
        )

    try:
        _race([left, right], _body)
        assert left.backend_pid != right.backend_pid, "the race was not real"
        print(f"\npids: A={left.backend_pid} B={right.backend_pid} won: A={left.won} B={right.won}")
        assert [left.won, right.won].count(True) == 1, f"A={left.won} B={right.won}"
        state = grant_state(ledger, tenant_id=tenant, user_id=USER)
        assert state.cost_committed_microunits == 100 and state.cost_remaining_microunits == 0
    finally:
        left.dispose()
        right.dispose()


def test_sixteen_conserved_siblings_admit_exactly_the_seats(tenant) -> None:
    """Sixteen workers, ten seats of grant.  Exactly ten win — the sum invariant.

    Not "each stayed inside its limit", but "together they did not exceed the
    parent's".  This is the positive control: conservation admits exactly the grant.
    """

    units, seats = 16, 10
    ledger = _make_root(tenant, cost=seats, inp=seats, out=seats)
    workers = [_Worker(f"sibling-{i:02d}") for i in range(units)]

    def _body(worker: _Worker) -> None:
        worker.won = reserve_child_share(
            ledger,
            tenant_id=tenant,
            user_id=USER,
            cost_microunits=1,
            input_tokens=1,
            output_tokens=1,
            session_factory=worker.session_factory,
        )

    try:
        _race(workers, _body)
        pids = [w.backend_pid for w in workers]
        assert (
            len(set(pids)) == units
        ), f"expected {units} distinct backends, got {sorted(set(pids))}"
        winners = [w.name for w in workers if w.won]
        print(f"\ndistinct backend pids: {sorted(p for p in pids if p is not None)}")
        print(f"winners ({len(winners)} of {units}): {winners}")
        assert len(winners) == seats, f"{len(winners)} winners for {seats} seats"
        state = grant_state(ledger, tenant_id=tenant, user_id=USER)
        assert state.cost_committed_microunits == seats
        assert state.cost_committed_microunits <= state.cost_grant_microunits
    finally:
        for w in workers:
            w.dispose()


def test_the_unconserved_fresh_budget_variant_overspends_the_grant(tenant) -> None:
    """Negative control: minting a child without debiting the parent overspends.

    This is WP-10's stateless-ceiling shape reproduced deliberately.  Sixteen
    children are created directly, each carrying a full unit of grant, *without*
    reserving anything off the parent.  All sixteen "succeed", the parent's own
    counter never moves, and the subtree's authorized total is sixteen against a
    grant of ten — the exact overspend the conserved reserve refuses.
    """

    seats = 10
    root = _make_root(tenant, cost=seats, inp=seats, out=seats)
    children = 16

    def _mint_fresh(worker: _Worker) -> None:
        # No reserve_child_share, no parent debit: a fresh full allowance per hop.
        insert_run(
            worker.session_factory,
            tenant_id=tenant,
            user_id=USER,
            cost_grant=1,
            input_grant=1,
            output_grant=1,
            parent_run_id=root,
            spawn_depth=1,
            state="queued",
            lease_seconds=None,
        )
        worker.won = True

    workers = [_Worker(f"fresh-{i:02d}") for i in range(children)]
    try:
        _race(workers, _mint_fresh)
        assert all(w.won for w in workers)
        with SessionLocal() as db:
            total_child_grant = int(
                db.execute(
                    sa.select(
                        sa.func.coalesce(sa.func.sum(AgentGoalRun.max_cost_microunits), 0)
                    ).where(AgentGoalRun.tenant_id == tenant, AgentGoalRun.parent_run_id == root)
                ).scalar_one()
            )
        parent_state = grant_state(root, tenant_id=tenant, user_id=USER)
        print(
            f"\nunconserved: {children} children hold {total_child_grant} against a {seats}-unit grant"
        )
        # The defect, made visible: the subtree's authorized total exceeds the root,
        # while the parent's own ledger shows nothing was ever drawn against it.
        assert total_child_grant == children
        assert total_child_grant > parent_state.cost_grant_microunits
        assert parent_state.cost_committed_microunits == 0
    finally:
        for w in workers:
            w.dispose()


def test_a_reservation_is_never_half_applied_across_dimensions(tenant) -> None:
    """Cost, input and output move together or not at all, even while contended.

    All three predicates live in one statement, so there is no window in which a
    concurrent writer sees cost charged and tokens not.  Cost is the binding
    dimension here: only two of six workers can fit.
    """

    # Grant: cost 10 (binds at 2 x 4), tokens generous.
    ledger = _make_root(tenant, cost=10, inp=10_000, out=10_000)
    workers = [_Worker(f"w-{i}") for i in range(6)]

    def _body(worker: _Worker) -> None:
        worker.won = reserve_child_share(
            ledger,
            tenant_id=tenant,
            user_id=USER,
            cost_microunits=4,
            input_tokens=100,
            output_tokens=100,
            session_factory=worker.session_factory,
        )

    try:
        _race(workers, _body)
        winners = [w for w in workers if w.won]
        assert len(winners) == 2, f"10 cost fits two 4-unit shares, got {len(winners)}"
        state = grant_state(ledger, tenant_id=tenant, user_id=USER)
        assert state.cost_committed_microunits == 8
        # The decisive assertion: tokens moved exactly as many times as cost did.
        assert state.input_committed_tokens == 200
        assert state.output_committed_tokens == 200
    finally:
        for w in workers:
            w.dispose()
