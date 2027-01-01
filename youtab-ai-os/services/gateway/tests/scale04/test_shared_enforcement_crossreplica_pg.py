"""SCALE-04 — cross-replica correctness of the shared-durable enforcement counter.

The enforcement substrate (``app.agents.shared_enforcement.counters``) is already
on main and already rewired behind ``SHARED_ENFORCEMENT_BACKEND``. This lane adds
no runtime; it produces the *executable* proof that the on-main primitive holds
its ADR-0046 invariants when the callers run on more than one replica.

Everything load-bearing here is a property of PostgreSQL, not of the Python. The
atomic ``INSERT … ON CONFLICT DO UPDATE … WHERE … RETURNING`` inside
``try_consume`` is linearizable only because a real backend serializes the row
lock across genuinely distinct connections. To simulate *N replicas* faithfully
each worker gets its OWN engine (its own pool, its own connection, its own
PostgreSQL backend process); a ``Barrier`` releases them onto the one contended
row at the same instant, and every proof asserts the workers really were distinct
backends (distinct ``pg_backend_pid()``) so a pool that quietly handed back one
connection cannot pass.

SQLite would serialize every "replica" onto one in-process connection and report
the suite green while proving nothing about replicas, so the suite skips unless a
PostgreSQL DSN is present. CI's ``Backend tests`` job runs ``python -m pytest
tests`` (which recurses into this directory) with ``DATABASE_URL`` pointed at
PostgreSQL, so these proofs execute there with no workflow edit. The
``db-role-acl`` job does NOT run this suite — it collects only ``tests/ops`` and
``tests/db_acl`` — so do not count on it to execute these proofs.

What each test pins:

* ``test_declared_cap_equals_effective_cap_across_replica_counts`` — the Kx-cap
  negative. Running the SAME ``(scope, resource_key, window_key)`` at several
  replica counts, the number of grants NEVER exceeds the declared cap. The
  effective ceiling is the declared ceiling regardless of how many processes
  contend — which is the whole reason the counter is durable rather than
  per-process.
* ``test_one_tenant_cannot_consume_another_tenants_counter`` — ND-09 isolation.
  Tenant A exhausting its counter leaves tenant B's full cap intact, because two
  tenants are two ``resource_key`` values and therefore two rows.
* ``test_no_lost_updates_under_contention`` and
  ``test_two_replicas_on_the_last_unit_exactly_one_wins`` — atomicity /
  linearizability. Under heavy concurrent contention the committed counter equals
  the number of grants exactly (no lost update), and on the final unit exactly one
  replica is admitted.

Single- and few-connection counter-contract properties the concurrency proofs do
not isolate are pinned at the end of the file: rollback / transaction-boundary
correctness, the non-positive-cap contract, window rollover, user- and org-scoped
isolation, and fail-closed rejection of malformed input.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any

import pytest
import sqlalchemy as sa
from app.agents.shared_enforcement.counters import (
    LIVE_WINDOW,
    Outcome,
    try_acquire_slot,
    try_consume,
)
from sqlalchemy.orm import Session, sessionmaker


def _resolve_url() -> str:
    """The PostgreSQL DSN this suite runs against, or ``""`` to skip.

    Prefer a dedicated ``SHARED_ENFORCEMENT_TEST_DATABASE_URL`` (throwaway
    database), then fall back to ``DATABASE_URL`` when it already names a
    PostgreSQL — that is what CI's ``Backend tests`` job sets, so the
    cross-replica proofs execute there automatically. (The ``db-role-acl`` job
    does not run this suite.) A SQLite URL is ignored so the suite skips rather
    than pretending to prove replica behaviour on a serialized in-process
    connection.
    """
    dedicated = os.environ.get("SHARED_ENFORCEMENT_TEST_DATABASE_URL", "")
    if dedicated:
        return dedicated
    fallback = os.environ.get("DATABASE_URL", "")
    return fallback if fallback.startswith("postgresql") else ""


URL = _resolve_url()

pytestmark = pytest.mark.skipif(
    not URL.startswith("postgresql"),
    reason="cross-replica enforcement is PostgreSQL-only; set "
    "SHARED_ENFORCEMENT_TEST_DATABASE_URL (or a postgresql:// DATABASE_URL)",
)

_RATE_SCOPE = "scale04:rate"
_TENANT_SPEND_SCOPE = "scale04:tenant_spend"
_CONC_SCOPE = "scale04:concurrency"


@pytest.fixture(scope="module")
def engine():
    eng = sa.create_engine(URL, future=True)
    # Create the one table from the ORM model so the test schema matches the
    # production create_all path exactly. checkfirst keeps it a no-op when the
    # migration already created it (CI runs against a migrated database).
    from app.agents.shared_enforcement.db_models import SharedEnforcementCounter

    SharedEnforcementCounter.__table__.create(bind=eng, checkfirst=True)
    yield eng
    eng.dispose()


@pytest.fixture(autouse=True)
def _clean(engine):
    """Every test starts and ends with only its own synthetic scopes cleared."""
    scopes = (_RATE_SCOPE, _TENANT_SPEND_SCOPE, _CONC_SCOPE)
    with engine.begin() as conn:
        conn.execute(
            sa.text("DELETE FROM shared_enforcement_counters WHERE scope = ANY(:s)"),
            {"s": list(scopes)},
        )
    yield
    with engine.begin() as conn:
        conn.execute(
            sa.text("DELETE FROM shared_enforcement_counters WHERE scope = ANY(:s)"),
            {"s": list(scopes)},
        )


def _backend_pid(session: Session) -> int:
    return int(session.execute(sa.text("SELECT pg_backend_pid()")).scalar())


def _run_on_independent_replicas(count: int, op: Callable[[Session], Any]) -> list[tuple[Any, int]]:
    """Run ``op(session)`` on ``count`` INDEPENDENT engines, released together.

    Each simulated replica gets its own engine — hence its own pool, connection
    and backend process — so this is genuinely ``count`` processes contending for
    one shared counter row, not ``count`` threads on one connection. The barrier
    maximises overlap on the contended row. Returns ``[(result_or_exc, pid), …]``.
    """
    engines = [sa.create_engine(URL, future=True) for _ in range(count)]
    barrier = threading.Barrier(count)
    results: list[tuple[Any, int]] = [(None, -1)] * count

    def worker(index: int) -> None:
        session = sessionmaker(bind=engines[index], future=True)()
        pid = _backend_pid(session)
        try:
            barrier.wait(timeout=30)
            outcome: Any = op(session)
            session.commit()
        except Exception as exc:  # recorded and asserted on
            session.rollback()
            outcome = exc
        finally:
            results[index] = (outcome, pid)
            session.close()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for eng in engines:
        eng.dispose()
    return results


def _assert_no_worker_raised(results: list[tuple[Any, int]]) -> None:
    """Fail loudly if any replica raised instead of returning an ``Outcome``.

    A worker that raises records the exception in place of a result (see
    ``worker`` above). If a cap-negative proof counted only grants, an excess
    replica that RAISED — a genuine execution failure — would silently be
    mistaken for a valid refusal and the test would pass. Every proof therefore
    asserts this first, so a raised worker is a hard failure rather than an
    uncounted, and the surviving assertions can read ``.outcome`` on real
    ``Outcome`` values only.
    """
    raised = [r for r, _ in results if isinstance(r, BaseException)]
    assert not raised, f"replica(s) raised instead of returning an Outcome: {raised!r}"


def _counter(engine, *, scope: str, resource_key: str, window_key: str) -> int:
    with engine.connect() as conn:
        value = conn.execute(
            sa.text(
                "SELECT counter FROM shared_enforcement_counters "
                "WHERE scope = :s AND resource_key = :r AND window_key = :w"
            ),
            {"s": scope, "r": resource_key, "w": window_key},
        ).scalar()
    return int(value) if value is not None else 0


@pytest.mark.integration
@pytest.mark.parametrize("replicas", [2, 3, 5, 8])
def test_declared_cap_equals_effective_cap_across_replica_counts(engine, replicas: int) -> None:
    """Kx-cap negative: grants never exceed the declared cap, at any replica count.

    The declared cap is fixed; only the number of contending replicas changes.
    If the ceiling were per-process, ``replicas`` copies would admit up to
    ``replicas * cap``. Because the counter is one durable row, the effective cap
    stays equal to the declared cap no matter how many processes push on it.
    """
    declared_cap = 3
    window_key = f"win-{replicas}"
    resource_key = "principal-shared"

    def consume(session: Session) -> Any:
        return try_consume(
            session,
            scope=_RATE_SCOPE,
            resource_key=resource_key,
            window_key=window_key,
            limit=declared_cap,
        )

    results = _run_on_independent_replicas(replicas, consume)
    # No replica may raise: an excess worker must REFUSE with LIMIT_EXCEEDED, not
    # blow up. A raised worker is an execution failure, not valid enforcement.
    _assert_no_worker_raised(results)
    outcomes = [r.outcome for r, _ in results]
    pids = [pid for _, pid in results]

    granted = outcomes.count(Outcome.GRANTED)
    expected_grants = min(declared_cap, replicas)
    assert granted == expected_grants, outcomes
    # The excess replicas each returned LIMIT_EXCEEDED — a real refusal from the
    # primitive — so grants + refusals account for every replica.
    assert outcomes.count(Outcome.LIMIT_EXCEEDED) == replicas - expected_grants, outcomes
    assert granted + outcomes.count(Outcome.LIMIT_EXCEEDED) == replicas, outcomes
    # Every replica really was a distinct PostgreSQL backend process.
    assert len(set(pids)) == replicas, pids
    # The committed counter is exactly the number of grants — never Kx the cap,
    # and never past the declared ceiling.
    effective = _counter(
        engine, scope=_RATE_SCOPE, resource_key=resource_key, window_key=window_key
    )
    assert effective == expected_grants
    assert effective <= declared_cap


@pytest.mark.integration
def test_one_tenant_cannot_consume_another_tenants_counter(engine) -> None:
    """ND-09 isolation: exhausting tenant A leaves tenant B's full cap intact."""
    cap = 2
    window_key = "day-2026-09-04"
    tenant_a = "tenant-a"
    tenant_b = "tenant-b"

    # Tenant A exhausts its daily spend cap across independent replicas.
    def spend_a(session: Session) -> Any:
        return try_consume(
            session,
            scope=_TENANT_SPEND_SCOPE,
            resource_key=tenant_a,
            window_key=window_key,
            limit=cap,
        )

    a_results = _run_on_independent_replicas(cap + 2, spend_a)
    _assert_no_worker_raised(a_results)
    a_outcomes = [r.outcome for r, _ in a_results]
    assert a_outcomes.count(Outcome.GRANTED) == cap, a_outcomes
    # The two excess replicas were REFUSED (LIMIT_EXCEEDED), not failed: grants
    # plus refusals cover every replica that contended for tenant A's row.
    assert a_outcomes.count(Outcome.LIMIT_EXCEEDED) == 2, a_outcomes
    assert (
        _counter(engine, scope=_TENANT_SPEND_SCOPE, resource_key=tenant_a, window_key=window_key)
        == cap
    )

    # Tenant B, a different resource_key and therefore a different row, is
    # untouched: its counter is zero and it can still spend its whole cap.
    assert (
        _counter(engine, scope=_TENANT_SPEND_SCOPE, resource_key=tenant_b, window_key=window_key)
        == 0
    )

    def spend_b(session: Session) -> Any:
        return try_consume(
            session,
            scope=_TENANT_SPEND_SCOPE,
            resource_key=tenant_b,
            window_key=window_key,
            limit=cap,
        )

    b_results = _run_on_independent_replicas(cap, spend_b)
    _assert_no_worker_raised(b_results)
    assert all(r.outcome is Outcome.GRANTED for r, _ in b_results), b_results
    # A's row never moved while B consumed; the two counters are fully disjoint.
    assert (
        _counter(engine, scope=_TENANT_SPEND_SCOPE, resource_key=tenant_a, window_key=window_key)
        == cap
    )
    assert (
        _counter(engine, scope=_TENANT_SPEND_SCOPE, resource_key=tenant_b, window_key=window_key)
        == cap
    )


@pytest.mark.integration
def test_no_lost_updates_under_contention(engine) -> None:
    """Linearizability: the committed counter equals the grants exactly.

    Many replicas each take one unit under a cap high enough to admit them all. A
    lost update (read-modify-write race) would leave the committed counter below
    the number of grants. The atomic conflict-update makes that impossible: the
    counter equals the grant count and equals the replica count.
    """
    replicas = 8
    cap = replicas  # every replica should be admitted
    window_key = "win-nolost"
    resource_key = "principal-nolost"

    def consume(session: Session) -> Any:
        return try_consume(
            session,
            scope=_RATE_SCOPE,
            resource_key=resource_key,
            window_key=window_key,
            limit=cap,
        )

    results = _run_on_independent_replicas(replicas, consume)
    _assert_no_worker_raised(results)
    outcomes = [r.outcome for r, _ in results]
    pids = [pid for _, pid in results]

    granted = outcomes.count(Outcome.GRANTED)
    assert granted == replicas, outcomes
    assert len(set(pids)) == replicas, pids
    # No lost update: durable counter == grants == replicas.
    assert (
        _counter(engine, scope=_RATE_SCOPE, resource_key=resource_key, window_key=window_key)
        == replicas
    )
    # And the RETURNING values the primitive handed each winner are the distinct
    # post-increment totals 1..replicas — a serialization, not overlapping writes.
    granted_totals = sorted(r.current for r, _ in results if r.outcome is Outcome.GRANTED)
    assert granted_totals == list(range(1, replicas + 1)), granted_totals


@pytest.mark.integration
def test_two_replicas_on_the_last_unit_exactly_one_wins(engine) -> None:
    """Atomicity on the final concurrency slot: exactly one replica is admitted."""
    replicas = 8
    resource_key = "pool-last-unit"

    def acquire(session: Session) -> Any:
        # limit=1: only a single live slot exists; all replicas race for it.
        return try_acquire_slot(session, scope=_CONC_SCOPE, resource_key=resource_key, limit=1)

    results = _run_on_independent_replicas(replicas, acquire)
    # No replica may raise: the losers must be REFUSED with AT_CAPACITY, not error
    # out. A raised worker would leave "exactly one GRANTED" true while an
    # execution failure masqueraded as backpressure.
    _assert_no_worker_raised(results)
    outcomes = [r.outcome for r, _ in results]
    pids = [pid for _, pid in results]

    assert outcomes.count(Outcome.GRANTED) == 1, outcomes
    # The rest are retryable backpressure (AT_CAPACITY), never a fabricated grant
    # and never a crash — grant + backpressure account for every replica.
    backpressured = [r for r, _ in results if r.outcome is Outcome.AT_CAPACITY]
    assert len(backpressured) == replicas - 1, outcomes
    assert outcomes.count(Outcome.GRANTED) + len(backpressured) == replicas, outcomes
    assert all(r.retryable and not r.granted for r in backpressured)
    assert len(set(pids)) == replicas, pids
    assert (
        _counter(engine, scope=_CONC_SCOPE, resource_key=resource_key, window_key=LIVE_WINDOW) == 1
    )


# ===========================================================================
# ADR-0046 counter-contract evidence the concurrency proofs above do not isolate
# (rollback / transaction boundary, non-positive caps, window rollover, user- and
# org-scoped isolation, and fail-closed on malformed input). Each is a defined
# property of ``try_consume`` — asserted here on real PostgreSQL, never inferred
# from the SQL — and reuses ``_RATE_SCOPE``, which the autouse ``_clean`` fixture
# truncates before and after every test.
# ===========================================================================


@pytest.mark.integration
def test_a_rolled_back_consume_leaves_the_counter_unchanged(engine) -> None:
    """Transaction boundary / rollback: ``try_consume`` does not commit itself, so
    a caller rollback discards the increment — no phantom consumption, no counter
    corruption. A later committed consume then starts cleanly from 1, proving the
    aborted attempt drew down no capacity (criteria: rollback, txn reset)."""
    maker = sessionmaker(bind=engine, future=True)
    resource_key = "principal-rollback"
    window_key = "win-rollback"

    aborted = maker()
    try:
        first = try_consume(
            aborted, scope=_RATE_SCOPE, resource_key=resource_key, window_key=window_key, limit=5
        )
        assert first.outcome is Outcome.GRANTED and first.current == 1
        aborted.rollback()  # the caller aborts its own transaction
    finally:
        aborted.close()

    # Nothing persisted: the durable counter is still zero.
    assert (
        _counter(engine, scope=_RATE_SCOPE, resource_key=resource_key, window_key=window_key) == 0
    )

    # A fresh, committed consume starts from 1 — the rolled-back attempt is gone.
    committed = maker()
    try:
        second = try_consume(
            committed, scope=_RATE_SCOPE, resource_key=resource_key, window_key=window_key, limit=5
        )
        committed.commit()
    finally:
        committed.close()
    assert second.outcome is Outcome.GRANTED and second.current == 1
    assert (
        _counter(engine, scope=_RATE_SCOPE, resource_key=resource_key, window_key=window_key) == 1
    )


@pytest.mark.integration
def test_zero_and_negative_limits_grant_nothing(engine) -> None:
    """Non-positive caps have a defined contract: a limit of 0 (or negative) can
    never fit ``amount`` (>= 1), so the consume refuses with LIMIT_EXCEEDED and
    writes no row — a limit of zero blocks everything (criterion: zero/negative)."""
    maker = sessionmaker(bind=engine, future=True)
    for limit, resource_key in ((0, "principal-cap0"), (-5, "principal-capneg")):
        session = maker()
        try:
            result = try_consume(
                session,
                scope=_RATE_SCOPE,
                resource_key=resource_key,
                window_key="win-caps",
                limit=limit,
            )
            session.commit()
        finally:
            session.close()
        assert result.outcome is Outcome.LIMIT_EXCEEDED, (limit, result)
        assert not result.granted
        assert (
            _counter(engine, scope=_RATE_SCOPE, resource_key=resource_key, window_key="win-caps")
            == 0
        )


@pytest.mark.integration
def test_a_new_window_starts_from_zero_after_a_full_window(engine) -> None:
    """Window rollover: a full window does not bleed into the next. The next
    window is a different ``window_key`` — a different row — and starts from zero
    regardless of the prior window's state (criterion: boundary/window rollover)."""
    maker = sessionmaker(bind=engine, future=True)
    resource_key = "principal-window"
    cap = 2

    def fill(window_key: str) -> list[Outcome]:
        outcomes: list[Outcome] = []
        for _ in range(cap + 1):
            session = maker()
            try:
                outcomes.append(
                    try_consume(
                        session,
                        scope=_RATE_SCOPE,
                        resource_key=resource_key,
                        window_key=window_key,
                        limit=cap,
                    ).outcome
                )
                session.commit()
            finally:
                session.close()
        return outcomes

    first = fill("win-A")
    assert first.count(Outcome.GRANTED) == cap
    assert first.count(Outcome.LIMIT_EXCEEDED) == 1
    # Rollover: the next window is a fresh row at zero, untouched by the full one.
    assert _counter(engine, scope=_RATE_SCOPE, resource_key=resource_key, window_key="win-B") == 0
    second = fill("win-B")
    assert second.count(Outcome.GRANTED) == cap
    # The prior window's committed total is unchanged by the new window's activity.
    assert _counter(engine, scope=_RATE_SCOPE, resource_key=resource_key, window_key="win-A") == cap


@pytest.mark.integration
def test_user_and_org_scoped_counters_are_isolated(engine) -> None:
    """User- and org-scoped limits are distinct ``resource_key`` rows: exhausting
    one principal never draws down a sibling user's allowance (same org) or a
    different org's allowance (criteria: user-scope, org-scope isolation)."""
    maker = sessionmaker(bind=engine, future=True)
    cap = 2
    window_key = "win-scope"

    def consume(resource_key: str) -> Outcome:
        session = maker()
        try:
            outcome = try_consume(
                session,
                scope=_RATE_SCOPE,
                resource_key=resource_key,
                window_key=window_key,
                limit=cap,
            ).outcome
            session.commit()
            return outcome
        finally:
            session.close()

    # Exhaust org O1 / user U1.
    assert consume("org:O1:user:U1") is Outcome.GRANTED
    assert consume("org:O1:user:U1") is Outcome.GRANTED
    assert consume("org:O1:user:U1") is Outcome.LIMIT_EXCEEDED  # cap reached
    # A sibling USER in the same org is unaffected (user-scoped isolation).
    assert consume("org:O1:user:U2") is Outcome.GRANTED
    # A different ORG is unaffected (org-scoped isolation).
    assert consume("org:O2:user:U1") is Outcome.GRANTED

    assert (
        _counter(engine, scope=_RATE_SCOPE, resource_key="org:O1:user:U1", window_key=window_key)
        == cap
    )
    assert (
        _counter(engine, scope=_RATE_SCOPE, resource_key="org:O1:user:U2", window_key=window_key)
        == 1
    )
    assert (
        _counter(engine, scope=_RATE_SCOPE, resource_key="org:O2:user:U1", window_key=window_key)
        == 1
    )


@pytest.mark.integration
def test_a_non_positive_amount_is_rejected_fail_closed(engine) -> None:
    """Malformed input fails closed: a non-positive ``amount`` is a caller error
    the primitive rejects with ValueError rather than silently granting or writing
    a row (criterion: malformed/invalid request fails closed)."""
    maker = sessionmaker(bind=engine, future=True)
    for bad in (0, -1, -100):
        session = maker()
        try:
            with pytest.raises(ValueError):
                try_consume(
                    session,
                    scope=_RATE_SCOPE,
                    resource_key="principal-amt",
                    window_key="win-amt",
                    limit=5,
                    amount=bad,
                )
            session.rollback()
        finally:
            session.close()
    assert (
        _counter(engine, scope=_RATE_SCOPE, resource_key="principal-amt", window_key="win-amt") == 0
    )
