"""Request-fingerprint contract for engine-delegated Agent runs."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from app.agents import idempotency
from app.agents.idempotency import AgentRunIdempotency, LookupStatus
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


def _digest(**overrides) -> str:
    values = {
        "agent": "researcher",
        "task": "Analyze the evidence",
        "session_id": "session-1",
        "attachments": ["file-1", "file-2"],
        "engine": "amour.v03",
        "goal_mode": True,
        "deterministic": False,
        "skills": ["web", "documents"],
        "extra_effect_fields": {"response_mode": "report"},
    }
    values.update(overrides)
    return idempotency.request_digest(**values)


@pytest.fixture()
def sqlite_store(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    AgentRunIdempotency.__table__.create(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(idempotency, "SessionLocal", factory)
    try:
        yield factory
    finally:
        AgentRunIdempotency.__table__.drop(engine)
        engine.dispose()


@pytest.mark.parametrize(
    ("field", "different"),
    [
        ("agent", "other-agent"),
        ("task", "Different task"),
        ("session_id", "session-2"),
        ("attachments", ["file-2", "file-1"]),
        ("engine", "eco.v01"),
        ("goal_mode", False),
        ("deterministic", True),
        ("skills", ["documents", "web"]),
        ("extra_effect_fields", {"response_mode": "brief"}),
    ],
)
def test_every_effect_relevant_field_changes_the_digest(field, different):
    assert _digest() != _digest(**{field: different})


def test_match_replays_but_mismatch_discloses_no_run_id(sqlite_store):
    digest = _digest()
    reserved = idempotency.reserve_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="client-key",
        digest=digest,
    )
    assert reserved.status is LookupStatus.RESERVED
    assert reserved.reservation_token

    pending = idempotency.lookup_request(
        tenant_id="tenant-1", user_id="user-1", key="client-key", digest=digest
    )
    assert pending == idempotency.RequestLookup(LookupStatus.PENDING)

    finalized = idempotency.finalize_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="client-key",
        digest=digest,
        reservation_token=reserved.reservation_token,
        run_id="run-secret",
    )
    assert (finalized.status, finalized.run_id) == (LookupStatus.MATCH, "run-secret")
    assert (
        idempotency.release_request(
            tenant_id="tenant-1",
            user_id="user-1",
            key="client-key",
            digest=digest,
            reservation_token=reserved.reservation_token,
        ).status
        is LookupStatus.MATCH
    )

    matched = idempotency.lookup_request(
        tenant_id="tenant-1", user_id="user-1", key="client-key", digest=digest
    )
    assert (matched.status, matched.run_id) == (LookupStatus.MATCH, "run-secret")

    mismatched = idempotency.lookup_request(
        tenant_id="tenant-1", user_id="user-1", key="client-key", digest=_digest(task="changed")
    )
    assert mismatched.status is LookupStatus.MISMATCH
    assert mismatched.run_id is None


def test_same_digest_loser_is_pending_and_wrong_token_cannot_finalize(sqlite_store):
    digest = _digest()
    owner = idempotency.reserve_request(
        tenant_id="tenant-1", user_id="user-1", key="key", digest=digest
    )
    observer = idempotency.reserve_request(
        tenant_id="tenant-1", user_id="user-1", key="key", digest=digest
    )
    assert owner.status is LookupStatus.RESERVED
    assert owner.reservation_token
    assert observer == idempotency.RequestLookup(LookupStatus.PENDING)

    refused = idempotency.finalize_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="key",
        digest=digest,
        reservation_token="not-the-owner",
        run_id="same-hypothetical-runtime-run",
    )
    assert refused == idempotency.RequestLookup(LookupStatus.INVALID_RESERVATION)
    assert (
        idempotency.lookup_request(
            tenant_id="tenant-1", user_id="user-1", key="key", digest=digest
        ).status
        is LookupStatus.PENDING
    )

    accepted = idempotency.finalize_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="key",
        digest=digest,
        reservation_token=owner.reservation_token,
        run_id="same-hypothetical-runtime-run",
    )
    assert (accepted.status, accepted.run_id) == (
        LookupStatus.MATCH,
        "same-hypothetical-runtime-run",
    )


def test_pre_dispatch_owner_can_release_but_observer_cannot(sqlite_store):
    digest = _digest()
    owner = idempotency.reserve_request(
        tenant_id="tenant-1", user_id="user-1", key="retry-key", digest=digest
    )
    assert owner.reservation_token is not None
    wrong = idempotency.release_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="retry-key",
        digest=digest,
        reservation_token="not-the-owner",
    )
    assert wrong.status is LookupStatus.INVALID_RESERVATION
    assert (
        idempotency.lookup_request(
            tenant_id="tenant-1", user_id="user-1", key="retry-key", digest=digest
        ).status
        is LookupStatus.PENDING
    )
    released = idempotency.release_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="retry-key",
        digest=digest,
        reservation_token=owner.reservation_token,
    )
    assert released.status is LookupStatus.ABSENT
    assert (
        idempotency.reserve_request(
            tenant_id="tenant-1", user_id="user-1", key="retry-key", digest=digest
        ).status
        is LookupStatus.RESERVED
    )


def test_changed_digest_is_mismatch_before_effect_and_has_no_token(sqlite_store):
    owner = idempotency.reserve_request(
        tenant_id="tenant-1", user_id="user-1", key="key", digest=_digest(task="A")
    )
    contender = idempotency.reserve_request(
        tenant_id="tenant-1", user_id="user-1", key="key", digest=_digest(task="B")
    )
    assert owner.status is LookupStatus.RESERVED
    assert contender.status is LookupStatus.MISMATCH
    assert contender.run_id is None
    assert contender.reservation_token is None


def test_same_tenant_other_principal_is_absent_not_a_replay(sqlite_store):
    idempotency.reserve_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="shared-key",
        digest=_digest(),
    )
    result = idempotency.lookup_request(
        tenant_id="tenant-1", user_id="user-2", key="shared-key", digest=_digest()
    )
    assert result.status is LookupStatus.ABSENT
    assert result.run_id is None


def test_existing_pre_fingerprint_row_is_unknown_and_never_overwritten(sqlite_store):
    scoped = idempotency.principal_key(tenant_id="tenant-1", user_id="user-1", key="legacy-key")
    with sqlite_store() as db:
        db.add(
            AgentRunIdempotency(
                tenant_id="tenant-1",
                key=scoped,
                run_id="legacy-run",
                created_at=idempotency.datetime.now(idempotency.UTC),
            )
        )
        db.commit()

    result = idempotency.reserve_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="legacy-key",
        digest=_digest(),
    )
    assert result.status is LookupStatus.UNKNOWN_LEGACY
    assert result.run_id is None
    with sqlite_store() as db:
        assert db.get(AgentRunIdempotency, ("tenant-1", scoped)).run_id == "legacy-run"


def test_unswept_expired_row_cannot_create_a_post_execution_recording_gap(sqlite_store):
    scoped = idempotency.principal_key(tenant_id="tenant-1", user_id="user-1", key="expired-key")
    with sqlite_store() as db:
        db.add(
            AgentRunIdempotency(
                tenant_id="tenant-1",
                key=scoped,
                run_id="expired-run",
                created_at=idempotency.datetime.now(idempotency.UTC)
                - idempotency.DEFAULT_TTL
                - timedelta(seconds=1),
            )
        )
        db.commit()

    result = idempotency.reserve_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="expired-key",
        digest=_digest(),
    )
    assert result.status is LookupStatus.EXPIRED
    assert result.run_id is None


def test_expired_pending_reservation_stays_durable_and_cannot_finalize(sqlite_store):
    digest = _digest()
    reserved = idempotency.reserve_request(
        tenant_id="tenant-1", user_id="user-1", key="pending-key", digest=digest
    )
    scoped = idempotency.principal_key(tenant_id="tenant-1", user_id="user-1", key="pending-key")
    with sqlite_store() as db:
        authority = db.get(AgentRunIdempotency, ("tenant-1", scoped))
        authority.created_at = (
            idempotency.datetime.now(idempotency.UTC)
            - idempotency.DEFAULT_TTL
            - timedelta(seconds=1)
        )
        db.commit()

    assert (
        idempotency.lookup_request(
            tenant_id="tenant-1", user_id="user-1", key="pending-key", digest=digest
        ).status
        is LookupStatus.EXPIRED
    )
    refused = idempotency.finalize_request(
        tenant_id="tenant-1",
        user_id="user-1",
        key="pending-key",
        digest=digest,
        reservation_token=reserved.reservation_token,
        run_id="ambiguous-runtime-run",
    )
    assert refused.status is LookupStatus.EXPIRED
    assert refused.run_id is None
    with sqlite_store() as db:
        assert db.get(AgentRunIdempotency, ("tenant-1", scoped)).run_id == "pending-runtime-effect"


PG_URL = os.getenv("DATABASE_URL", "")


@pytest.mark.skipif(
    not PG_URL.startswith(("postgresql://", "postgresql+psycopg2://")),
    reason="DATABASE_URL must name real PostgreSQL",
)
def test_concurrent_postgres_reservation_and_finalize_have_one_effect_owner(monkeypatch):
    engine = create_engine(PG_URL)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(idempotency, "SessionLocal", factory)
    AgentRunIdempotency.__table__.create(engine, checkfirst=True)
    tenant = "fingerprint-concurrency-test"
    key = "same-key"
    try:
        with factory() as db:
            db.query(AgentRunIdempotency).filter(AgentRunIdempotency.tenant_id == tenant).delete(
                synchronize_session=False
            )
            db.commit()

        digest = _digest(task="same request")

        def reserve(_candidate):
            return idempotency.reserve_request(
                tenant_id=tenant,
                user_id="user-1",
                key=key,
                digest=digest,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(reserve, range(2)))

        assert {result.status for result in results} == {
            LookupStatus.RESERVED,
            LookupStatus.PENDING,
        }
        assert sum(result.reservation_token is not None for result in results) == 1
        owner = next(result for result in results if result.status is LookupStatus.RESERVED)
        observer = next(result for result in results if result.status is LookupStatus.PENDING)
        assert observer.run_id is None

        runtime_calls = []

        def hypothetical_runtime_call(reservation):
            if reservation.status is not LookupStatus.RESERVED:
                return None
            runtime_calls.append(reservation.reservation_token)
            return "runtime-run-same"

        proposed_runs = [hypothetical_runtime_call(result) for result in results]
        assert proposed_runs.count("runtime-run-same") == 1
        assert len(runtime_calls) == 1

        # Both callers could propose the same hypothetical runtime response,
        # but only the reservation owner is allowed to bind it. The observer
        # must not call the runtime in real wiring; this attempted finalize is
        # adversarial proof that even doing so cannot seize durable authority.
        wrong = idempotency.finalize_request(
            tenant_id=tenant,
            user_id="user-1",
            key=key,
            digest=digest,
            reservation_token="observer-has-no-token",
            run_id="runtime-run-same",
        )
        assert wrong.status is LookupStatus.INVALID_RESERVATION
        assert wrong.run_id is None
        assert (
            idempotency.lookup_request(
                tenant_id=tenant, user_id="user-1", key=key, digest=digest
            ).status
            is LookupStatus.PENDING
        )

        finalized = idempotency.finalize_request(
            tenant_id=tenant,
            user_id="user-1",
            key=key,
            digest=digest,
            reservation_token=owner.reservation_token,
            run_id="runtime-run-same",
        )
        assert (finalized.status, finalized.run_id) == (
            LookupStatus.MATCH,
            "runtime-run-same",
        )
        with factory() as db:
            rows = (
                db.query(AgentRunIdempotency).filter(AgentRunIdempotency.tenant_id == tenant).all()
            )
            assert len(rows) == 3

        with factory() as db:
            db.query(AgentRunIdempotency).filter(AgentRunIdempotency.tenant_id == tenant).delete(
                synchronize_session=False
            )
            db.commit()

        def reserve_different(task):
            return idempotency.reserve_request(
                tenant_id=tenant,
                user_id="user-1",
                key=key,
                digest=_digest(task=task),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            different = list(pool.map(reserve_different, ["request-A", "request-B"]))
        assert {result.status for result in different} == {
            LookupStatus.RESERVED,
            LookupStatus.MISMATCH,
        }
        mismatch = next(result for result in different if result.status is LookupStatus.MISMATCH)
        assert mismatch.run_id is None
        assert mismatch.reservation_token is None
    finally:
        with factory() as db:
            db.query(AgentRunIdempotency).filter(AgentRunIdempotency.tenant_id == tenant).delete(
                synchronize_session=False
            )
            db.commit()
        engine.dispose()
