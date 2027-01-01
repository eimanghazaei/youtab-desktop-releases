"""Real-PostgreSQL ordering and idempotency proofs for contribution batches."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.db.learning_adoption_models import LearningContributionLineage
from app.learning_authority import routes
from app.learning_authority.schemas import CandidateIntakeBody, ContributionBody
from fastapi import HTTPException
from sqlalchemy.orm import Session

from .conftest import SEQUENCE_MIGRATION, registration, service

CONTRIBUTION_IDS = ("zeta", "alpha", "middle")


def _contribution(index: int) -> ContributionBody:
    return ContributionBody(
        contribution_id=CONTRIBUTION_IDS[index],
        source_kind="verified_run",
        source_ref=f"evidence://batch/{index}",
        source_digest=f"{index:064x}",
        epistemic_class="tool_result",
        rights_basis="owner_consent",
        consent_ref=f"consent://batch/{index}",
        authority_ref=f"authority://batch/{index}",
        effective_at=datetime(2026, 9, 10, tzinfo=UTC),
    )


def _candidate():
    return registration("candidate-batching", owner_user="producer").model_copy(
        update={"producer_principal_id": "user:producer"}
    )


ACTOR = {"user_id": "producer", "tenant_id": "tenant-a", "role": "super_admin"}


def _use_test_authority(monkeypatch) -> None:
    monkeypatch.setattr(routes, "_require_producer_database_identity", lambda _session: None)
    monkeypatch.setattr(routes, "_service", service)


def _register(session: Session, *, offset: int, indexes: tuple[int, ...]) -> None:
    routes.register_candidate(
        CandidateIntakeBody(
            candidate=_candidate(),
            contributions=tuple(_contribution(index) for index in indexes),
            contribution_batch_offset=offset,
        ),
        actor=ACTOR,
        _step_up=None,
        session=session,
    )


def _durable_ids(conn: sa.Connection) -> list[str]:
    with Session(bind=conn) as session:
        return [
            row.contribution_id
            for row in session.query(LearningContributionLineage)
            .order_by(LearningContributionLineage.contribution_sequence.asc())
            .all()
        ]


def test_pg_retry_binds_exact_slice_and_rejects_subset_reordered_stale_and_mixed(
    learning_db, monkeypatch
) -> None:
    _engine, conn, _schema = learning_db
    _use_test_authority(monkeypatch)

    with Session(bind=conn) as session:
        _register(session, offset=0, indexes=(0, 1))
        _register(session, offset=0, indexes=(0, 1))

        rejected = (
            (0, (0,), "contribution_batch_idempotency_mismatch"),
            (0, (1,), "contribution_batch_idempotency_mismatch"),
            (0, (1, 0), "contribution_batch_idempotency_mismatch"),
            (1, (1, 2), "contribution_batch_offset_stale_retryable"),
            (0, (0, 2), "contribution_batch_idempotency_mismatch"),
        )
        for offset, indexes, detail in rejected:
            try:
                _register(session, offset=offset, indexes=indexes)
            except HTTPException as exc:
                assert exc.status_code == 409
                assert exc.detail == detail
            else:  # pragma: no cover - fail-closed assertion
                raise AssertionError(f"batch unexpectedly accepted: {offset=} {indexes=}")

    assert _durable_ids(conn) == ["zeta", "alpha"]


def test_pg_concurrent_exact_retries_are_idempotent(learning_db, monkeypatch) -> None:
    engine, conn, schema = learning_db
    _use_test_authority(monkeypatch)
    with Session(bind=conn) as session:
        _register(session, offset=0, indexes=(0,))

    barrier = threading.Barrier(2)

    def submit() -> str:
        with engine.connect() as worker_conn:
            worker_conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
            worker_conn.commit()
            with Session(bind=worker_conn) as session:
                barrier.wait(timeout=5)
                _register(session, offset=1, indexes=(1,))
                return "accepted"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _index: submit(), range(2)))

    assert results == ["accepted", "accepted"]
    assert _durable_ids(conn) == ["zeta", "alpha"]


def test_pg_concurrent_competing_batches_serialize_one_winner(learning_db, monkeypatch) -> None:
    engine, conn, schema = learning_db
    _use_test_authority(monkeypatch)
    with Session(bind=conn) as session:
        _register(session, offset=0, indexes=(0,))

    barrier = threading.Barrier(2)

    def submit(index: int) -> tuple[int, str]:
        with engine.connect() as worker_conn:
            worker_conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
            worker_conn.commit()
            with Session(bind=worker_conn) as session:
                barrier.wait(timeout=5)
                try:
                    _register(session, offset=1, indexes=(index,))
                except HTTPException as exc:
                    assert exc.status_code == 409
                    assert exc.detail in {
                        "contribution_batch_idempotency_mismatch",
                        "contribution_batch_offset_stale_retryable",
                    }
                    return index, "rejected"
                return index, "accepted"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(submit, (1, 2)))

    assert sorted(status for _index, status in results) == ["accepted", "rejected"]
    winner = next(index for index, status in results if status == "accepted")
    assert _durable_ids(conn) == ["zeta", CONTRIBUTION_IDS[winner]]


def test_pg_sequence_migration_backfills_deterministically_and_restores_append_only_trigger(
    postgres_url: str,
) -> None:
    engine = sa.create_engine(postgres_url)
    schema = f"learning_batch_migration_{uuid4().hex}"
    with engine.connect() as conn:
        conn.execute(sa.text(f'CREATE SCHEMA "{schema}"'))
        conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
        conn.execute(
            sa.text(
                "CREATE TABLE learning_contribution_lineage ("
                "contribution_id varchar(96), tenant_id varchar(64) NOT NULL, "
                "candidate_id varchar(96) NOT NULL, contribution_digest varchar(64) NOT NULL "
                "DEFAULT 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', "
                "created_at timestamptz NOT NULL) PARTITION BY LIST (tenant_id)"
            )
        )
        conn.execute(
            sa.text(
                "CREATE TABLE learning_contribution_lineage_tenant_a PARTITION OF "
                "learning_contribution_lineage FOR VALUES IN ('tenant-a')"
            )
        )
        conn.execute(
            sa.text(
                "CREATE TABLE learning_contribution_lineage_tenant_b PARTITION OF "
                "learning_contribution_lineage FOR VALUES IN ('tenant-b')"
            )
        )
        conn.execute(
            sa.text(
                "CREATE FUNCTION reject_lineage_change() RETURNS trigger LANGUAGE plpgsql "
                "AS $$ BEGIN RAISE EXCEPTION 'append_only'; END $$"
            )
        )
        conn.execute(
            sa.text(
                "CREATE TRIGGER learning_contribution_lineage_append_only "
                "BEFORE UPDATE OR DELETE ON learning_contribution_lineage "
                "FOR EACH ROW EXECUTE FUNCTION reject_lineage_change()"
            )
        )
        conn.execute(
            sa.text(
                "INSERT INTO learning_contribution_lineage "
                "(contribution_id, tenant_id, candidate_id, created_at) VALUES "
                "('zeta','tenant-a','candidate-a','2026-01-02T00:00:00Z'),"
                "('beta','tenant-a','candidate-a','2026-01-01T00:00:00Z'),"
                "('alpha','tenant-a','candidate-a','2026-01-01T00:00:00Z'),"
                "(NULL,'tenant-a','candidate-a','2026-01-03T00:00:00Z'),"
                "('first-b','tenant-b','candidate-b','2026-01-01T00:00:00Z'),"
                "('second-b','tenant-b','candidate-b','2026-01-02T00:00:00Z')"
            )
        )
        conn.commit()

        previous = SEQUENCE_MIGRATION.op
        SEQUENCE_MIGRATION.op = Operations(MigrationContext.configure(conn))
        try:
            SEQUENCE_MIGRATION.upgrade()
            conn.commit()
        finally:
            SEQUENCE_MIGRATION.op = previous

        rows = conn.execute(
            sa.text(
                "SELECT contribution_id, contribution_sequence "
                "FROM learning_contribution_lineage WHERE tenant_id='tenant-a' "
                "ORDER BY contribution_sequence"
            )
        ).all()
        assert rows == [("alpha", 0), ("beta", 1), ("zeta", 2), (None, 3)]
        assert conn.execute(
            sa.text(
                "SELECT contribution_sequence FROM learning_contribution_lineage "
                "WHERE tenant_id='tenant-b' ORDER BY contribution_sequence"
            )
        ).scalars().all() == [0, 1]

        with pytest.raises(sa.exc.DBAPIError, match="contribution_sequence_out_of_order"):
            conn.execute(
                sa.text(
                    "INSERT INTO learning_contribution_lineage "
                    "(contribution_id, tenant_id, candidate_id, created_at, "
                    " contribution_sequence, contribution_batch_offset, "
                    " contribution_batch_length, contribution_batch_digest) VALUES "
                    "('gap','tenant-a','candidate-a','2026-01-04T00:00:00Z',9,9,1,"
                    " 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')"
                )
            )
        conn.rollback()

        conn.execute(
            sa.text(
                "INSERT INTO learning_contribution_lineage "
                "(contribution_id, tenant_id, candidate_id, created_at) VALUES "
                "('delta','tenant-a','candidate-a','2026-01-03T00:00:00Z')"
            )
        )
        assert (
            conn.scalar(
                sa.text(
                    "SELECT contribution_sequence FROM learning_contribution_lineage "
                    "WHERE contribution_id='delta'"
                )
            )
            == 4
        )
        conn.commit()

        with pytest.raises(sa.exc.DBAPIError, match="append_only"):
            conn.execute(
                sa.text(
                    "UPDATE learning_contribution_lineage "
                    "SET contribution_sequence=9 WHERE contribution_id='alpha'"
                )
            )
        conn.rollback()

        conn.execute(sa.text("RESET search_path"))
        conn.execute(sa.text(f'DROP SCHEMA "{schema}" CASCADE'))
        conn.commit()
    engine.dispose()
