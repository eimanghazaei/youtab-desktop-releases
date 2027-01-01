"""Measured, exact-SHA performance evidence for the WP-13 authority boundary."""

from __future__ import annotations

import json
import os
import re
import time
import tracemalloc
from pathlib import Path

import sqlalchemy as sa
from app.learning_authority.contracts import semantic_digest
from sqlalchemy.orm import Session

from .conftest import (
    adopt_request,
    binding,
    evaluate_and_authorize,
    policy,
    registration,
    service,
)

SAMPLES = 24
PG_RESOURCE_COLUMNS = ("blks_read", "blks_hit", "temp_bytes", "xact_commit", "xact_rollback")


def _percentile(values: list[float], percentile: int) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, (len(ordered) * percentile + 99) // 100 - 1))
    return round(ordered[index], 3)


def _summary(values: list[float]) -> dict[str, float | int]:
    return {
        "samples": len(values),
        "p50_ms": _percentile(values, 50),
        "p95_ms": _percentile(values, 95),
        "p99_ms": _percentile(values, 99),
        "max_ms": round(max(values), 3),
    }


def test_pg_learning_adoption_latency_resource_and_continuation_evidence(
    learning_db: tuple[sa.Engine, sa.Connection, str],
) -> None:
    """Measure real PostgreSQL work without turning a first-window budget into a ceiling."""

    _engine, conn, _schema = learning_db
    session = Session(bind=conn, join_transaction_mode="create_savepoint")
    write_ms: list[float] = []
    read_ms: list[float] = []
    validation_ms: list[float] = []
    tracemalloc.start()
    pg_before_row = conn.execute(
        sa.text(
            "SELECT blks_read, blks_hit, temp_bytes, xact_commit, xact_rollback "
            "FROM pg_stat_database WHERE datname = current_database()"
        )
    ).one()
    pg_before = dict(zip(PG_RESOURCE_COLUMNS, map(int, pg_before_row), strict=True))
    started = time.perf_counter()
    try:
        for index in range(SAMPLES):
            candidate_id = f"performance-candidate-{index}"
            binding_key = f"performance-binding-{index}"
            authority = service(session)
            authority.register_candidate(registration(candidate_id))

            validation_started = time.perf_counter()
            authority, eligibility_id = evaluate_and_authorize(session, candidate_id)
            validation_ms.append((time.perf_counter() - validation_started) * 1000)

            write_started = time.perf_counter()
            authority.adopt(
                adopt_request(
                    candidate_id,
                    eligibility_id,
                    event_id=f"performance-event-{index}",
                    key=binding_key,
                ),
                policy(),
            )
            session.flush()
            write_ms.append((time.perf_counter() - write_started) * 1000)

            read_started = time.perf_counter()
            resolved = authority.resolve_binding(binding(key=binding_key))
            read_ms.append((time.perf_counter() - read_started) * 1000)
            assert resolved.candidate_id == candidate_id

        session.flush()
        elapsed_ms = (time.perf_counter() - started) * 1000
        _current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        pg_after_row = conn.execute(
            sa.text(
                "SELECT blks_read, blks_hit, temp_bytes, xact_commit, xact_rollback "
                "FROM pg_stat_database WHERE datname = current_database()"
            )
        ).one()
        pg_after = dict(zip(PG_RESOURCE_COLUMNS, map(int, pg_after_row), strict=True))
        pg_resource_delta = {
            key: max(0, pg_after[key] - pg_before[key]) for key in PG_RESOURCE_COLUMNS
        }
        transaction_rows = conn.execute(
            sa.text(
                "SELECT COALESCE(sum(n_tup_ins),0), COALESCE(sum(n_tup_upd),0), "
                "COALESCE(sum(n_tup_del),0) FROM pg_stat_xact_user_tables "
                "WHERE relname LIKE 'learning_%'"
            )
        ).one()
        counts = {
            table: int(session.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar_one())
            for table in (
                "learning_candidates",
                "learning_evidence",
                "learning_evaluations",
                "learning_eligibility_receipts",
                "learning_adoption_events",
                "learning_adoption_streams",
            )
        }
        assert counts == {table: SAMPLES for table in counts}

        exact_sha = os.environ.get("EVIDENCE_SHA", "")
        assert re.fullmatch(r"[0-9a-f]{40}", exact_sha)
        resolved_binding_keys: set[str] = set()
        expected_binding_keys = {f"performance-binding-{index}" for index in range(SAMPLES)}
        for binding_key in expected_binding_keys:
            authority = service(session)
            authority.resolve_binding(binding(key=binding_key))
            resolved_binding_keys.add(binding_key)
        assert resolved_binding_keys == expected_binding_keys

        report = {
            "schema": "learning-adoption-performance/v1",
            "exact_source_sha": exact_sha,
            "backend": "postgresql",
            "sample_count": SAMPLES,
            "adoption_write": _summary(write_ms),
            "binding_read": _summary(read_ms),
            "evidence_validation": _summary(validation_ms),
            "resource": {
                "elapsed_ms": round(elapsed_ms, 3),
                "peak_python_bytes": peak_bytes,
                "rows": counts,
                "rows_per_successful_adoption": sum(counts.values()) / SAMPLES,
                "postgresql_stat_delta": pg_resource_delta,
                "postgresql_transaction_rows": {
                    "inserted": int(transaction_rows[0]),
                    "updated": int(transaction_rows[1]),
                    "deleted": int(transaction_rows[2]),
                },
            },
            "reachability": {
                "expected_bindings": len(expected_binding_keys),
                "resolved_bindings": len(resolved_binding_keys),
            },
            "contention_proof_node": (
                "tests/learning_adoption/test_learning_adoption_pg.py::"
                "test_pg_concurrent_adoption_has_one_binding_winner_and_retains_history"
            ),
            "continuation_proof_node": (
                "tests/learning_adoption/test_learning_continuation_pg.py::"
                "test_pg_learning_continuation_survives_real_process_crash_and_restart"
            ),
            "report_digest": "",
        }
        report["report_digest"] = semantic_digest(
            {key: value for key, value in report.items() if key != "report_digest"}
        )
        output = Path(os.environ["LEARNING_ADOPTION_PERFORMANCE_REPORT"])
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        tracemalloc.stop()
        session.close()
