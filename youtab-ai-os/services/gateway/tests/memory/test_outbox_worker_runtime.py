"""WP-12 production outbox supervision is bounded and truthful."""

from __future__ import annotations

import pathlib
import threading
import time
from types import SimpleNamespace

import pytest
from app.memory.config import get_memory_config
from app.memory.outbox_drain import DrainReport
from app.memory.outbox_worker import (
    MemoryOutboxWorker,
    _preflight_qdrant_collections,
    memory_outbox_worker_enabled,
)

REPO = pathlib.Path(__file__).resolve().parents[4]


class ScriptedDrain:
    def __init__(self, reports: list[DrainReport | Exception]) -> None:
        self.reports = list(reports)
        self.calls = 0
        self.called = threading.Event()
        self.unresolved_failures = 0

    def drain_once(
        self, *, batch_size: int, should_stop=None, prefer_retries: bool = False
    ) -> DrainReport:
        assert batch_size > 0
        del prefer_retries
        if should_stop is not None and should_stop():
            return DrainReport()
        self.calls += 1
        self.called.set()
        if not self.reports:
            return DrainReport()
        result = self.reports.pop(0)
        if isinstance(result, Exception):
            self.unresolved_failures = 1
            raise result
        self.unresolved_failures = 1 if result.failed else 0
        return result

    def unresolved_failure_count(self) -> int:
        return self.unresolved_failures


def _wait_until(predicate, *, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("worker did not reach the expected state")
        time.sleep(0.005)


def test_worker_switch_is_explicit_and_invalid_input_fails_startup(monkeypatch) -> None:
    monkeypatch.delenv("MEMORY_OUTBOX_WORKER_ENABLED", raising=False)
    assert memory_outbox_worker_enabled() is False
    monkeypatch.setenv("MEMORY_OUTBOX_WORKER_ENABLED", "1")
    assert memory_outbox_worker_enabled() is True
    monkeypatch.setenv("MEMORY_OUTBOX_WORKER_ENABLED", "sometimes")
    with pytest.raises(ValueError, match="must be a boolean"):
        memory_outbox_worker_enabled()


def test_production_isolates_enabled_worker_and_every_runtime_bound() -> None:
    compose = (REPO / "docker-compose.production.yml").read_text(encoding="utf-8")
    gateway = compose.split("  gateway-api:", 1)[1].split("  memory-maintenance-worker:", 1)[0]
    worker = compose.split("  memory-maintenance-worker:", 1)[1].split("  postgres:", 1)[0]

    assert 'MEMORY_OUTBOX_WORKER_ENABLED: "0"' in gateway
    assert "MEMORY_MAINTENANCE_DATABASE_URL" not in gateway
    assert 'MEMORY_OUTBOX_WORKER_ENABLED: "1"' in worker
    assert "MEMORY_MAINTENANCE_DATABASE_URL:" in worker
    assert "ports:" not in worker
    for name in {
        "MEMORY_OUTBOX_BATCH_SIZE",
        "MEMORY_OUTBOX_BATCHES_PER_CYCLE",
        "MEMORY_OUTBOX_POLL_SECONDS",
        "MEMORY_OUTBOX_BACKOFF_SECONDS",
        "MEMORY_OUTBOX_RETRY_EVERY_CYCLES",
        "MEMORY_OUTBOX_PROVIDER_SECONDS",
        "MEMORY_OUTBOX_DB_STATEMENT_MS",
        "MEMORY_OUTBOX_DB_LOCK_MS",
    }:
        assert f"{name}: ${{{name}:-}}" in worker


def test_startup_preflights_every_governed_collection() -> None:
    config = get_memory_config()

    class Client:
        def __init__(self):
            self.created = []

        def get_collections(self):
            return SimpleNamespace(
                collections=[SimpleNamespace(name=config.qdrant_collection_episodic)]
            )

        def create_collection(self, *, collection_name, vectors_config):
            assert vectors_config.size == config.embedding_dim
            self.created.append(collection_name)

    client = Client()
    ensured = _preflight_qdrant_collections(client, config)

    assert ensured == {
        config.qdrant_collection_episodic,
        config.qdrant_collection_reflective,
    }
    assert client.created == [config.qdrant_collection_reflective]


def test_one_cycle_is_bounded_and_remaining_work_continues_later() -> None:
    drain = ScriptedDrain([DrainReport(upserted=1, batches=1)] * 5)
    worker = MemoryOutboxWorker(
        drain,
        batch_size=2,
        batches_per_cycle=2,
    )

    report = worker._drain_cycle()

    assert drain.calls == 2
    assert report.upserted == 2
    assert drain.reports, "bounded cycle must leave later durable work for continuation"


def test_cycle_exception_is_visible_and_retried_without_thread_fanout() -> None:
    drain = ScriptedDrain([RuntimeError("database unavailable"), DrainReport()])
    worker = MemoryOutboxWorker(
        drain,
        poll_seconds=1,
        backoff_seconds=0,
        batches_per_cycle=1,
    )

    worker.start()
    _wait_until(lambda: worker.snapshot().cycles >= 2)
    assert worker.stop(timeout=1)
    snapshot = worker.snapshot()
    assert snapshot.failed == 1
    assert drain.calls >= 2


def test_shutdown_signal_stops_between_provider_effects_and_closes_client() -> None:
    entered = threading.Event()
    closed = threading.Event()

    class CooperativeDrain:
        def drain_once(self, *, batch_size, should_stop=None):
            del batch_size
            entered.set()
            while should_stop is not None and not should_stop():
                time.sleep(0.005)
            return DrainReport(batches=1)

        def unresolved_failure_count(self):
            return 0

    worker = MemoryOutboxWorker(CooperativeDrain(), close=closed.set)
    worker.start()
    assert entered.wait(1)

    assert worker.stop(timeout=1)
    assert closed.is_set()


@pytest.mark.asyncio
async def test_public_health_refuses_worker_fake_green(monkeypatch) -> None:
    from app.main import app, health
    from app.memory.outbox_worker import MemoryOutboxWorkerSnapshot

    monkeypatch.setenv("MEMORY_OUTBOX_WORKER_ENABLED", "1")

    class SnapshotWorker:
        def __init__(self, snapshot):
            self._snapshot = snapshot

        def snapshot(self):
            return self._snapshot

    starting = MemoryOutboxWorkerSnapshot(False, 0, 0, 0, 0, 0, 0, None)
    monkeypatch.setattr(app.state, "memory_outbox_worker", SnapshotWorker(starting), raising=False)
    response = await health()
    assert response.status_code == 503

    failed = MemoryOutboxWorkerSnapshot(True, 1, 0, 0, 1, 0, 1, "row_delivery_failed")
    app.state.memory_outbox_worker = SnapshotWorker(failed)
    response = await health()
    assert response.status_code == 503

    healthy = MemoryOutboxWorkerSnapshot(True, 1, 1, 0, 0, 0, 0, None)
    app.state.memory_outbox_worker = SnapshotWorker(healthy)
    assert await health() == {"status": "ok", "version": "3.3.0"}
