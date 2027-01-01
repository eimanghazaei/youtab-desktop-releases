"""Supervised production loop for durable Memory-to-Qdrant convergence."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass

from app.memory.config import MemoryConfig, get_memory_config
from app.memory.limits import (
    MAX_MEMORY_OUTBOX_BACKOFF_SECONDS,
    MAX_MEMORY_OUTBOX_BATCH_SIZE,
    MAX_MEMORY_OUTBOX_BATCHES_PER_CYCLE,
    MAX_MEMORY_OUTBOX_POLL_SECONDS,
    MAX_MEMORY_OUTBOX_PROVIDER_SECONDS,
    MAX_MEMORY_OUTBOX_RETRY_EVERY_CYCLES,
)
from app.memory.outbox_drain import DrainReport, OutboxDrain

log = logging.getLogger(__name__)


def memory_outbox_worker_enabled() -> bool:
    """Resolve the explicit runtime switch; invalid values fail startup."""

    raw = os.getenv("MEMORY_OUTBOX_WORKER_ENABLED", "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError("MEMORY_OUTBOX_WORKER_ENABLED must be a boolean")


@dataclass(frozen=True, slots=True)
class MemoryOutboxWorkerSnapshot:
    running: bool
    cycles: int
    upserted: int
    deleted: int
    failed: int
    refused: int
    unresolved_failures: int
    last_error: str | None


class MemoryOutboxWorker:
    """One daemon thread that retries durable rows without hidden fan-out."""

    def __init__(
        self,
        drain: OutboxDrain,
        *,
        batch_size: int = MAX_MEMORY_OUTBOX_BATCH_SIZE,
        batches_per_cycle: int = MAX_MEMORY_OUTBOX_BATCHES_PER_CYCLE,
        poll_seconds: int = MAX_MEMORY_OUTBOX_POLL_SECONDS,
        backoff_seconds: int = MAX_MEMORY_OUTBOX_BACKOFF_SECONDS,
        close: Callable[[], object] | None = None,
    ) -> None:
        self._drain = drain
        self._batch_size = batch_size
        self._batches_per_cycle = batches_per_cycle
        self._poll_seconds = poll_seconds
        self._backoff_seconds = backoff_seconds
        self._close = close
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._cycles = 0
        self._upserted = 0
        self._deleted = 0
        self._failed = 0
        self._refused = 0
        self._unresolved_failures = 0
        self._last_error: str | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Memory outbox worker has already been started")
        self._thread = threading.Thread(
            target=self._run,
            name="memory-outbox-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout: float | None = None) -> bool:
        self._stop.set()
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def snapshot(self) -> MemoryOutboxWorkerSnapshot:
        with self._state_lock:
            thread = self._thread
            return MemoryOutboxWorkerSnapshot(
                running=thread is not None and thread.is_alive(),
                cycles=self._cycles,
                upserted=self._upserted,
                deleted=self._deleted,
                failed=self._failed,
                refused=self._refused,
                unresolved_failures=self._unresolved_failures,
                last_error=self._last_error,
            )

    def _record(
        self,
        report: DrainReport,
        error: str | None,
        unresolved_failures: int,
    ) -> None:
        with self._state_lock:
            self._cycles += 1
            self._upserted += report.upserted
            self._deleted += report.deleted
            self._failed += report.failed
            self._refused += report.refused
            self._unresolved_failures = unresolved_failures
            self._last_error = error

    def _drain_cycle(self, *, prefer_retries: bool = False) -> DrainReport:
        total = DrainReport()
        for _ in range(self._batches_per_cycle):
            batch = self._drain.drain_once(
                batch_size=self._batch_size,
                should_stop=self._stop.is_set,
                prefer_retries=prefer_retries,
            )
            total.merge(batch)
            if batch.batches == 0 or batch.failed:
                break
        return total

    def _run(self) -> None:
        try:
            first_cycle = True
            cycle_number = 0
            while not self._stop.is_set():
                cycle_number += 1
                error: str | None = None
                try:
                    # Readiness gets one bounded real delivery attempt instead
                    # of a synthetic thread-start green. Later cycles use the
                    # configured batch budget and continuation.
                    if first_cycle:
                        report = self._drain.drain_once(
                            batch_size=1,
                            should_stop=self._stop.is_set,
                        )
                        first_cycle = False
                    else:
                        report = self._drain_cycle(
                            prefer_retries=(
                                cycle_number % MAX_MEMORY_OUTBOX_RETRY_EVERY_CYCLES == 0
                            )
                        )
                except Exception as exc:  # supervised retry boundary
                    report = DrainReport(failed=1)
                    error = type(exc).__name__
                    log.error(
                        "Memory outbox cycle failed; durable rows remain pending error_type=%s",
                        error,
                    )
                else:
                    if report.failed:
                        error = "row_delivery_failed"
                    if report.upserted or report.deleted or report.failed or report.refused:
                        log.info(
                            "Memory outbox cycle upserted=%s deleted=%s refused=%s failed=%s batches=%s",
                            report.upserted,
                            report.deleted,
                            report.refused,
                            report.failed,
                            report.batches,
                        )
                try:
                    unresolved_failures = self._drain.unresolved_failure_count()
                except Exception as exc:  # the health truth query is itself required
                    unresolved_failures = 1
                    error = "failure_state_unavailable"
                    log.error(
                        "Memory outbox unresolved-failure query failed error_type=%s",
                        type(exc).__name__,
                    )
                if unresolved_failures and error is None:
                    error = "row_delivery_pending"
                self._record(report, error, unresolved_failures)
                delay = self._backoff_seconds if error else self._poll_seconds
                self._stop.wait(delay)
        finally:
            if self._close is not None:
                try:
                    self._close()
                except Exception:  # shutdown remains best effort
                    log.exception("Memory outbox provider close failed")


def build_memory_outbox_worker() -> MemoryOutboxWorker:
    """Build the production worker from server-owned configuration."""

    from app.core.settings import get_settings
    from qdrant_client import QdrantClient

    settings = get_settings()
    settings.assert_memory_maintenance_configured()
    from app.security.outbound_url import pin_local_inference_url
    from pathlib import Path
    target=pin_local_inference_url(settings.qdrant_url,allowed_origins=settings.qdrant_url.rstrip("/"))
    key_path=os.environ.get("QDRANT_API_KEY_FILE","")
    key=Path(key_path).read_text(encoding="utf-8").strip() if key_path else os.environ.get("QDRANT_API_KEY","")
    if len(key)>4096 or "\n" in key or "\r" in key:
        raise ValueError("local_vector_credentials_invalid")
    client = QdrantClient(
        url=target.connect_url, api_key=key or None,
        metadata={"Host":target.host_header},trust_env=False,
        timeout=MAX_MEMORY_OUTBOX_PROVIDER_SECONDS,
    )
    config = get_memory_config()
    ensured = _preflight_qdrant_collections(client, config)
    return MemoryOutboxWorker(
        OutboxDrain(client, config=config, ensured_collections=ensured),
        close=client.close,
    )


def _preflight_qdrant_collections(client: object, config: MemoryConfig) -> set[str]:
    """Make collection setup a startup concern, not part of a stoppable row.

    QdrantClient is lazy. The real list/create calls both fail candidate startup
    when the backend is unavailable and guarantee that each worker row performs
    only one bounded provider operation (upsert or delete). Therefore the
    shutdown join bound is one provider timeout plus its fixed grace, rather
    than a chain of collection checks followed by an effect.
    """

    from qdrant_client.models import Distance, VectorParams

    listing = client.get_collections()  # type: ignore[attr-defined]
    existing = {item.name for item in listing.collections}
    required = {
        config.qdrant_collection_episodic,
        config.qdrant_collection_reflective,
    }
    for collection in sorted(required - existing):
        client.create_collection(  # type: ignore[attr-defined]
            collection_name=collection,
            vectors_config=VectorParams(size=config.embedding_dim, distance=Distance.COSINE),
        )
    return required


__all__ = [
    "MemoryOutboxWorker",
    "MemoryOutboxWorkerSnapshot",
    "_preflight_qdrant_collections",
    "build_memory_outbox_worker",
    "memory_outbox_worker_enabled",
]
