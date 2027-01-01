"""Dedicated process entrypoint and supervised worker pool for ADR-0068.

Run as ``python -m app.memory_claims.extraction_worker``, mirroring the existing
``memory-maintenance-worker``: its own restricted DB role (the memory maintenance
session), SIGTERM/SIGINT handling and a file-based readiness signal. It is gated
by ``MEMORY_CLAIMS_WORKER_ENABLED`` (default OFF): with the flag off the stages
idle, so deploying the process is safe before the feature is activated.

Production topology (production-evidence blocker 2)
---------------------------------------------------
Each stage runs in its **own set of threads** with independent worker identities,
supervised together by :func:`run_pool`. This is not one sequential loop: a slow
extraction Engine call (seconds) can never starve embedding, reconciliation,
erasure or projection, because those stages advance on their own threads. The
per-stage worker counts (:func:`app.memory_claims.config.worker_topology`) are the
exact topology the production-evidence campaign drives, so the measured
reliability topology equals the deployed one — the campaign imports and runs this
same :func:`run_pool`.

Deferred-job reconciliation (blocker 1)
---------------------------------------
The DEFERRED→QUEUED reconciler (:class:`app.memory_claims.reconcile.ClaimEnqueueReconciler`)
is a first-class stage here. A source deferred under per-tenant backpressure or a
transient enqueue fault is therefore always eventually promoted and extracted;
``DEFERRED`` is never a terminal resting state in the deployed runtime.

Fail-closed readiness (blocker 2 / blocker 3)
---------------------------------------------
Readiness is **earned**, not touched unconditionally. The process signals ready
only after :func:`preflight` proves (a) its restricted DB role can open a session
and run a scoped query, (b) when the feature is enabled, the active embedding
engine is genuinely *semantic* and its model/cache are usable (never a silent hash
fallback), and (c) when projection is enabled, the Qdrant sink builds. A failed
preflight leaves the process unready and, after a bounded window, exits non-zero
so the orchestrator restarts it — a role-broken or hash-only worker never reports
healthy. No provider or model is named here; the Engine is resolved by the Simorgh
router inside the extractor.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import config

logger = logging.getLogger(__name__)

_READY_FILE = os.environ.get("MEMORY_CLAIMS_WORKER_READY_FILE", "/app/youtab-claims-worker-ready")
_POLL_SECONDS = float(os.environ.get("MEMORY_CLAIMS_WORKER_POLL_SECONDS", "2.0"))
_BATCH = int(os.environ.get("MEMORY_CLAIMS_WORKER_BATCH", "16"))
#: Bounded preflight window before the process gives up and exits non-zero.
_PREFLIGHT_ATTEMPTS = int(os.environ.get("MEMORY_CLAIMS_WORKER_PREFLIGHT_ATTEMPTS", "15"))
_PREFLIGHT_BACKOFF_SECONDS = float(
    os.environ.get("MEMORY_CLAIMS_WORKER_PREFLIGHT_BACKOFF_SECONDS", "2.0")
)
#: How long, at most, to wait for a stage thread to finish its current step on drain.
_DRAIN_JOIN_SECONDS = float(os.environ.get("MEMORY_CLAIMS_WORKER_DRAIN_SECONDS", "30.0"))

_STOP = threading.Event()


class WorkerPreflightError(RuntimeError):
    """A required dependency is unusable, so the worker must not report ready."""


def _handle_signal(signum, _frame) -> None:
    logger.info("claims worker: received signal %s, draining", signum)
    _STOP.set()


def _touch_ready() -> None:
    try:
        with open(_READY_FILE, "w", encoding="utf-8") as handle:
            handle.write("ready\n")
    except OSError:
        logger.debug("claims worker: could not write readiness file", exc_info=True)


def _remove_ready() -> None:
    try:
        os.remove(_READY_FILE)
    except OSError:
        pass


def _session_factory():
    from app.db.database import MemoryMaintenanceSessionLocal

    return MemoryMaintenanceSessionLocal


_projection_sink_cache: list = []


def _projection_sink():
    """Lazily build (and cache) the Qdrant claim sink; ``None`` when unavailable.

    Built only when projection is enabled. A build failure (Qdrant unreachable) is
    logged and returns ``None`` so the caller can decide: the runtime loop skips
    delivery this cycle without losing durable outbox intents, while preflight
    treats an unavailable *required* sink as a readiness failure.
    """

    if _projection_sink_cache:
        return _projection_sink_cache[0]
    try:
        from .projection import build_qdrant_claim_sink

        sink = build_qdrant_claim_sink()
    except Exception:  # noqa: BLE001 - a vector-store outage must not crash the worker
        logger.exception("claims worker: could not build Qdrant projection sink; skipping")
        return None
    if sink is not None:
        _projection_sink_cache.append(sink)
    return sink


def preflight(factory):
    """Prove required dependencies are usable; raise otherwise. Returns the sink or None.

    (a) the restricted DB role can open a session and run a scoped query;
    (b) when the feature is enabled, the active embedding engine is semantic (when
        required) and its model/cache actually produce a vector — this is where a
        container missing the embedding model, or a hash-only misconfiguration, is
        caught *before* readiness (blocker 3);
    (c) when projection is enabled, the Qdrant sink builds (blocker 2 — a required
        configured dependency must gate readiness).
    """

    from sqlalchemy import text

    # (a) DB role reachable and usable under the restricted maintenance role.
    with factory() as db:
        db.execute(text("SELECT 1"))

    # (b) Embedding engine usable (and semantic when required). A real one-shot
    # embed forces the model/cache to load, so a worker whose container never
    # received the embedding model fails preflight instead of embedding nothing.
    if config.worker_enabled():
        from .embedding import resolve_claims_engine

        engine = resolve_claims_engine()  # raises NonSemanticEmbeddingError if required+hash
        engine.embed(["memory-claims worker preflight"])

    # (c) Projection dependency (only when the projection feature is on).
    sink = None
    if config.projection_enabled():
        sink = _projection_sink()
        if sink is None:
            raise WorkerPreflightError(
                "MEMORY_CLAIMS_PROJECTION_ENABLED is on but the Qdrant projection "
                "sink could not be built; refusing readiness"
            )
    return sink


@dataclass(frozen=True, slots=True)
class _Stage:
    name: str
    count: int
    enabled: Callable[[], bool]
    # The worker instances are heterogeneous (extraction/embedding/reconcile/…),
    # so the factory and step operate on Any rather than a common Protocol.
    make_worker: Callable[[], Any]
    step: Callable[[Any], bool]


def _build_stages(factory, *, topology: config.WorkerTopology, sink, projection_batch: int):
    from .embedding import ClaimEmbeddingWorker
    from .erasure_worker import ClaimErasureWorker
    from .extraction.worker import ExtractionWorker
    from .projection import ClaimProjectionWorker
    from .reconcile import ClaimEnqueueReconciler

    stages: list[_Stage] = [
        _Stage(
            "extraction",
            topology.extraction,
            config.worker_enabled,
            lambda: ExtractionWorker(factory),
            lambda w: w.run_once() is not None,
        ),
        _Stage(
            "embedding",
            topology.embedding,
            config.worker_enabled,
            lambda: ClaimEmbeddingWorker(factory),
            lambda w: w.process_one() is not None,
        ),
        # Reconciliation shares the worker gate so DEFERRED jobs are promoted
        # whenever the extraction pipeline is live (blocker 1).
        _Stage(
            "reconcile",
            topology.reconcile,
            config.worker_enabled,
            lambda: ClaimEnqueueReconciler(factory),
            lambda w: w.reconcile_once() is not None,
        ),
        # Erasure propagation drains under its own flag so pending forgets still
        # propagate even when live extraction/embedding is paused.
        _Stage(
            "erasure",
            topology.erasure,
            config.erasure_propagation_enabled,
            lambda: ClaimErasureWorker(factory),
            lambda w: w.process_one() is not None,
        ),
    ]
    if sink is not None:
        stages.append(
            _Stage(
                "projection",
                topology.projection,
                config.projection_enabled,
                lambda: ClaimProjectionWorker(factory, sink=sink),
                lambda w: w.deliver_once(projection_batch) > 0,
            )
        )
    return stages


def _stage_loop(stage: _Stage, *, stop: threading.Event, poll_seconds: float) -> None:
    worker = stage.make_worker()
    while not stop.is_set():
        try:
            if not stage.enabled():
                stop.wait(poll_seconds)
                continue
            did_work = bool(stage.step(worker))
        except Exception:  # noqa: BLE001 - one stage's fault must not kill the pool
            logger.exception("claims worker: stage %s step failed; backing off", stage.name)
            stop.wait(poll_seconds)
            continue
        if not did_work:
            stop.wait(poll_seconds)


def run_pool(
    factory,
    *,
    stop: threading.Event,
    topology: config.WorkerTopology | None = None,
    sink=None,
    poll_seconds: float = _POLL_SECONDS,
    projection_batch: int = _BATCH,
) -> list[threading.Thread]:
    """Start the supervised per-stage worker pool; return the started threads.

    The caller owns ``stop`` and joins the returned threads to drain gracefully.
    Each stage runs ``count`` threads, each with an independent worker identity, so
    no stage starves another and bounded concurrency is enforced per stage. Stages
    self-gate on their feature flags every iteration, so a pool started before
    activation simply idles (default-OFF safety). The production-evidence campaign
    drives this exact function, so measured topology == deployed topology.
    """

    topo = topology or config.worker_topology()
    stages = _build_stages(factory, topology=topo, sink=sink, projection_batch=projection_batch)
    threads: list[threading.Thread] = []
    for stage in stages:
        for index in range(stage.count):
            thread = threading.Thread(
                target=_stage_loop,
                args=(stage,),
                kwargs={"stop": stop, "poll_seconds": poll_seconds},
                name=f"claims-{stage.name}-{index}",
                daemon=True,
            )
            thread.start()
            threads.append(thread)
    logger.info(
        "claims worker: pool started (extraction=%s embedding=%s reconcile=%s "
        "erasure=%s projection=%s)",
        topo.extraction,
        topo.embedding,
        topo.reconcile,
        topo.erasure,
        topo.projection if sink is not None else 0,
    )
    return threads


def run() -> int:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    factory = _session_factory()

    # Fail-closed readiness: retry a bounded number of times so a transient DB or
    # Qdrant blip at boot recovers, but a persistent role / dependency / embedding
    # failure exits non-zero rather than reporting a healthy-but-useless worker.
    sink = None
    ready = False
    for attempt in range(1, _PREFLIGHT_ATTEMPTS + 1):
        if _STOP.is_set():
            return 0
        try:
            sink = preflight(factory)
            ready = True
            break
        except Exception as error:  # noqa: BLE001 - preflight decides readiness
            logger.warning(
                "claims worker: preflight attempt %s/%s failed: %s",
                attempt,
                _PREFLIGHT_ATTEMPTS,
                error,
            )
            _STOP.wait(_PREFLIGHT_BACKOFF_SECONDS)
    if not ready:
        logger.error(
            "claims worker: preflight never succeeded after %s attempts; exiting "
            "non-zero so the orchestrator restarts (readiness is NOT signalled)",
            _PREFLIGHT_ATTEMPTS,
        )
        return 1

    threads = run_pool(factory, stop=_STOP, sink=sink)
    _touch_ready()
    logger.info("claims worker: ready (enabled=%s)", config.worker_enabled())
    try:
        while not _STOP.is_set():
            _STOP.wait(_POLL_SECONDS)
    finally:
        _remove_ready()
        for thread in threads:
            thread.join(timeout=_DRAIN_JOIN_SECONDS)
    return 0


if __name__ == "__main__":  # pragma: no cover - process entrypoint
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(run())
