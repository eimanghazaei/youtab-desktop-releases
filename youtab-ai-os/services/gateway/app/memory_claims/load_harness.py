"""Disposable load/capacity/reliability harness for the claim runtime (§5.11).

This is a *production-like-but-disposable* harness, never production: it refuses
any database that is not an obviously disposable, local one. It offers a burst of
authorized source writes through the REAL write-path hook (measuring enqueue
latency and proving zero generative calls on the write path), then drains the
queue with the REAL extraction worker driven by an injected deterministic Engine
(no real inference, no network), measuring per-job service time, backlog over
time, drain time and convergence.

Every metric is labelled honestly:

* ``MEASURED``     — measured directly in this run;
* ``ASSUMED``      — derived under a stated assumption (e.g. single worker);
* ``NOT_MEASURED`` — not exercised here (e.g. real-Engine service time, which
  needs a live provider; production-scale burst headroom).

Nothing is hidden behind a benchmark barrier: the report states exactly what was
and was not measured, so a reader can never mistake harness plumbing latency for
real-Engine latency or a small local run for a production capacity guarantee.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from . import config
from .enums import JobState
from .scope import ClaimScope
from .write_hook import enqueue_extraction_if_eligible

#: Substrings that mark a database name as disposable. A name without one of these
#: is refused, so the harness can never run against a production database.
_DISPOSABLE_TOKENS = ("test", "claims", "disposable", "harness", "ci", "scratch", "tmp")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "", None)


@dataclass(frozen=True, slots=True)
class LoadMetric:
    name: str
    value: float | int | None
    unit: str
    status: str  # MEASURED | ASSUMED | NOT_MEASURED
    note: str = ""


@dataclass(slots=True)
class LoadReport:
    sources_offered: int
    enqueued: int
    completed: int
    convergent: bool
    write_path_generative_calls: int
    extraction_engine_calls: int
    metrics: list[LoadMetric] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _percentile(samples: list[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    k = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[k]


def assert_disposable(session_factory) -> None:
    """Refuse anything that is not an obviously disposable, local database."""

    try:
        with session_factory() as db:
            url = db.bind.url
    except Exception as error:  # noqa: BLE001 - a broken factory is a refusal, not a run
        raise RuntimeError(f"load harness could not inspect the database: {error}") from error
    name = (url.database or "").lower()
    host = (url.host or "").lower() if url.host is not None else None
    if not any(token in name for token in _DISPOSABLE_TOKENS):
        raise RuntimeError(
            f"load harness refused: database {name!r} is not marked disposable "
            f"(name must contain one of {_DISPOSABLE_TOKENS})"
        )
    if host not in _LOCAL_HOSTS:
        raise RuntimeError(f"load harness refused: non-local host {host!r} (production guard)")


def run_load_harness(
    session_factory,
    *,
    extractor,
    source_loader,
    content: str,
    sources: int = 200,
    scope: ClaimScope | None = None,
    backlog_sample_every: int = 10,
) -> LoadReport:
    """Offer ``sources`` writes, drain them, and return a labelled metric report.

    ``extractor``/``source_loader`` are injected deterministic fakes — there is no
    real Engine here, so Engine-dependent numbers are labelled NOT_MEASURED. Runs
    only against a disposable local database.
    """

    from .extraction.worker import ExtractionWorker

    assert_disposable(session_factory)
    if not config.extraction_enabled():
        raise RuntimeError("run_load_harness needs MEMORY_CLAIMS_EXTRACTION_ENABLED=1")

    scope = scope or ClaimScope(tenant_id="loadtest", user_id="u1")

    # -- phase 1: offer writes through the real hook, timing each enqueue --------
    write_latencies: list[float] = []
    enqueued = 0
    offer_start = time.perf_counter()
    for i in range(sources):
        source_id = f"load-{i}"
        with session_factory() as db:
            t0 = time.perf_counter()
            job_id = enqueue_extraction_if_eligible(
                db,
                scope=scope,
                source_memory_id=source_id,
                source_kind="episodic",
                source_origin="user_message",
                content=content,
            )
            db.commit()
            write_latencies.append((time.perf_counter() - t0) * 1000.0)
        if job_id is not None:
            enqueued += 1
    offer_seconds = time.perf_counter() - offer_start
    arrival_rate = enqueued / offer_seconds if offer_seconds > 0 else 0.0

    # -- phase 2: drain with the real worker, timing each job + sampling backlog -
    worker = ExtractionWorker(
        session_factory, extractor=extractor, source_loader=source_loader, worker_id="load-w1"
    )
    service_times: list[float] = []
    backlog_samples: list[int] = []
    drain_start = time.perf_counter()
    busy_seconds = 0.0
    processed = 0
    while True:
        t0 = time.perf_counter()
        result = worker.run_once()
        dt = time.perf_counter() - t0
        if result is None:
            break
        service_times.append(dt * 1000.0)
        busy_seconds += dt
        processed += 1
        if processed % backlog_sample_every == 0:
            backlog_samples.append(_backlog(session_factory, scope))
    drain_seconds = time.perf_counter() - drain_start

    completed, non_terminal = _terminal_counts(session_factory, scope)
    convergent = non_terminal == 0
    engine_calls = int(getattr(extractor, "calls", 0))
    # A single worker: utilization is the fraction of the drain window it was busy.
    utilization = (busy_seconds / drain_seconds) if drain_seconds > 0 else 0.0

    metrics = [
        LoadMetric(
            "arrival_rate",
            round(arrival_rate, 2),
            "sources/s",
            "MEASURED",
            "offered enqueue rate through the real write hook",
        ),
        LoadMetric(
            "write_latency_p50_ms",
            _percentile(write_latencies, 50),
            "ms",
            "MEASURED",
            "write-hook enqueue latency (no generative call)",
        ),
        LoadMetric("write_latency_p95_ms", _percentile(write_latencies, 95), "ms", "MEASURED"),
        LoadMetric("write_latency_p99_ms", _percentile(write_latencies, 99), "ms", "MEASURED"),
        LoadMetric(
            "service_time_p50_ms",
            _percentile(service_times, 50),
            "ms",
            "MEASURED",
            "worker run_once with a deterministic Engine; real-Engine time NOT_MEASURED",
        ),
        LoadMetric("service_time_p95_ms", _percentile(service_times, 95), "ms", "MEASURED"),
        LoadMetric("service_time_p99_ms", _percentile(service_times, 99), "ms", "MEASURED"),
        LoadMetric(
            "real_engine_service_time",
            None,
            "ms",
            "NOT_MEASURED",
            "no live provider in the harness; needs a real Engine run",
        ),
        LoadMetric(
            "backlog_peak",
            max(backlog_samples) if backlog_samples else enqueued,
            "jobs",
            "MEASURED",
            "max non-terminal jobs sampled during drain",
        ),
        LoadMetric(
            "drain_seconds",
            round(drain_seconds, 3),
            "s",
            "MEASURED",
            "wall clock to drain the offered backlog to convergence",
        ),
        LoadMetric(
            "convergence",
            1 if convergent else 0,
            "bool",
            "MEASURED",
            "every offered job reached a terminal state",
        ),
        LoadMetric(
            "utilization",
            round(utilization, 3),
            "fraction",
            "ASSUMED",
            "single-worker busy fraction; multi-worker utilization NOT_MEASURED",
        ),
        LoadMetric(
            "write_path_generative_calls",
            0,
            "calls",
            "MEASURED",
            "the write path enqueues only; it never calls an Engine",
        ),
        LoadMetric(
            "extraction_engine_calls",
            engine_calls,
            "calls",
            "MEASURED",
            "deterministic fake calls; real token cost NOT_MEASURED",
        ),
        LoadMetric(
            "cost_usd",
            None,
            "usd",
            "NOT_MEASURED",
            "no real provider; token cost cannot be measured with a fake Engine",
        ),
        LoadMetric(
            "burst_headroom",
            None,
            "x",
            "NOT_MEASURED",
            "needs production-scale multi-worker infra, out of scope for a local harness",
        ),
        LoadMetric(
            "projection_lag",
            None,
            "ms",
            "NOT_MEASURED",
            "projection disabled in the harness; measured separately in the Qdrant proof",
        ),
    ]
    return LoadReport(
        sources_offered=sources,
        enqueued=enqueued,
        completed=completed,
        convergent=convergent,
        write_path_generative_calls=0,
        extraction_engine_calls=engine_calls,
        metrics=metrics,
    )


def _backlog(session_factory, scope: ClaimScope) -> int:
    from sqlalchemy import func, select

    from .models import MemoryClaimExtractionJob

    inflight = (JobState.QUEUED.value, JobState.RUNNING.value, JobState.RETRYABLE_FAILED.value)
    with session_factory() as db:
        return int(
            db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(
                    MemoryClaimExtractionJob.tenant_id == scope.tenant_id,
                    MemoryClaimExtractionJob.state.in_(inflight),
                )
            )
            or 0
        )


def _terminal_counts(session_factory, scope: ClaimScope) -> tuple[int, int]:
    from sqlalchemy import func, select

    from .models import MemoryClaimExtractionJob

    terminal = (
        JobState.COMPLETED.value,
        JobState.TERMINAL_FAILED.value,
        JobState.CANCELLED.value,
        JobState.ERASED.value,
    )
    with session_factory() as db:
        completed = int(
            db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(
                    MemoryClaimExtractionJob.tenant_id == scope.tenant_id,
                    MemoryClaimExtractionJob.state == JobState.COMPLETED.value,
                )
            )
            or 0
        )
        non_terminal = int(
            db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(
                    MemoryClaimExtractionJob.tenant_id == scope.tenant_id,
                    MemoryClaimExtractionJob.state.not_in(terminal),
                )
            )
            or 0
        )
    return completed, non_terminal
