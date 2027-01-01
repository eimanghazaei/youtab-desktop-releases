"""Production-like-but-disposable multi-worker reliability campaign (ADR-0068 §5.11;
Owner correction 6).

The single-worker :func:`app.memory_claims.load_harness.run_load_harness` proves
the write path and a serial drain. This runs a *concurrent, multi-tenant,
fixed-seed* campaign against disposable real PostgreSQL with POOLS of the real
workers — extraction, embedding, projection, erasure — all leasing from the shared
database at once, under injected faults:

* **Engine outage** — the extractor refuses for a window, then recovers (bounded
  retries, no lost source);
* **worker crash / lease expiry** — jobs are stranded RUNNING under a dead owner
  with an expired lease and must be reclaimed and completed EXACTLY ONCE;
* **reordered projection outbox** — delivered out of enqueue order; convergence is
  by deterministic point identity, not order;
* **source erasure mid-flight** — a subset is forgotten and must converge to no
  live claim or projection point.

It counts every attempt/retry/terminal failure (nothing is re-run invisibly) and
checks the invariants that matter under concurrency: EXACTLY-ONCE (no duplicate or
resurrected claim), NO CROSS-TENANT LEAKAGE, per-tenant progress (no starvation),
and EXACT CONVERGENCE. Every metric is labelled MEASURED / ASSUMED / NOT_MEASURED;
Engine token/cost and production-scale burst headroom stay NOT_MEASURED because
the Engine here is a deterministic fake.

Disposable only: it reuses the load harness's ``assert_disposable`` guard.
"""

from __future__ import annotations

import json
import random
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select

from . import config
from .enums import AssertionState, JobState, OutboxState
from .extraction.router import ExtractionResult
from .extraction.worker import ExtractionWorker, SourceRecord
from .fingerprint import source_content_hash
from .load_harness import assert_disposable
from .models import (
    MemoryClaimAssertion,
    MemoryClaimEmbeddingJob,
    MemoryClaimExtractionJob,
    MemoryClaimProjectionOutbox,
)
from .scope import ClaimScope
from .write_hook import enqueue_extraction_if_eligible


def _now() -> datetime:
    return datetime.now(timezone.utc)


class _EngineOutage(Exception):
    """Named so the worker classifies it as a retryable provider outage."""

    # The worker matches EngineNotExecutable/ProviderConfigurationError by name for
    # the "unconfigured" case; any other exception is treated as a provider timeout
    # and retried too. This one exercises the generic retryable path.


class _CorpusExtractor:
    """Deterministic grounded extraction, with a bounded Engine-outage window."""

    def __init__(self, *, outage_calls: int = 0):
        self._outage_calls = outage_calls
        self._calls = 0
        self._lock = threading.Lock()

    def extract(self, source_text: str) -> ExtractionResult:
        with self._lock:
            self._calls += 1
            n = self._calls
        if n <= self._outage_calls:
            raise _EngineOutage("engine temporarily unavailable")
        # Content is "<Subject> prefers <object>." — a UNIQUE subject per source, so
        # each claim occupies a distinct slot (no supersession collapse) and every
        # completed source yields one ACTIVE assertion -> one embedding job -> one
        # projection point, exercising every downstream stage >=200 times.
        words = source_text.rstrip(".").split()
        subject, obj = words[0], words[-1]
        claim = {
            "subject": subject,
            "predicate": "prefers",
            "object_type": "entity",
            "object_value": obj,
            "polarity": "positive",
            "source_span": {"quote": source_text.rstrip(".")},
        }
        return ExtractionResult(
            raw_output=json.dumps([claim]),
            provider_id="engine.campaign",
            model_id="engine.campaign",
            model_digest="campaign-digest",
            router_decision={"purpose": "memory_claim_extraction"},
        )


class _HashEmbedder:
    def embed(self, text: str) -> tuple[list[float], str]:
        h = abs(hash(text))
        return [((h >> (8 * i)) & 0xFF) / 255.0 for i in range(4)], "campaign-space-v1"


class _MemSink:
    """Thread-safe in-memory projection sink with an optional fail window."""

    def __init__(self, *, fail_calls: int = 0):
        self.points: dict[str, dict] = {}
        self._fail_calls = fail_calls
        self._calls = 0
        self._lock = threading.Lock()

    def _maybe_fail(self):
        with self._lock:
            self._calls += 1
            n = self._calls
        if n <= self._fail_calls:
            raise RuntimeError("projection sink temporarily down")

    def upsert(self, *, point_id: str, vector: list[float], payload: dict) -> None:
        self._maybe_fail()
        with self._lock:
            self.points[point_id] = payload

    def delete(self, *, point_id: str) -> None:
        self._maybe_fail()
        with self._lock:
            self.points.pop(point_id, None)


class _CorpusLoader:
    def __init__(self, mapping: dict[str, tuple[str, str]]):
        # source_id -> (content, tenant_id)
        self._m = mapping
        self._erased: set[str] = set()
        self._lock = threading.Lock()

    def erase(self, source_id: str) -> None:
        with self._lock:
            self._erased.add(source_id)

    def load(self, session, *, scope, source_memory_id, lock=False) -> SourceRecord:
        entry = self._m.get(source_memory_id)
        if entry is None:
            return SourceRecord(False, False, None, "", 1)
        content, _tenant = entry
        with self._lock:
            erased = source_memory_id in self._erased
        return SourceRecord(True, erased, content, source_content_hash(content), 1)


@dataclass(slots=True)
class CampaignReport:
    seed: int
    tenants: int
    sources: int
    workers: dict[str, int]
    invariants: dict[str, bool]
    counters: dict[str, int]
    metrics: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _pctile(samples: list[float], pct: float) -> float | None:
    if not samples:
        return None
    s = sorted(samples)
    k = max(0, min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[k], 3)


def _spawn_pool(
    fn,
    *,
    workers: int,
    times: list[float],
    counter: dict,
    key: str,
    stop: threading.Event,
    lock: threading.Lock,
) -> list[threading.Thread]:
    """Spawn ``workers`` threads each calling ``fn`` (returns truthy on work) until
    the shared ``stop`` event is set. A worker that hits an error records it and
    keeps going (a worker error is a retry, never a campaign crash). Idle polls
    back off briefly and keep looping — more work may appear (a retry falls due,
    or an upstream stage produces it), so only ``stop`` ends the loop."""

    def loop():
        while not stop.is_set():
            t0 = time.perf_counter()
            try:
                did = fn()
            except Exception:  # noqa: BLE001
                with lock:
                    counter[key + "_errors"] = counter.get(key + "_errors", 0) + 1
                did = None
            dt = (time.perf_counter() - t0) * 1000.0
            if did:
                with lock:
                    times.append(dt)
                    counter[key] = counter.get(key, 0) + 1
            else:
                stop.wait(0.02)

    threads = [threading.Thread(target=loop, name=f"{key}-{i}") for i in range(workers)]
    for t in threads:
        t.start()
    return threads


def run_multiworker_campaign(
    engine,
    session_factory,
    *,
    seed: int,
    tenants: int = 3,
    sources: int = 210,
    extraction_workers: int = 4,
    embedding_workers: int = 2,
    projection_workers: int = 2,
    erasure_workers: int = 2,
    reconcile_workers: int = 1,
    outage_calls: int = 15,
    sink_fail_calls: int = 10,
    crashed_jobs: int = 8,
    erase_fraction: float = 0.15,
    max_seconds: float = 180.0,
    embedder=None,
    sink=None,
) -> CampaignReport:
    assert_disposable(session_factory)
    if not (config.extraction_enabled() and config.projection_enabled()):
        raise RuntimeError("campaign needs extraction+projection flags ON")

    rng = random.Random(seed)  # PUBLISHED, reproducible seed
    tenant_ids = [f"t{seed}_{i}" for i in range(tenants)]

    # --- seed the corpus (published before execution) --------------------------
    mapping: dict[str, tuple[str, str]] = {}
    source_tenant: dict[str, str] = {}
    for i in range(sources):
        tenant = tenant_ids[i % tenants]
        sid = f"s{seed}-{i}"
        # Unique subject AND object per source -> a distinct slot, so no claim
        # supersedes another and every completed source produces one live claim.
        mapping[sid] = (f"Person{seed}x{i} prefers theme{seed}x{i}.", tenant)
        source_tenant[sid] = tenant
    loader = _CorpusLoader(mapping)
    extractor = _CorpusExtractor(outage_calls=outage_calls)
    # The embedder and projection sink are injectable so the same concurrent,
    # fault-injected campaign can run on the deterministic fakes (fast, hermetic
    # CI) OR on the REAL components (fastembed + a real Qdrant sink) for a
    # combined real-backend proof. When a real sink is injected it has no
    # synthetic fail-window, so sink_fail_calls only applies to the default fake.
    embedder = embedder if embedder is not None else _HashEmbedder()
    sink = sink if sink is not None else _MemSink(fail_calls=sink_fail_calls)

    lock = threading.Lock()
    counter: dict[str, int] = {}
    deadline = time.time() + max_seconds

    # --- phase 1: burst source writes through the real hook --------------------
    write_latencies: list[float] = []
    enqueued = 0
    t_offer = time.perf_counter()
    for sid, (content, tenant) in mapping.items():
        scope = ClaimScope(tenant_id=tenant, user_id="u1")
        with session_factory() as db:
            t0 = time.perf_counter()
            jid = enqueue_extraction_if_eligible(
                db,
                scope=scope,
                source_memory_id=sid,
                source_kind="episodic",
                source_origin="user_message",
                content=content,
            )
            db.commit()
        write_latencies.append((time.perf_counter() - t0) * 1000.0)
        if jid:
            enqueued += 1
    offer_seconds = time.perf_counter() - t_offer
    arrival_rate = enqueued / offer_seconds if offer_seconds else 0.0

    # Inject "crashed" workers: strand some QUEUED jobs as RUNNING under a dead
    # owner with an EXPIRED lease. They must be reclaimed and completed once.
    with session_factory() as db:
        stranded = db.scalars(
            select(MemoryClaimExtractionJob)
            .where(MemoryClaimExtractionJob.state == JobState.QUEUED.value)
            .limit(crashed_jobs)
        ).all()
        for j in stranded:
            j.state = JobState.RUNNING.value
            j.lease_owner = "dead-worker"
            j.lease_expires_at = _now() - timedelta(seconds=1)
        db.commit()
        counter["crashed_jobs_injected"] = len(stranded)

    # --- phase 2: concurrent drain of the pipeline under faults ----------------
    from .embedding import ClaimEmbeddingWorker
    from .projection import ClaimProjectionWorker

    ext_workers = [
        ExtractionWorker(
            session_factory, extractor=extractor, source_loader=loader, worker_id=f"ext-{seed}-{i}"
        )
        for i in range(extraction_workers)
    ]
    emb_workers = [
        ClaimEmbeddingWorker(session_factory, embedder=embedder, worker_id=f"emb-{seed}-{i}")
        for i in range(embedding_workers)
    ]
    proj_workers = [
        ClaimProjectionWorker(session_factory, sink=sink, worker_id=f"proj-{seed}-{i}")
        for i in range(projection_workers)
    ]

    from .erasure_worker import ClaimErasureWorker
    from .reconcile import ClaimEnqueueReconciler

    erase_workers = [
        ClaimErasureWorker(session_factory, worker_id=f"erase-{seed}-{i}")
        for i in range(erasure_workers)
    ]
    # The DEFERRED->QUEUED reconciler runs as a first-class stage, exactly as the
    # deployed pool does. Under per-tenant backpressure many sources are enqueued
    # DEFERRED; without this stage they would never be extracted and the campaign
    # would (wrongly) call the run converged while eligible work sat idle. This is
    # the production-evidence guarantee for blocker 1.
    recon_workers = [
        ClaimEnqueueReconciler(session_factory, worker_id=f"recon-{seed}-{i}")
        for i in range(reconcile_workers)
    ]

    ext_times: list[float] = []
    emb_times: list[float] = []
    proj_times: list[float] = []
    peak_backlog = {"v": 0}
    stop = threading.Event()
    erasure_enqueued = threading.Event()

    # Round-robin the worker instances across the pool threads.
    _idx = {"ext": 0, "emb": 0, "proj": 0, "erase": 0, "recon": 0}

    def _pick(key, pool):
        with lock:
            w = pool[_idx[key] % len(pool)]
            _idx[key] += 1
        return w

    def _ext_fn():
        return _pick("ext", ext_workers).run_once() is not None

    def _emb_fn():
        return _pick("emb", emb_workers).process_one() is not None

    def _proj_fn():  # reordered delivery: a small random batch size per poll
        return _pick("proj", proj_workers).deliver_once(limit=rng.choice([1, 3, 7])) > 0

    def _erase_fn():
        return _pick("erase", erase_workers).process_one() is not None

    def _recon_fn():
        return _pick("recon", recon_workers).reconcile_once() is not None

    def _pending_counts() -> tuple[int, int, int, int]:
        with session_factory() as db:
            # DEFERRED is UNFINISHED work (a repair intent awaiting promotion), never
            # a terminal state — so it is counted here and the run cannot converge
            # while any DEFERRED job remains (Owner blocker 1).
            ext = int(
                db.scalar(
                    select(func.count())
                    .select_from(MemoryClaimExtractionJob)
                    .where(
                        MemoryClaimExtractionJob.state.in_(
                            (
                                JobState.QUEUED.value,
                                JobState.RUNNING.value,
                                JobState.RETRYABLE_FAILED.value,
                                JobState.DEFERRED.value,
                            )
                        )
                    )
                )
                or 0
            )
            emb = int(
                db.scalar(
                    select(func.count())
                    .select_from(MemoryClaimEmbeddingJob)
                    .where(
                        MemoryClaimEmbeddingJob.state.in_(
                            (
                                JobState.QUEUED.value,
                                JobState.RUNNING.value,
                                JobState.RETRYABLE_FAILED.value,
                            )
                        )
                    )
                )
                or 0
            )
            proj = int(
                db.scalar(
                    select(func.count())
                    .select_from(MemoryClaimProjectionOutbox)
                    .where(MemoryClaimProjectionOutbox.state == OutboxState.PENDING.value)
                )
                or 0
            )
            from .models import MemoryClaimErasureEvent

            era = int(
                db.scalar(
                    select(func.count())
                    .select_from(MemoryClaimErasureEvent)
                    .where(MemoryClaimErasureEvent.state == OutboxState.PENDING.value)
                )
                or 0
            )
        return ext, emb, proj, era

    def _supervisor():
        while not stop.is_set() and time.time() < deadline:
            try:
                ext, emb, proj, era = _pending_counts()
            except Exception:  # noqa: BLE001 - a transient read never ends the campaign
                stop.wait(0.05)
                continue
            with lock:
                peak_backlog["v"] = max(peak_backlog["v"], ext)
            # Converged only once the mid-flight erasure has been enqueued and every
            # stage has fully drained (RETRYABLE backoff included in the counts).
            if erasure_enqueued.is_set() and ext == emb == proj == era == 0:
                stop.set()
                return
            stop.wait(0.1)
        stop.set()

    t_drain = time.perf_counter()
    threads: list[threading.Thread] = []
    threads += _spawn_pool(
        _ext_fn,
        workers=extraction_workers,
        times=ext_times,
        counter=counter,
        key="extraction",
        stop=stop,
        lock=lock,
    )
    threads += _spawn_pool(
        _emb_fn,
        workers=embedding_workers,
        times=emb_times,
        counter=counter,
        key="embedding",
        stop=stop,
        lock=lock,
    )
    threads += _spawn_pool(
        _proj_fn,
        workers=projection_workers,
        times=proj_times,
        counter=counter,
        key="projection",
        stop=stop,
        lock=lock,
    )
    threads += _spawn_pool(
        _erase_fn,
        workers=erasure_workers,
        times=[],
        counter=counter,
        key="erasure",
        stop=stop,
        lock=lock,
    )
    threads += _spawn_pool(
        _recon_fn,
        workers=reconcile_workers,
        times=[],
        counter=counter,
        key="reconcile",
        stop=stop,
        lock=lock,
    )
    sup = threading.Thread(target=_supervisor, name="supervisor")
    sup.start()

    # Mid-flight erasure: forget a fixed subset (published by seed) while extraction
    # is still running, so erasure races extraction/embedding/projection.
    erase_ids = sorted(sid for sid in mapping if rng.random() < erase_fraction)
    from .write_hook import enqueue_source_erasure

    stop.wait(0.3)  # let extraction produce some claims first
    for sid in erase_ids:
        loader.erase(sid)
        scope = ClaimScope(tenant_id=source_tenant[sid], user_id="u1")
        with session_factory() as db:
            enqueue_source_erasure(db, scope=scope, source_memory_id=sid, reason="campaign")
            db.commit()
    counter["erase_requested"] = len(erase_ids)
    erasure_enqueued.set()

    sup.join()
    for t in threads:
        t.join()
    drain_seconds = time.perf_counter() - t_drain

    # --- invariants + convergence ----------------------------------------------
    with session_factory() as db:
        # DEFERRED is UNFINISHED, so it is NOT in the terminal set: an unpromoted
        # DEFERRED job makes the run non-convergent (Owner blocker 1).
        nonterminal = int(
            db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(
                    MemoryClaimExtractionJob.state.not_in(
                        (
                            JobState.COMPLETED.value,
                            JobState.TERMINAL_FAILED.value,
                            JobState.CANCELLED.value,
                            JobState.ERASED.value,
                        )
                    )
                )
            )
            or 0
        )
        assertions = db.scalars(select(MemoryClaimAssertion)).all()
        # exactly-once: no source has two live (non-erased) assertions on one slot.
        by_slot: dict[tuple[str, str], int] = {}
        leakage = False
        for a in assertions:
            if a.effective_state == AssertionState.ERASED.value:
                continue
            expected_tenant = source_tenant.get(a.source_memory_id)
            if expected_tenant is not None and a.tenant_id != expected_tenant:
                leakage = True
            key = (a.source_memory_id, a.slot_fingerprint)
            by_slot[key] = by_slot.get(key, 0) + 1
        duplicate = any(v > 1 for v in by_slot.values())
        # erased sources: no live assertion remains.
        erased_live = int(
            db.scalar(
                select(func.count())
                .select_from(MemoryClaimAssertion)
                .where(
                    MemoryClaimAssertion.source_memory_id.in_(erase_ids or ["__none__"]),
                    MemoryClaimAssertion.effective_state != AssertionState.ERASED.value,
                )
            )
            or 0
        )
        # per-tenant progress (no starvation): every tenant reached terminal on all
        # its jobs.
        tenant_backlog = {}
        for tid in tenant_ids:
            tenant_backlog[tid] = int(
                db.scalar(
                    select(func.count())
                    .select_from(MemoryClaimExtractionJob)
                    .where(
                        MemoryClaimExtractionJob.tenant_id == tid,
                        MemoryClaimExtractionJob.state.in_(
                            (
                                JobState.QUEUED.value,
                                JobState.RUNNING.value,
                                JobState.RETRYABLE_FAILED.value,
                            )
                        ),
                    )
                )
                or 0
            )
        completed = int(
            db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(MemoryClaimExtractionJob.state == JobState.COMPLETED.value)
            )
            or 0
        )
        erased_jobs = int(
            db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(MemoryClaimExtractionJob.state == JobState.ERASED.value)
            )
            or 0
        )
        # Jobs that were attempted more than once — durable evidence the Engine
        # outage forced retries and they still converged (the worker catches the
        # outage internally, so this DB fact, not a thread-level exception, is the
        # measure).
        retried_jobs = int(
            db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(MemoryClaimExtractionJob.attempts > 1)
            )
            or 0
        )

        # --- COMPLETED-operation accounting per stage (Owner blocker 5) ----------
        # Every stage reports its COMPLETED count from durable state — never a
        # poll/attempt tally. offered/accepted/completed/retried/deferred/
        # terminal-failed/erased/outstanding are reported separately below.
        def _count(model, predicate) -> int:
            return int(db.scalar(select(func.count()).select_from(model).where(predicate)) or 0)

        from .models import MemoryClaimErasureEvent

        deferred_jobs = _count(
            MemoryClaimExtractionJob,
            MemoryClaimExtractionJob.state == JobState.DEFERRED.value,
        )
        extraction_terminal_failed = _count(
            MemoryClaimExtractionJob,
            MemoryClaimExtractionJob.state == JobState.TERMINAL_FAILED.value,
        )
        embedding_completed = _count(
            MemoryClaimEmbeddingJob,
            MemoryClaimEmbeddingJob.state == JobState.COMPLETED.value,
        )
        embedding_terminal_failed = _count(
            MemoryClaimEmbeddingJob,
            MemoryClaimEmbeddingJob.state == JobState.TERMINAL_FAILED.value,
        )
        projection_delivered = _count(
            MemoryClaimProjectionOutbox,
            MemoryClaimProjectionOutbox.state == OutboxState.DELIVERED.value,
        )
        projection_dead = _count(
            MemoryClaimProjectionOutbox,
            MemoryClaimProjectionOutbox.state == OutboxState.DEAD.value,
        )
        erasure_propagated = _count(
            MemoryClaimErasureEvent,
            MemoryClaimErasureEvent.propagated_at.isnot(None),
        )
        # queue-to-complete lag from durable timestamps.
        lags = [
            (c - cr).total_seconds() * 1000.0
            for cr, c in db.execute(
                select(
                    MemoryClaimExtractionJob.created_at, MemoryClaimExtractionJob.completed_at
                ).where(MemoryClaimExtractionJob.completed_at.isnot(None))
            ).all()
        ]

    fairness_ok = all(v == 0 for v in tenant_backlog.values())
    invariants = {
        "exact_convergence": nonterminal == 0,
        "no_deferred_left": deferred_jobs == 0,
        "exactly_once_no_duplicate": not duplicate,
        "no_cross_tenant_leakage": not leakage,
        "erased_sources_have_no_live_claim": erased_live == 0,
        "per_tenant_no_starvation": fairness_ok,
    }
    counters = {
        # Flow accounting (Owner blocker 5): offered/accepted/completed/retried/
        # deferred/terminal-failed/erased/outstanding, each reported separately.
        "offered_sources": sources,
        "accepted_enqueued": enqueued,
        "extraction_completed": completed,
        "embedding_completed": embedding_completed,
        "projection_delivered": projection_delivered,
        "erasure_propagated": erasure_propagated,
        "retried_jobs": retried_jobs,
        "deferred_outstanding": deferred_jobs,
        "extraction_terminal_failed": extraction_terminal_failed,
        "embedding_terminal_failed": embedding_terminal_failed,
        "projection_dead": projection_dead,
        "erased_jobs": erased_jobs,
        "outstanding_nonterminal": nonterminal,
        "erase_requested": len(erase_ids),
        # Poll-success tallies (a stage advanced on a poll) — kept for latency
        # context only; these are NOT completed-operation counts.
        "extraction_poll_successes": counter.get("extraction", 0),
        "embedding_poll_successes": counter.get("embedding", 0),
        "projection_poll_successes": counter.get("projection", 0),
        "reconcile_poll_successes": counter.get("reconcile", 0),
        "erasure_poll_successes": counter.get("erasure", 0),
        "crashed_jobs_injected": counter.get("crashed_jobs_injected", 0),
        "outage_calls_injected": outage_calls,
        "sink_fail_calls_injected": sink_fail_calls,
    }
    # The default in-memory sink exposes a live-point map; a real Qdrant sink does
    # not, so for the real backend convergence is proven from the durable outbox
    # (projection_delivered) and the DB assertions, and this key is simply absent
    # (keeping ``counters`` a homogeneous dict[str, int]).
    if hasattr(sink, "points"):
        counters["live_projection_points"] = len(sink.points)
    metrics: list[dict] = [
        {
            "name": "arrival_rate",
            "value": round(arrival_rate, 2),
            "unit": "sources/s",
            "status": "MEASURED",
        },
        {
            "name": "write_latency_p50_ms",
            "value": _pctile(write_latencies, 50),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "write_latency_p95_ms",
            "value": _pctile(write_latencies, 95),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "write_latency_p99_ms",
            "value": _pctile(write_latencies, 99),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "extraction_service_p50_ms",
            "value": _pctile(ext_times, 50),
            "unit": "ms",
            "status": "MEASURED",
            "note": "deterministic Engine; real-Engine time NOT_MEASURED",
        },
        {
            "name": "extraction_service_p95_ms",
            "value": _pctile(ext_times, 95),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "extraction_service_p99_ms",
            "value": _pctile(ext_times, 99),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "queue_to_complete_lag_p50_ms",
            "value": _pctile(lags, 50),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "queue_to_complete_lag_p95_ms",
            "value": _pctile(lags, 95),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "queue_to_complete_lag_p99_ms",
            "value": _pctile(lags, 99),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "embedding_service_p95_ms",
            "value": _pctile(emb_times, 95),
            "unit": "ms",
            "status": "MEASURED",
        },
        {
            "name": "projection_service_p95_ms",
            "value": _pctile(proj_times, 95),
            "unit": "ms",
            "status": "MEASURED",
        },
        {"name": "peak_backlog", "value": peak_backlog["v"], "unit": "jobs", "status": "MEASURED"},
        {
            "name": "drain_seconds",
            "value": round(drain_seconds, 3),
            "unit": "s",
            "status": "MEASURED",
        },
        {
            "name": "retried_jobs",
            "value": retried_jobs,
            "unit": "count",
            "status": "MEASURED",
            "note": "jobs attempted >1x under the Engine-outage window, converged",
        },
        {
            "name": "terminal_failure_rate",
            "value": round(erased_jobs / max(1, enqueued), 4),
            "unit": "fraction",
            "status": "MEASURED",
            "note": "jobs ended ERASED (forgotten source), not a real failure",
        },
        {
            "name": "worker_counts",
            "value": None,
            "unit": "",
            "status": "MEASURED",
            "note": f"extraction={extraction_workers} embedding={embedding_workers} projection={projection_workers} erasure={erasure_workers}",
        },
        {
            "name": "token_cost",
            "value": None,
            "unit": "usd",
            "status": "NOT_MEASURED",
            "note": "deterministic fake Engine",
        },
        {
            "name": "embedding_cost",
            "value": None,
            "unit": "usd",
            "status": "NOT_MEASURED",
            "note": "deterministic fake embedder",
        },
        {
            "name": "min_burst_headroom",
            "value": None,
            "unit": "x",
            "status": "NOT_MEASURED",
            "note": "needs production-scale infra",
        },
    ]
    return CampaignReport(
        seed=seed,
        tenants=tenants,
        sources=sources,
        workers={
            "extraction": extraction_workers,
            "embedding": embedding_workers,
            "projection": projection_workers,
            "erasure": erasure_workers,
        },
        invariants=invariants,
        counters=counters,
        metrics=metrics,
    )
