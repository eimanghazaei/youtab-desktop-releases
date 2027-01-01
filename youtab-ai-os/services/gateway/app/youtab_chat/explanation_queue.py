"""Verified explanation delivery. PostgreSQL in Gateway, in-process for SQLite.

The existing governed call owns admission, reservations and settlement. No
provider or billing work starts while a request is waiting for a slot.
"""

import asyncio
import logging
import math
import os
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from app.inference.compat_wire import usage_chunk
from app.usage.contracts import UsageRefusalCode, UsageRefused
from app.youtab_chat.executors.protocol import UsageSnapshot

log = logging.getLogger(__name__)
Owner = tuple[str, ...]
Generate = Callable[[], Awaitable[tuple[str | None, UsageSnapshot | None]]]
_ACTIVE = 2
_RETENTION_SECONDS = 300
_MAX_RECEIPTS = 512
_RETRY_SECONDS = 4


def _setting(name, default, low, high):
    try:
        value = int(os.getenv(name, str(default)))
        if low <= value <= high:
            return value
    except ValueError:
        pass
    log.warning("invalid explanation queue setting %s, using default", name)
    return default


@dataclass(slots=True)
class _Job:
    run_id: str
    owner: Owner
    submitted: float
    ready: asyncio.Future
    generate: Generate | None
    receipt: dict
    status: str = "queued"
    started: float | None = None
    task: asyncio.Task | None = None
    timer: asyncio.TimerHandle | None = None
    wait_ms: int = 0
    explanation: str | None = None
    usage: dict | None = None


class ExplanationQueue:
    """One bounded FIFO per Gateway process, shared across presentation surfaces."""

    def __init__(self):
        self.capacity = _setting("SIMORGH_EXPLANATION_QUEUE_SIZE", 10, 10, 20)
        self.timeout = _setting("SIMORGH_EXPLANATION_QUEUE_TIMEOUT_SECONDS", 60, 1, 300)
        self._running: dict[str, _Job] = {}
        self._waiting: OrderedDict[str, _Job] = OrderedDict()
        self._finished: OrderedDict[str, _Job] = OrderedDict()
        self._closed = False

    def _finish(self, job, status):
        if job.timer:
            job.timer.cancel()
        job.status = status
        job.generate = None
        job.task = None
        if not job.ready.done():
            job.ready.set_result(None)
        if self._closed:
            return
        if len(self._finished) >= _MAX_RECEIPTS:
            _, old = self._finished.popitem(last=False)
            old.timer.cancel()
        self._finished[job.run_id] = job
        job.timer = asyncio.get_running_loop().call_later(
            _RETENTION_SECONDS, self._finished.pop, job.run_id, None,
        )

    def _expire(self, job):
        if self._waiting.pop(job.run_id, None) is job:
            job.wait_ms = round((asyncio.get_running_loop().time() - job.submitted) * 1000)
            self._finish(job, "capacity_exceeded")

    def _start(self, job):
        if job.timer:
            job.timer.cancel()
        job.started = asyncio.get_running_loop().time()
        job.wait_ms = round((job.started - job.submitted) * 1000)
        job.status = "pending"
        self._running[job.run_id] = job
        job.task = asyncio.create_task(self._run(job), name="verified-explanation")
        # A task cancelled before its first instruction also releases its slot.
        job.task.add_done_callback(lambda task: self._released(job, task))

    async def _run(self, job):
        try:
            explanation, usage = await job.generate()
            if usage is not None:
                report = usage_chunk(usage, "simorgh", job.run_id)
                job.usage = report["usage"] if report else None
            job.explanation = explanation
            return "completed" if explanation else "unavailable"
        except UsageRefused as exc:
            if exc.code == UsageRefusalCode.CONCURRENCY_LIMIT:
                return "capacity_exceeded"
            return "unavailable"
        except Exception as exc:
            log.warning("explanation dispatch unavailable kind=%s", type(exc).__name__)
            return "unavailable"

    def _released(self, job, task):
        self._running.pop(job.run_id, None)
        status = "cancelled" if task.cancelled() else task.result()
        self._finish(job, status)
        while self._waiting and not self._closed and len(self._running) < _ACTIVE:
            first = next(iter(self._waiting.values()))
            if asyncio.get_running_loop().time() - first.submitted >= self.timeout:
                self._expire(first)
            else:
                self._waiting.pop(first.run_id)
                self._start(first)

    def _find(self, run_id):
        return self._running.get(run_id) or self._waiting.get(run_id) or self._finished.get(run_id)

    async def submit(self, run_id: str, owner: Owner, generate: Generate, recheck: Callable[[], None],
                     *, receipt: dict | None = None, durable=None):
        """Release the POST after one scheduling turn, never wait on model I/O."""
        loop = asyncio.get_running_loop()
        job = _Job(run_id, owner, loop.time(), loop.create_future(), generate, receipt or {})
        if self._closed or self._find(run_id):
            raise ValueError("unavailable explanation job")
        if len(self._running) < _ACTIVE:
            self._start(job)
            try:
                await asyncio.sleep(0)
                if job.task is not None and job.task.done():
                    await asyncio.shield(job.ready)
            except asyncio.CancelledError:
                self.cancel(job)
                raise
        elif len(self._waiting) >= self.capacity:
            self._finish(job, "capacity_exceeded")
        else:
            async def after_wait():
                recheck()
                return await generate()

            job.generate = after_wait
            self._waiting[run_id] = job
            job.timer = loop.call_at(job.submitted + self.timeout, self._expire, job)
        return job

    def owned(self, run_id: str, owner: Owner):
        job = self._find(run_id)
        return job if job and job.owner == owner else None

    async def wait(self, job):
        await asyncio.shield(job.ready)

    def cancel(self, job):
        if self._waiting.pop(job.run_id, None) is job:
            job.wait_ms = round((asyncio.get_running_loop().time() - job.submitted) * 1000)
            self._finish(job, "cancelled")
        elif job.task is not None and not job.task.done():
            job.task.cancel()

    def status(self, job):
        fields = {"explanation_status": job.status, "queue_wait_ms": job.wait_ms}
        if job.status == "queued":
            position = list(self._waiting).index(job.run_id) + 1
            elapsed = asyncio.get_running_loop().time() - job.submitted
            fields["queue_wait_ms"] = round(elapsed * 1000)
            fields["estimated_wait_seconds"] = max(1, min(
                math.ceil(self.timeout - elapsed), position * _RETRY_SECONDS,
            ))
        elif job.status == "pending":
            fields["estimated_wait_seconds"] = 0
        elif job.status == "capacity_exceeded":
            fields["retry_after_seconds"] = _RETRY_SECONDS
        elif job.status == "completed":
            fields["explanation"] = job.explanation
        return fields

    async def close(self):
        self._closed = True
        for job in list(self._waiting.values()):
            self.cancel(job)
        tasks = [job.task for job in self._running.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for job in self._finished.values():
            job.timer.cancel()
        self._finished.clear()


def queue_for(app) -> ExplanationQueue:
    queue = getattr(app.state, "explanation_queue", None)
    if queue is None:
        from app.db.database import engine

        if engine.dialect.name == "postgresql":
            from .postgres_explanations import PostgresExplanationQueue

            queue = PostgresExplanationQueue()
            queue.start()
        else:
            queue = ExplanationQueue()
        app.state.explanation_queue = queue
    return queue
