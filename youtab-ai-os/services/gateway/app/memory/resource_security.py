"""Per-request Memory resource controls that preserve durable capability."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from typing import Any, TypeVar

from app.memory.limits import (
    MAX_MEMORY_PROVIDER_CALL_SECONDS,
    MAX_MEMORY_PROVIDER_PENDING_CALLS,
    MAX_MEMORY_PROVIDER_WORKERS,
    MAX_PUBLIC_MEMORY_REQUEST_BYTES,
)

T = TypeVar("T")


class MemoryProviderWorkRefusedError(RuntimeError):
    """A bounded provider call could not be admitted or completed truthfully."""


class _BoundedDaemonExecutor:
    """Fixed daemon workers with a hard bound on running and queued work."""

    def __init__(self, *, workers: int, pending: int) -> None:
        self._admission = threading.BoundedSemaphore(pending)
        self._jobs: queue.Queue[tuple[Future[Any], Callable[[], Any]]] = queue.Queue(
            maxsize=pending
        )
        for index in range(workers):
            threading.Thread(
                target=self._worker,
                name=f"memory-provider-{index}",
                daemon=True,
            ).start()

    def submit(self, fn: Callable[[], T]) -> Future[T]:
        if not self._admission.acquire(blocking=False):
            raise MemoryProviderWorkRefusedError("memory provider capacity exhausted")
        future: Future[T] = Future()
        try:
            self._jobs.put_nowait((future, fn))
        except BaseException:
            self._admission.release()
            raise
        return future

    def _worker(self) -> None:
        while True:
            future, fn = self._jobs.get()
            try:
                if future.set_running_or_notify_cancel():
                    future.set_result(fn())
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                self._admission.release()
                self._jobs.task_done()


_provider_executor: _BoundedDaemonExecutor | None = None
_provider_executor_lock = threading.Lock()


def _get_provider_executor() -> _BoundedDaemonExecutor:
    global _provider_executor
    if _provider_executor is None:
        with _provider_executor_lock:
            if _provider_executor is None:
                _provider_executor = _BoundedDaemonExecutor(
                    workers=MAX_MEMORY_PROVIDER_WORKERS,
                    pending=MAX_MEMORY_PROVIDER_PENDING_CALLS,
                )
    return _provider_executor


async def run_bounded_provider_work(fn: Callable[[], T], *, phase: str) -> T:
    """Run one synchronous provider call without blocking the event loop."""

    future = _get_provider_executor().submit(fn)
    wrapped = asyncio.wrap_future(future)

    def consume_late_failure(completed: asyncio.Future[T]) -> None:
        if not completed.cancelled():
            completed.exception()

    try:
        async with asyncio.timeout(MAX_MEMORY_PROVIDER_CALL_SECONDS):
            return await asyncio.shield(wrapped)
    except TimeoutError as exc:
        wrapped.add_done_callback(consume_late_failure)
        raise MemoryProviderWorkRefusedError(f"memory {phase} provider timed out") from exc
    except asyncio.CancelledError:
        # An enclosing operation deadline may cancel this waiter before the
        # provider's own deadline. The thread remains admitted until it exits;
        # consume any later failure while preserving cancellation semantics.
        wrapped.add_done_callback(consume_late_failure)
        raise
    except MemoryProviderWorkRefusedError:
        raise
    except Exception as exc:
        raise MemoryProviderWorkRefusedError(f"memory {phase} provider failed") from exc


_BOUNDED_PATHS = frozenset(
    {
        "/v1/memory/remember",
        "/v1/memory/recall",
        "/v1/memory/reflect",
    }
)


class _BodyTooLargeError(Exception):
    pass


class MemoryRequestBodyLimitMiddleware:
    """Reject oversized Memory bodies while streaming, before JSON parsing."""

    def __init__(self, app: Any, *, max_bytes: int = MAX_PUBLIC_MEMORY_REQUEST_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope.get("type") != "http" or scope.get("path") not in _BOUNDED_PATHS:
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        raw_length = headers.get(b"content-length")
        if raw_length is not None:
            try:
                if int(raw_length) > self.max_bytes:
                    await self._reject(send)
                    return
            except ValueError:
                # The streaming counter remains authoritative for malformed or
                # absent Content-Length; downstream HTTP parsing may reject too.
                pass

        received = 0

        async def bounded_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLargeError
            return message

        try:
            await self.app(scope, bounded_receive, send)
        except _BodyTooLargeError:
            await self._reject(send)

    @staticmethod
    async def _reject(send: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        body = json.dumps(
            {
                "type": "about:blank",
                "title": "Content Too Large",
                "status": 413,
                "detail": "memory_request_body_too_large",
            },
            separators=(",", ":"),
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/problem+json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


__all__ = [
    "MemoryProviderWorkRefusedError",
    "MemoryRequestBodyLimitMiddleware",
    "run_bounded_provider_work",
]
