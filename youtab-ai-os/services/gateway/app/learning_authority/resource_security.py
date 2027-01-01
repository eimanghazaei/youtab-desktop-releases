"""Per-request resource controls for public Learning authority ingress."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from app.learning_authority.contracts import MAX_PUBLIC_LEARNING_REQUEST_BYTES

_LEARNING_INGRESS_PREFIXES = ("/v1/superadmin/learning-adoption",)
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})
DEFAULT_LEARNING_BODY_READ_TIMEOUT_SECONDS = 15.0
DEFAULT_LEARNING_BODY_READ_CONCURRENCY = 64
DEFAULT_LEARNING_BODY_MAX_FRAGMENTS = 1024


class _LearningBodyTooLargeError(Exception):
    pass


class _LearningBodyTooFragmentedError(Exception):
    pass


class LearningRequestBodyLimitMiddleware:
    """Bound and buffer Learning bodies before FastAPI can parse their JSON."""

    def __init__(
        self,
        app: Any,
        *,
        max_bytes: int = MAX_PUBLIC_LEARNING_REQUEST_BYTES,
        read_timeout_seconds: float = DEFAULT_LEARNING_BODY_READ_TIMEOUT_SECONDS,
        max_concurrent_body_reads: int = DEFAULT_LEARNING_BODY_READ_CONCURRENCY,
        max_body_fragments: int = DEFAULT_LEARNING_BODY_MAX_FRAGMENTS,
    ) -> None:
        if read_timeout_seconds <= 0:
            raise ValueError("learning body read timeout must be positive")
        if max_concurrent_body_reads <= 0:
            raise ValueError("learning body read concurrency must be positive")
        if max_body_fragments <= 0:
            raise ValueError("learning body fragment limit must be positive")
        self.app = app
        self.max_bytes = max_bytes
        self.read_timeout_seconds = read_timeout_seconds
        self.max_concurrent_body_reads = max_concurrent_body_reads
        self.max_body_fragments = max_body_fragments
        self._in_flight_body_reads = 0
        self._admission_lock = asyncio.Lock()

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if not self._is_bounded_request(scope):
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        raw_length = headers.get(b"content-length")
        if raw_length is not None:
            try:
                declared_length = int(raw_length)
            except ValueError:
                await self._reject(send, status=422, detail="learning_content_length_invalid")
                return
            if declared_length < 0:
                await self._reject(send, status=422, detail="learning_content_length_invalid")
                return
            if declared_length > self.max_bytes:
                await self._reject(send, status=413, detail="learning_request_body_too_large")
                return

        if not await self._try_admit_body_read():
            await self._reject(send, status=503, detail="learning_request_body_capacity_exhausted")
            return

        try:
            try:
                async with asyncio.timeout(self.read_timeout_seconds):
                    messages = await self._read_bounded_messages(receive)
            except TimeoutError:
                await self._reject(send, status=408, detail="learning_request_body_timeout")
                return
            except _LearningBodyTooLargeError:
                await self._reject(send, status=413, detail="learning_request_body_too_large")
                return
            except _LearningBodyTooFragmentedError:
                await self._reject(send, status=413, detail="learning_request_body_too_fragmented")
                return
        finally:
            await self._release_body_read()

        index = 0

        async def replay_receive() -> dict[str, Any]:
            nonlocal index
            if index < len(messages):
                message = messages[index]
                index += 1
                return message
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)

    async def _read_bounded_messages(self, receive: Callable) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        received = 0
        fragments = 0
        while True:
            message = await receive()
            if message.get("type") != "http.request":
                messages.append(message)
                break
            fragments += 1
            if fragments > self.max_body_fragments:
                raise _LearningBodyTooFragmentedError
            received += len(message.get("body", b""))
            if received > self.max_bytes:
                raise _LearningBodyTooLargeError
            messages.append(message)
            if not message.get("more_body", False):
                break
        return messages

    async def _try_admit_body_read(self) -> bool:
        async with self._admission_lock:
            if self._in_flight_body_reads >= self.max_concurrent_body_reads:
                return False
            self._in_flight_body_reads += 1
            return True

    async def _release_body_read(self) -> None:
        async with self._admission_lock:
            self._in_flight_body_reads -= 1

    @staticmethod
    def _is_bounded_request(scope: dict[str, Any]) -> bool:
        path = str(scope.get("path", ""))
        return (
            scope.get("type") == "http"
            and scope.get("method") in _BODY_METHODS
            and any(
                path == prefix or path.startswith(f"{prefix}/")
                for prefix in _LEARNING_INGRESS_PREFIXES
            )
        )

    @staticmethod
    async def _reject(
        send: Callable[[dict[str, Any]], Awaitable[None]], *, status: int, detail: str
    ) -> None:
        titles = {
            408: "Request Timeout",
            413: "Content Too Large",
            422: "Unprocessable Content",
            503: "Service Unavailable",
        }
        body = json.dumps(
            {
                "type": "about:blank",
                "title": titles[status],
                "status": status,
                "detail": detail,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/problem+json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


__all__ = ["LearningRequestBodyLimitMiddleware"]
