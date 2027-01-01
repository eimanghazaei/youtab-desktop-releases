"""Slow-body and admission security for public Learning ingress."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable

from app.learning_authority.resource_security import LearningRequestBodyLimitMiddleware

LEARNING_PATH = "/v1/superadmin/learning-adoption/candidates"


async def _invoke(
    middleware: LearningRequestBodyLimitMiddleware,
    receive: Callable[[], Awaitable[dict]],
) -> tuple[list[dict], list[bool]]:
    sent: list[dict] = []
    called: list[bool] = []

    async def send(message: dict) -> None:
        sent.append(message)

    async def app(_scope: dict, replay_receive, app_send) -> None:
        called.append(True)
        while True:
            message = await replay_receive()
            if not message.get("more_body", False):
                break
        await app_send({"type": "http.response.start", "status": 204, "headers": []})
        await app_send({"type": "http.response.body", "body": b""})

    if middleware.app is None:
        middleware.app = app
    await middleware(
        {"type": "http", "method": "POST", "path": LEARNING_PATH, "headers": []},
        receive,
        send,
    )
    return sent, called


def test_stalled_body_times_out_before_downstream_parsing() -> None:
    async def scenario() -> tuple[list[dict], list[bool]]:
        stalled = asyncio.Event()

        async def receive() -> dict:
            await stalled.wait()
            raise AssertionError("unreachable")

        middleware = LearningRequestBodyLimitMiddleware(None, read_timeout_seconds=0.01)
        return await _invoke(middleware, receive)

    sent, called = asyncio.run(scenario())

    assert sent[0]["status"] == 408
    assert json.loads(sent[1]["body"])["detail"] == "learning_request_body_timeout"
    assert called == []


def test_slow_chunked_body_has_one_total_deadline() -> None:
    async def scenario() -> tuple[list[dict], list[bool]]:
        calls = 0

        async def receive() -> dict:
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"type": "http.request", "body": b"{", "more_body": True}
            await asyncio.sleep(0.05)
            return {"type": "http.request", "body": b"}", "more_body": False}

        middleware = LearningRequestBodyLimitMiddleware(None, read_timeout_seconds=0.01)
        return await _invoke(middleware, receive)

    sent, called = asyncio.run(scenario())

    assert sent[0]["status"] == 408
    assert called == []


def test_body_read_admission_refuses_concurrent_slow_reader() -> None:
    async def scenario() -> tuple[list[dict], list[bool], list[dict], list[bool]]:
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        async def first_receive() -> dict:
            first_started.set()
            await release_first.wait()
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def second_receive() -> dict:
            return {"type": "http.request", "body": b"{}", "more_body": False}

        middleware = LearningRequestBodyLimitMiddleware(
            None, read_timeout_seconds=1, max_concurrent_body_reads=1
        )
        first = asyncio.create_task(_invoke(middleware, first_receive))
        await first_started.wait()
        second_result = await _invoke(middleware, second_receive)
        release_first.set()
        first_result = await first
        return (*first_result, *second_result)

    first_sent, first_called, second_sent, second_called = asyncio.run(scenario())

    assert first_sent[0]["status"] == 204
    assert first_called == [True]
    assert second_sent[0]["status"] == 503
    assert json.loads(second_sent[1]["body"])["detail"] == (
        "learning_request_body_capacity_exhausted"
    )
    assert second_called == []


def test_complete_chunked_body_inside_deadline_is_replayed() -> None:
    async def scenario() -> tuple[list[dict], list[bool]]:
        chunks = [
            {"type": "http.request", "body": b"{", "more_body": True},
            {"type": "http.request", "body": b"}", "more_body": False},
        ]

        async def receive() -> dict:
            return chunks.pop(0)

        middleware = LearningRequestBodyLimitMiddleware(None, read_timeout_seconds=0.1)
        return await _invoke(middleware, receive)

    sent, called = asyncio.run(scenario())

    assert sent[0]["status"] == 204
    assert called == [True]


def test_rate_limit_is_outside_learning_body_buffering() -> None:
    from app.main import app
    from app.security.rate_limit_middleware import RateLimitMiddleware

    outer_to_inner = [item.cls for item in app.user_middleware]
    assert outer_to_inner.index(RateLimitMiddleware) < outer_to_inner.index(
        LearningRequestBodyLimitMiddleware
    )
