"""WP-12 per-operation resource controls without Memory capability loss."""

from __future__ import annotations

import asyncio
import json
import pathlib
import threading
import time
from datetime import UTC, datetime

import pytest
from app.auth.dependencies import get_current_user
from app.memory import resource_security
from app.memory import routes as memory_routes
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import MemoryBus
from app.memory.config import MemoryConfig
from app.memory.limits import (
    MAX_PUBLIC_MEMORY_REQUEST_BYTES,
    MAX_PUBLIC_REMEMBER_CONTENT_BYTES,
    MAX_PUBLIC_REMEMBER_LABEL_BYTES,
    MAX_PUBLIC_REMEMBER_TAGS,
)
from app.memory.pii import RegexPIIDetector
from app.memory.resource_security import (
    MemoryProviderWorkRefusedError,
    MemoryRequestBodyLimitMiddleware,
    run_bounded_provider_work,
)
from app.memory.types import EventSource, MemoryEvent, MemoryKind, MemoryScope, RecallContinuation
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = pathlib.Path(__file__).resolve().parents[4]


async def _exercise_body_middleware(
    chunks: list[bytes], *, max_bytes: int, content_length: int | None = None
) -> tuple[list[dict], list[bytes]]:
    delivered: list[bytes] = []
    sent: list[dict] = []
    pending = list(chunks)

    async def receive() -> dict:
        body = pending.pop(0)
        return {
            "type": "http.request",
            "body": body,
            "more_body": bool(pending),
        }

    async def send(message: dict) -> None:
        sent.append(message)

    async def app(_scope: dict, bounded_receive, app_send) -> None:
        while True:
            message = await bounded_receive()
            delivered.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        await app_send({"type": "http.response.start", "status": 204, "headers": []})
        await app_send({"type": "http.response.body", "body": b""})

    headers = []
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode("ascii")))
    middleware = MemoryRequestBodyLimitMiddleware(app, max_bytes=max_bytes)
    await middleware(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/memory/remember",
            "headers": headers,
        },
        receive,
        send,
    )
    return sent, delivered


def test_content_length_refuses_before_body_or_application_work() -> None:
    sent, delivered = asyncio.run(
        _exercise_body_middleware([b"never-read"], max_bytes=8, content_length=9)
    )

    assert sent[0]["status"] == 413
    assert delivered == []
    assert json.loads(sent[1]["body"])["detail"] == "memory_request_body_too_large"


def test_streaming_counter_refuses_missing_content_length() -> None:
    sent, delivered = asyncio.run(_exercise_body_middleware([b"1234", b"56789"], max_bytes=8))

    assert delivered == [b"1234"]
    assert sent[0]["status"] == 413


def test_body_budget_preserves_an_admitted_request_byte_for_byte() -> None:
    chunks = [b'{"content":"durable ', b"memory" + b'"}']
    sent, delivered = asyncio.run(_exercise_body_middleware(chunks, max_bytes=64))

    assert sent[0]["status"] == 204
    assert delivered == chunks


def test_resource_limits_are_declared_in_the_production_environment() -> None:
    compose = (REPO / "docker-compose.production.yml").read_text(encoding="utf-8")
    names = {
        "MEMORY_MAX_PUBLIC_REQUEST_BYTES",
        "MEMORY_MAX_PROVIDER_CALL_SECONDS",
        "MEMORY_MAX_PROVIDER_OPERATION_SECONDS",
        "MEMORY_MAX_PROVIDER_WORKERS",
        "MEMORY_MAX_PROVIDER_PENDING_CALLS",
    }

    for name in names:
        assert f"{name}: ${{{name}:-}}" in compose


def test_body_budget_preserves_the_largest_typed_recall_continuation() -> None:
    continuation = RecallContinuation(
        query_fingerprint="a" * 64,
        pending_episodic_ids=[f"00000000-0000-0000-0000-{index:012d}" for index in range(1_000)],
        pending_reflective_ids=[f"10000000-0000-0000-0000-{index:012d}" for index in range(1_000)],
    )
    request = memory_routes.PublicRecallRequest(
        query="q" * MAX_PUBLIC_REMEMBER_CONTENT_BYTES,
        tags_any=["a" * MAX_PUBLIC_REMEMBER_LABEL_BYTES] * MAX_PUBLIC_REMEMBER_TAGS,
        tags_all=["b" * MAX_PUBLIC_REMEMBER_LABEL_BYTES] * MAX_PUBLIC_REMEMBER_TAGS,
        continuation=continuation,
    )

    assert len(request.model_dump_json().encode("utf-8")) <= MAX_PUBLIC_MEMORY_REQUEST_BYTES


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/memory/remember", {"content": "remember this"}),
        ("/v1/memory/recall", {"query": "recall this"}),
        ("/v1/memory/reflect", {"max_questions": 1}),
    ],
)
def test_provider_resource_refusal_is_a_truthful_503(monkeypatch, path: str, body: dict) -> None:
    class RefusingBus:
        async def remember(self, _event):
            raise MemoryProviderWorkRefusedError("provider unavailable")

        async def recall(self, _query):
            raise MemoryProviderWorkRefusedError("provider unavailable")

        async def reflect(self, _scope):
            raise MemoryProviderWorkRefusedError("provider unavailable")

    app = FastAPI()
    app.include_router(memory_routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-resource",
        "user_id": "user-resource",
    }
    monkeypatch.setattr(memory_routes, "get_memory_bus", RefusingBus)
    monkeypatch.setattr(memory_routes, "check_scoped_rate_limit", lambda **_kwargs: True)
    monkeypatch.setattr(
        memory_routes,
        "_private_workspace_for",
        lambda user, *_required: WorkspaceScope(
            tenant_id=user["tenant_id"],
            workspace_id="workspace-resource",
            user_id=user["user_id"],
            membership_id="membership-resource",
            membership_generation=1,
            authorization_version=1,
            workspace_epoch=1,
            workspace_kind=WorkspaceKind.PRIVATE,
            capabilities=frozenset(
                {WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT}
            ),
        ),
    )

    response = TestClient(app).post(path, json=body)

    assert response.status_code == 503
    assert response.json() == {"detail": "memory_provider_work_refused"}


def test_timed_out_provider_retains_capacity_until_real_work_exits(monkeypatch) -> None:
    release = threading.Event()
    executor = resource_security._BoundedDaemonExecutor(workers=1, pending=1)
    monkeypatch.setattr(resource_security, "_provider_executor", executor)
    monkeypatch.setattr(resource_security, "MAX_MEMORY_PROVIDER_CALL_SECONDS", 0.01)

    async def scenario() -> None:
        with pytest.raises(MemoryProviderWorkRefusedError, match="timed out"):
            await run_bounded_provider_work(lambda: release.wait(), phase="test")
        with pytest.raises(MemoryProviderWorkRefusedError, match="capacity exhausted"):
            await run_bounded_provider_work(lambda: "must-not-run", phase="test")

    try:
        asyncio.run(scenario())
    finally:
        release.set()


def test_outer_operation_timeout_retains_provider_capacity(monkeypatch) -> None:
    release = threading.Event()
    executor = resource_security._BoundedDaemonExecutor(workers=1, pending=1)
    monkeypatch.setattr(resource_security, "_provider_executor", executor)
    monkeypatch.setattr(resource_security, "MAX_MEMORY_PROVIDER_CALL_SECONDS", 30)

    async def scenario() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await run_bounded_provider_work(lambda: release.wait(), phase="test")
        with pytest.raises(MemoryProviderWorkRefusedError, match="capacity exhausted"):
            await run_bounded_provider_work(lambda: "must-not-run", phase="test")

    try:
        asyncio.run(scenario())
    finally:
        release.set()


def test_mutable_embedding_provider_is_not_called_concurrently() -> None:
    class ObservedEmbedding:
        def __init__(self) -> None:
            self.guard = threading.Lock()
            self.active = 0
            self.max_active = 0

        def embed(self, _texts: list[str]) -> list[list[float]]:
            with self.guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.02)
            with self.guard:
                self.active -= 1
            return [[1.0]]

    class Importance:
        def score(self, _event: MemoryEvent) -> float:
            return 1.0

    provider = ObservedEmbedding()
    bus = MemoryBus(
        store=object(),
        embeddings=provider,
        importance=Importance(),
        pii=RegexPIIDetector(),
        config=MemoryConfig(),
    )

    async def scenario() -> None:
        await asyncio.gather(
            run_bounded_provider_work(lambda: bus._embed_with_provider_lock(["one"]), phase="test"),
            run_bounded_provider_work(lambda: bus._embed_with_provider_lock(["two"]), phase="test"),
        )

    asyncio.run(scenario())

    assert provider.max_active == 1


def test_provider_failure_is_not_returned_as_success(monkeypatch) -> None:
    executor = resource_security._BoundedDaemonExecutor(workers=1, pending=1)
    monkeypatch.setattr(resource_security, "_provider_executor", executor)

    def fail() -> str:
        raise RuntimeError("provider exploded")

    with pytest.raises(MemoryProviderWorkRefusedError, match="provider failed"):
        asyncio.run(run_bounded_provider_work(fail, phase="embedding"))


def test_embedding_failure_cannot_become_a_successful_durable_write() -> None:
    class FailingEmbedding:
        def embed(self, _texts: list[str]) -> list[list[float]]:
            raise RuntimeError("embedding unavailable")

    class Importance:
        name = "resource-security-test"

        def score(self, _event: MemoryEvent) -> float:
            return 1.0

    class StoreThatMustNotWrite:
        def insert_episodic(self, **_kwargs):
            pytest.fail("provider failure must refuse before durable persistence")

    event = MemoryEvent(
        scope=MemoryScope(tenant_id="tenant-resource", user_id="user-resource"),
        authority=personal_write_authority(
            tenant_id="tenant-resource",
            user_id="user-resource",
            agent_id=None,
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.PERSONAL_CONTINUITY,
            consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
            retention_class=MemoryRetentionClass.USER_MANAGED,
            source_surface="wp12-resource-security-test",
            correlation_id="resource-security-write",
        ),
        kind=MemoryKind.EPISODIC,
        source=EventSource.USER_ASSERTION,
        content="This useful memory must be stored only with a retrievable embedding.",
        occurred_at=datetime.now(UTC),
    )
    bus = MemoryBus(
        store=StoreThatMustNotWrite(),
        embeddings=FailingEmbedding(),
        importance=Importance(),
        pii=RegexPIIDetector(),
        config=MemoryConfig(),
    )

    with pytest.raises(MemoryProviderWorkRefusedError, match="embedding provider failed"):
        asyncio.run(bus.remember(event))
