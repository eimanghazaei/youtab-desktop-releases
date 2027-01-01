"""The public Memory write accepts data, never attribution or authority."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from app.auth.dependencies import get_current_user
from app.db.user_models import User
from app.memory import routes
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import MemoryBus, ReflectionGenerationError
from app.memory.limits import (
    MAX_PUBLIC_REFLECTION_QUESTIONS_PER_GRANT,
    MAX_PUBLIC_REMEMBER_CONTENT_BYTES,
    MAX_PUBLIC_REMEMBER_ENTITIES,
    MAX_PUBLIC_REMEMBER_LABEL_BYTES,
    MAX_PUBLIC_REMEMBER_TAGS,
    RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN,
    REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN,
    WRITE_RATE_LIMIT_PER_TENANT_PER_MIN,
)
from app.memory.models import MemoryEpisodic
from app.memory.store import MemoryStore
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryRef,
    MemoryScope,
    RedactionState,
    ReflectionOutcome,
)
from app.memory.workspace_authority import (
    MemoryWorkspaceAuthorityDeniedError,
    MemoryWorkspaceAuthorityUnavailableError,
    resolve_private_memory_workspace,
)
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.models import WorkspaceMembershipRecord, WorkspaceRecord
from app.office.scope import WorkspaceScope
from app.security.rate_limit import ScopedRateLimitUnavailable
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select, text, update
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

_ORIGINAL_PRIVATE_WORKSPACE_FOR = routes._private_workspace_for


class _CapturingBus:
    def __init__(self) -> None:
        self.events: list[MemoryEvent] = []

    async def remember(self, event: MemoryEvent):
        self.events.append(event)
        return SimpleNamespace(dropped=False, model_dump=lambda: {"accepted": True})


class _ReflectingBus:
    def __init__(self) -> None:
        self.scopes = []

    async def reflect(self, scope):
        self.scopes.append(scope)
        return SimpleNamespace(model_dump=lambda: {"outcome": ReflectionOutcome.PERSISTED.value})


class _RecallingBus:
    def __init__(self) -> None:
        self.queries = []

    async def recall(self, query):
        self.queries.append(query)
        return SimpleNamespace(model_dump=lambda: {"hits": []})


class _Store:
    def __init__(self) -> None:
        self.events: list[MemoryEvent] = []

    def insert_episodic(self, *, event, **_kwargs):
        self.events.append(event)
        return MemoryRef(
            id="00000000-0000-0000-0000-000000000007",
            kind=MemoryKind.EPISODIC,
            tenant_id=event.scope.tenant_id,
        )


class _Embedding:
    name = "test-embedding"
    dim = 2
    is_semantic = False

    @staticmethod
    def embed(_texts):
        return [[0.1, 0.2]]


class _Importance:
    name = "test-importance"

    @staticmethod
    def score(_event):
        return 0.0


class _PII:
    name = "test-pii"

    @staticmethod
    def detect(_content):
        return []


def _workspace(
    tenant_id: str = "tenant-authoritative",
    user_id: str = "user-authoritative",
) -> WorkspaceScope:
    return WorkspaceScope(
        tenant_id=tenant_id,
        workspace_id=f"workspace-{user_id}",
        user_id=user_id,
        membership_id=f"membership-{user_id}",
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=frozenset(
            {WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT}
        ),
    )


def _persist_private_workspace(factory, *, tenant_id: str, user_id: str) -> WorkspaceScope:
    scope = _workspace(tenant_id, user_id)
    with factory() as db:
        db.add(
            User(
                id=user_id,
                org_id=tenant_id,
                username=user_id,
                hashed_password="test-only",
                role="viewer",
                active=True,
                locked=False,
            )
        )
        db.flush()
        db.add(
            WorkspaceRecord(
                id=scope.workspace_id,
                tenant_id=tenant_id,
                kind=WorkspaceKind.PRIVATE.value,
                state="active",
                display_name="Evidence private workspace",
                private_owner_user_id=user_id,
                organization_id=None,
                version=1,
                authority_epoch=scope.workspace_epoch,
                created_by_user_id=user_id,
            )
        )
        db.flush()
        db.add(
            WorkspaceMembershipRecord(
                id=scope.membership_id,
                tenant_id=tenant_id,
                workspace_id=scope.workspace_id,
                user_id=user_id,
                generation=scope.membership_generation,
                role="owner",
                state="active",
                authorization_version=scope.authorization_version,
                granted_by_user_id=user_id,
                activated_at=datetime.now(UTC),
            )
        )
        db.commit()
    return resolve_private_memory_workspace(
        principal_user_id=user_id,
        required_capabilities={
            WorkspaceCapability.READ_CONTENT,
            WorkspaceCapability.WRITE_CONTENT,
        },
        session_factory=factory,
    )


@pytest.fixture(autouse=True)
def _resolved_private_workspace(monkeypatch):
    monkeypatch.setattr(
        routes,
        "_private_workspace_for",
        lambda user, *_required: _workspace(user["tenant_id"], user["user_id"]),
    )


def _real_low_score_bus():
    store = _Store()
    return MemoryBus(
        store=store,
        embeddings=_Embedding(),
        importance=_Importance(),
        pii=_PII(),
        config=object(),
    ), store


@pytest.fixture
def public_memory_client(monkeypatch):
    bus = _CapturingBus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-authoritative",
        "user_id": "user-authoritative",
        "role": "operator",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    return TestClient(app), bus


@pytest.fixture
def public_recall_client(monkeypatch):
    bus = _RecallingBus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-authoritative",
        "user_id": "user-authoritative",
        "role": "operator",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    monkeypatch.setattr(routes, "check_scoped_rate_limit", lambda **_kwargs: True)
    return TestClient(app), bus


@pytest.mark.parametrize(
    "reserved,value",
    [
        ("tenant_id", "tenant-attacker"),
        ("user_id", "user-victim"),
        ("workspace_id", "workspace-forged"),
        ("agent_id", "agent-forged"),
        ("run_id", "run-forged"),
        ("purpose", "export"),
        ("consent", True),
        ("retention", "forever"),
        ("grant_epoch", 999),
    ],
)
def test_public_recall_rejects_authority_and_attribution_fields(
    public_recall_client, reserved, value
):
    client, bus = public_recall_client

    response = client.post(
        "/v1/memory/recall",
        json={"query": "What does the user prefer?", reserved: value},
    )

    assert response.status_code == 422
    assert bus.queries == []


def test_public_recall_binds_identity_on_the_server(public_recall_client):
    client, bus = public_recall_client

    response = client.post(
        "/v1/memory/recall",
        json={
            "query": "What does the user prefer?",
            "kinds": ["episodic"],
            "tags_any": [" preference "],
        },
    )

    assert response.status_code == 200
    assert response.json() == {"hits": []}
    assert len(bus.queries) == 1
    query = bus.queries[0]
    assert query.scope == MemoryScope(
        tenant_id="tenant-authoritative",
        user_id="user-authoritative",
        workspace=_workspace(),
    )
    assert query.scope.agent_id is None
    assert query.scope.run_id is None
    assert query.kinds == [MemoryKind.EPISODIC]
    assert query.tags_any == ["preference"]


def test_public_recall_rate_limit_refuses_before_embedding_or_database_work(monkeypatch):
    bus = _RecallingBus()
    principal = uuid4().hex
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": f"tenant-recall-rate-{principal}",
        "user_id": "user-recall-rate",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    client = TestClient(app)

    for _ in range(RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN):
        assert client.post("/v1/memory/recall", json={"query": "continue"}).status_code == 200
    refused = client.post("/v1/memory/recall", json={"query": "continue"})

    assert refused.status_code == 429
    assert refused.json() == {"detail": "memory_recall_rate_limit_exceeded"}
    assert len(bus.queries) == RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN


def test_public_recall_reports_enforcement_outage_before_bus(monkeypatch):
    bus = _RecallingBus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-recall-outage",
        "user_id": "user-recall-outage",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    monkeypatch.setattr(
        routes,
        "check_scoped_rate_limit",
        lambda **_kwargs: (_ for _ in ()).throw(
            ScopedRateLimitUnavailable("rate_limit:memory_public_recall")
        ),
    )

    response = TestClient(app).post("/v1/memory/recall", json={"query": "continue"})

    assert response.status_code == 503
    assert response.json() == {"detail": "memory_recall_enforcement_unavailable"}
    assert bus.queries == []


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (
            MemoryWorkspaceAuthorityUnavailableError("database unavailable"),
            503,
            "memory_workspace_authority_unavailable",
        ),
        (
            MemoryWorkspaceAuthorityDeniedError("not current"),
            403,
            "memory_workspace_not_available",
        ),
    ],
)
def test_public_recall_refuses_workspace_authority_failure_before_bus(
    monkeypatch, error, status, detail
):
    bus = _RecallingBus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-authoritative",
        "user_id": "user-authoritative",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    monkeypatch.setattr(
        routes,
        "_private_workspace_for",
        _ORIGINAL_PRIVATE_WORKSPACE_FOR,
    )
    monkeypatch.setattr(
        "app.memory.http_authority.resolve_private_memory_workspace",
        lambda **_kwargs: (_ for _ in ()).throw(error),
    )

    response = TestClient(app).post("/v1/memory/recall", json={"query": "continue"})

    assert response.status_code == status
    assert response.json() == {"detail": detail}
    assert bus.queries == []


@pytest.mark.parametrize(
    "reserved,value",
    [
        ("tenant_id", "tenant-attacker"),
        ("user_id", "user-victim"),
        ("role", "super_admin"),
        ("agent_id", "agent-forged"),
        ("run_id", "run-forged"),
        ("workspace_id", "workspace-forged"),
        ("purpose", "export"),
        ("consent", True),
        ("source", "system"),
        ("kind", "short_term"),
        ("importance_hint", 1.0),
        ("confidence", 1.0),
        ("provenance", {"force_persist": True, "engine_ref": "forged"}),
        ("parent_id", "00000000-0000-0000-0000-000000000001"),
    ],
)
def test_public_remember_rejects_authority_and_attribution_fields(
    public_memory_client, reserved, value
):
    client, bus = public_memory_client

    response = client.post(
        "/v1/memory/remember",
        json={"content": "low-value attacker marker", reserved: value},
    )

    assert response.status_code == 422
    errors = response.json()["detail"]
    assert any(
        error["type"] == "extra_forbidden" and error["loc"] == ["body", reserved]
        for error in errors
    )
    assert bus.events == []


def test_public_remember_binds_identity_and_provenance_on_the_server(public_memory_client):
    client, bus = public_memory_client

    response = client.post(
        "/v1/memory/remember",
        json={
            "content": "User prefers concise Persian answers.",
            "tags": [" preference "],
            "entities": [" Persian "],
        },
    )

    assert response.status_code == 200
    assert response.json() == {"accepted": True}
    assert len(bus.events) == 1
    event = bus.events[0]
    assert event.scope == MemoryScope(
        tenant_id="tenant-authoritative",
        user_id="user-authoritative",
        workspace=_workspace(),
    )
    assert event.scope.agent_id is None
    assert event.scope.run_id is None
    assert event.provenance == {
        "surface": "public_memory_api",
        "authority": "authenticated_principal",
        "content_trust": "unverified_user_input",
    }
    assert event.kind is MemoryKind.EPISODIC
    assert event.source is EventSource.USER_ASSERTION
    assert event.tags == ["preference"]
    assert event.entities == ["Persian"]
    assert event.importance_hint is None
    assert event.confidence == 0.5


def test_public_remember_rejects_content_above_utf8_byte_budget(public_memory_client):
    client, bus = public_memory_client

    response = client.post(
        "/v1/memory/remember",
        json={"content": "é" * (MAX_PUBLIC_REMEMBER_CONTENT_BYTES // 2 + 1)},
    )

    assert response.status_code == 422
    assert bus.events == []


def test_public_remember_accepts_content_at_utf8_byte_budget(public_memory_client):
    client, bus = public_memory_client

    response = client.post(
        "/v1/memory/remember",
        json={"content": "a" * MAX_PUBLIC_REMEMBER_CONTENT_BYTES},
    )

    assert response.status_code == 200
    assert len(bus.events) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("tags", ["tag"] * (MAX_PUBLIC_REMEMBER_TAGS + 1)),
        ("entities", ["entity"] * (MAX_PUBLIC_REMEMBER_ENTITIES + 1)),
        ("tags", ["é" * (MAX_PUBLIC_REMEMBER_LABEL_BYTES // 2 + 1)]),
        ("entities", ["   "]),
    ],
)
def test_public_remember_rejects_unbounded_or_empty_labels(public_memory_client, field, value):
    client, bus = public_memory_client

    response = client.post(
        "/v1/memory/remember",
        json={"content": "bounded content", field: value},
    )

    assert response.status_code == 422
    assert bus.events == []


def test_public_remember_rate_limit_refuses_before_bus_effects(monkeypatch):
    bus = _CapturingBus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-rate-proof",
        "user_id": "user-rate-proof",
        "role": "operator",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    client = TestClient(app)

    for index in range(WRITE_RATE_LIMIT_PER_TENANT_PER_MIN):
        response = client.post(
            "/v1/memory/remember",
            json={"content": f"explicit memory {index}"},
        )
        assert response.status_code == 200

    refused = client.post(
        "/v1/memory/remember",
        json={"content": "must not reach the bus"},
    )

    assert refused.status_code == 429
    assert refused.json() == {"detail": "memory_write_rate_limit_exceeded"}
    assert len(bus.events) == WRITE_RATE_LIMIT_PER_TENANT_PER_MIN


def test_public_remember_reports_enforcement_outage_without_bus_effects(
    public_memory_client, monkeypatch
):
    client, bus = public_memory_client

    def unavailable(**_kwargs):
        raise ScopedRateLimitUnavailable("rate_limit:memory_public_write")

    monkeypatch.setattr(routes, "check_scoped_rate_limit", unavailable)

    response = client.post(
        "/v1/memory/remember",
        json={"content": "must not become an unbounded write"},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "memory_write_enforcement_unavailable"}
    assert bus.events == []


def test_public_remember_never_reports_a_dropped_write_as_success(
    public_memory_client, monkeypatch
):
    client, bus = public_memory_client

    async def dropped(_event):
        return SimpleNamespace(dropped=True, model_dump=lambda: {"dropped": True})

    monkeypatch.setattr(bus, "remember", dropped)

    response = client.post(
        "/v1/memory/remember",
        json={"content": "must not become a green no-op"},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "memory_write_not_persisted"}


@pytest.mark.parametrize(
    "reserved,value",
    [
        ("agent_id", "agent-forged"),
        ("tenant_id", "tenant-forged"),
        ("user_id", "user-victim"),
        ("workspace_id", "workspace-forged"),
    ],
)
def test_public_reflect_rejects_authority_fields_before_bus(monkeypatch, reserved, value):
    bus = _ReflectingBus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-authoritative",
        "user_id": "user-authoritative",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)

    response = TestClient(app).post("/v1/memory/reflect", json={reserved: value})

    assert response.status_code == 422
    assert bus.scopes == []


def test_public_reflect_binds_identity_and_enforces_total_grant_question_policy(monkeypatch):
    bus = _ReflectingBus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-authoritative",
        "user_id": "user-authoritative",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    monkeypatch.setattr(routes, "check_scoped_rate_limit", lambda **_kwargs: True)
    client = TestClient(app)

    accepted = client.post(
        "/v1/memory/reflect",
        json={"horizon_hours": 24, "max_questions": 40},
    )
    staged = client.post(
        "/v1/memory/reflect",
        json={"max_questions": MAX_PUBLIC_REFLECTION_QUESTIONS_PER_GRANT + 1},
    )

    assert accepted.status_code == 200
    assert staged.status_code == 422
    assert len(bus.scopes) == 1
    assert bus.scopes[0].scope == MemoryScope(
        tenant_id="tenant-authoritative",
        user_id="user-authoritative",
        workspace=_workspace(),
    )


def test_public_reflect_rate_limit_refuses_before_model_or_memory_effects(monkeypatch):
    bus = _ReflectingBus()
    tenant_id = f"tenant-reflect-rate-{uuid4().hex}"
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": tenant_id,
        "user_id": "user-reflect-rate",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    client = TestClient(app)

    for _ in range(REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN):
        assert client.post("/v1/memory/reflect", json={}).status_code == 200
    refused = client.post("/v1/memory/reflect", json={})

    assert refused.status_code == 429
    assert refused.json() == {"detail": "memory_reflection_rate_limit_exceeded"}
    assert len(bus.scopes) == REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN


def test_public_reflect_reports_enforcement_outage_before_bus(monkeypatch):
    bus = _ReflectingBus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-reflect-outage",
        "user_id": "user-reflect-outage",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    monkeypatch.setattr(
        routes,
        "check_scoped_rate_limit",
        lambda **_kwargs: (_ for _ in ()).throw(
            ScopedRateLimitUnavailable("rate_limit:memory_public_reflect")
        ),
    )

    response = TestClient(app).post("/v1/memory/reflect", json={})

    assert response.status_code == 503
    assert response.json() == {"detail": "memory_reflection_enforcement_unavailable"}
    assert bus.scopes == []


def test_public_reflect_maps_malformed_generation_to_stable_failure(monkeypatch):
    bus = _ReflectingBus()

    async def fail(_scope):
        raise ReflectionGenerationError("malformed")

    bus.reflect = fail
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-reflect-malformed",
        "user_id": "user-reflect-malformed",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    monkeypatch.setattr(routes, "check_scoped_rate_limit", lambda **_kwargs: True)

    response = TestClient(app).post("/v1/memory/reflect", json={})

    assert response.status_code == 502
    assert response.json() == {"detail": "memory_reflection_generation_invalid"}


_POSTGRES_URL = os.getenv("MEMORY_ROUTE_TEST_DATABASE_URL", "")
_REQUIRE_POSTGRES = os.getenv("YOUTAB_REQUIRE_MEMORY_ROUTE_PG", "") == "1"
_ALLOW_DESTRUCTIVE = os.getenv("YOUTAB_MEMORY_ROUTE_ALLOW_DESTRUCTIVE", "") == "1"
_DISPOSABLE_DATABASE = "youtab_memory_route_test"


def test_public_route_receipt_matches_committed_postgres_row(monkeypatch):
    if not _POSTGRES_URL:
        if _REQUIRE_POSTGRES:
            pytest.fail(
                "YOUTAB_REQUIRE_MEMORY_ROUTE_PG=1 but " "MEMORY_ROUTE_TEST_DATABASE_URL is unset",
                pytrace=False,
            )
        pytest.skip("set MEMORY_ROUTE_TEST_DATABASE_URL to a disposable PostgreSQL")
    if not _POSTGRES_URL.startswith(("postgresql://", "postgresql+psycopg2://")):
        pytest.fail("MEMORY_ROUTE_TEST_DATABASE_URL must select PostgreSQL", pytrace=False)
    if not _ALLOW_DESTRUCTIVE:
        pytest.fail(
            "YOUTAB_MEMORY_ROUTE_ALLOW_DESTRUCTIVE=1 is required for the "
            "dedicated route-evidence database",
            pytrace=False,
        )

    engine = create_engine(_POSTGRES_URL, future=True)
    with engine.connect() as connection:
        database_name = connection.execute(text("SELECT current_database()"), {}).scalar_one()
    if database_name != _DISPOSABLE_DATABASE:
        engine.dispose()
        pytest.fail(
            f"refusing database {database_name!r}; only the dedicated "
            f"{_DISPOSABLE_DATABASE!r} evidence database is allowed",
            pytrace=False,
        )

    factory = sessionmaker(bind=engine, future=True)
    store = MemoryStore(session_factory=factory)
    bus = MemoryBus(
        store=store,
        embeddings=_Embedding(),
        importance=_Importance(),
        pii=_PII(),
        config=object(),
    )
    suffix = uuid4().hex
    tenant_id = f"pg-public-authority-{suffix}"
    user_id = f"pg-user-{suffix}"
    workspace = _persist_private_workspace(factory, tenant_id=tenant_id, user_id=user_id)
    content = f"committed public memory {suffix}"
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "role": "operator",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)
    monkeypatch.setattr(
        routes,
        "_private_workspace_for",
        lambda _user, *_required: workspace,
    )

    try:
        response = TestClient(app).post(
            "/v1/memory/remember",
            json={"content": content, "tags": ["durability-proof"]},
        )

        assert response.status_code == 200
        assert response.json()["dropped"] is False
        with engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT tenant_id, user_id, source, content, tags "
                        "FROM memory_episodic "
                        "WHERE tenant_id = :tenant_id AND user_id = :user_id"
                    ),
                    {"tenant_id": tenant_id, "user_id": user_id},
                )
                .mappings()
                .one()
            )
        assert row["source"] == EventSource.USER_ASSERTION.value
        assert row["content"] == content
        assert row["tags"] == ["durability-proof"]
        # Keep the real append-only trigger active, including during tests.
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as connection:
            connection.execute(
                text("DELETE FROM memory_authority_decisions WHERE tenant_id = :tenant"),
                {"tenant": tenant_id},
            )
    finally:
        # The owning runner disposes the strictly dedicated database. Row
        # deletion would violate retained authority and workspace evidence.
        engine.dispose()


def test_workspace_revoke_race_orders_before_or_after_memory_effect():
    if not _POSTGRES_URL:
        if _REQUIRE_POSTGRES:
            pytest.fail("required PostgreSQL Memory evidence URL is unset", pytrace=False)
        pytest.skip("set MEMORY_ROUTE_TEST_DATABASE_URL to a disposable PostgreSQL")
    if not _ALLOW_DESTRUCTIVE:
        pytest.fail("destructive opt-in is required for Memory race evidence", pytrace=False)

    engine = create_engine(_POSTGRES_URL, future=True)
    with engine.connect() as connection:
        assert (
            connection.execute(text("SELECT current_database()")).scalar_one()
            == _DISPOSABLE_DATABASE
        )
    factory = sessionmaker(bind=engine, future=True)
    store = MemoryStore(session_factory=factory)
    suffix = uuid4().hex
    tenant_id = f"pg-memory-race-{suffix}"
    user_id = f"user-{suffix}"
    workspace = _persist_private_workspace(factory, tenant_id=tenant_id, user_id=user_id)
    observe_race = threading.Event()
    lock_held = threading.Event()
    revoke_entered = threading.Event()
    revoke_committed = threading.Event()
    observe_race.set()

    def after_cursor_execute(_conn, _cursor, statement, _parameters, _context, _many):
        if (
            not observe_race.is_set()
            or "FOR UPDATE" not in statement
            or "workspace_memberships" not in statement
        ):
            return
        lock_held.set()
        assert revoke_entered.wait(timeout=5), "revoker did not reach the locked update"
        time.sleep(0.1)
        assert not revoke_committed.is_set(), "revocation crossed an in-flight effect lock"

    def write_once(correlation_id: str):
        memory_event = MemoryEvent(
            scope=MemoryScope(
                tenant_id=tenant_id,
                user_id=user_id,
                workspace=workspace,
            ),
            authority=personal_write_authority(
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=None,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.PERSONAL_CONTINUITY,
                consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
                retention_class=MemoryRetentionClass.USER_MANAGED,
                source_surface="workspace-race-evidence",
                correlation_id=correlation_id,
                workspace=workspace,
            ),
            source=EventSource.USER_ASSERTION,
            content="effect ordered against workspace revocation",
        )
        return store.insert_episodic(
            event=memory_event,
            embedding=None,
            importance=1.0,
            redacted_content=memory_event.content,
            redaction_state=RedactionState.NONE,
            pii_flags=[],
        )

    def revoke_membership():
        assert lock_held.wait(timeout=5), "writer did not acquire workspace authority lock"
        with factory() as db:
            revoke_entered.set()
            # Private workspaces must retain their active owner membership.
            # Account deactivation is a legal revocation of personal Memory
            # authority, and revalidation locks this same persisted User row.
            db.execute(update(User).where(User.id == user_id).values(active=False))
            db.commit()
        revoke_committed.set()

    sqlalchemy_event.listen(engine, "after_cursor_execute", after_cursor_execute)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            write_future = pool.submit(write_once, f"first:{suffix}")
            revoke_future = pool.submit(revoke_membership)
            first_ref = write_future.result(timeout=10)
            revoke_future.result(timeout=10)

        observe_race.clear()
        assert revoke_committed.is_set()
        with pytest.raises(MemoryWorkspaceAuthorityDeniedError):
            write_once(f"stale:{suffix}")
        with factory() as db:
            assert (
                db.scalar(
                    select(func.count())
                    .select_from(MemoryEpisodic)
                    .where(MemoryEpisodic.tenant_id == tenant_id)
                )
                == 1
            )
            assert db.get(MemoryEpisodic, str(first_ref.id)) is not None
    finally:
        sqlalchemy_event.remove(engine, "after_cursor_execute", after_cursor_execute)
        # Retain immutable evidence until the owning disposable DB is removed.
        engine.dispose()


def test_public_route_persists_low_score_user_assertion_through_real_bus(monkeypatch):
    bus, store = _real_low_score_bus()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-authoritative",
        "user_id": "user-authoritative",
        "role": "operator",
    }
    monkeypatch.setattr(routes, "get_memory_bus", lambda: bus)

    response = TestClient(app).post(
        "/v1/memory/remember",
        json={"content": "Remember this explicit preference."},
    )

    assert response.status_code == 200
    assert response.json()["dropped"] is False
    assert response.json()["embedded"] is True
    assert len(store.events) == 1
    event = store.events[0]
    assert event.source is EventSource.USER_ASSERTION
    assert event.scope == MemoryScope(
        tenant_id="tenant-authoritative",
        user_id="user-authoritative",
        workspace=_workspace(),
    )
    assert event.provenance["content_trust"] == "unverified_user_input"


@pytest.mark.asyncio
async def test_internal_memory_event_retains_real_force_persist_capability():
    """A low-score trusted event reaches storage through the real bus path."""

    bus, store = _real_low_score_bus()
    event = MemoryEvent(
        scope=MemoryScope(tenant_id="tenant-a", user_id="user-a", agent_id="agent-a"),
        authority=personal_write_authority(
            tenant_id="tenant-a",
            user_id="user-a",
            agent_id="agent-a",
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.CONSOLIDATION,
            consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
            retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
            source_surface="test_internal",
            correlation_id="test-force-persist",
        ),
        kind=MemoryKind.EPISODIC,
        content="Server-admitted continuity fact",
        provenance={"force_persist": True, "policy_epoch": "epoch-7"},
    )

    result = await bus.remember(event)

    assert result.dropped is False
    assert result.embedded is True
    assert store.events == [event]
