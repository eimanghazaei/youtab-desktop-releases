"""Owner key lifecycle: isolated DB, real HTTP boundary and request-time dispatch."""

import asyncio
import shutil
from types import SimpleNamespace

import httpx
import pytest
from app.admin import registry_service as owner_registry
from app.auth import step_up_dep
from app.auth.dependencies import get_current_user
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.db.database import Base
from app.db.provider_credential_models import ProviderCredential
from app.engine_registry import connections
from app.engine_registry import provider_credentials as vault
from app.engine_registry import registry as registry_mod
from app.engine_registry.registry import REGISTRY_PATH, VersionedEngineRegistry
from app.main import app
from app.youtab_chat.executors.openai_compat import OpenAICompatExecutor
from app.youtab_chat.executors.protocol import ExecutionRequest, ExecutorRuntimeError
from app.youtab_chat.schemas import ChatMessageOut
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine, tables=[ProviderCredential.__table__])
    monkeypatch.setattr(vault, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(vault, "CommerceAdminSessionLocal", sessionmaker(bind=engine))
    monkeypatch.setenv("MFA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    path = tmp_path / "connections.json"
    monkeypatch.setattr(connections, "CONNECTIONS_PATH", path)
    connections.upsert_connection(connections.ProviderConnection(
        provider_id="test-provider", base_url="https://provider.example/v1",
        credential_mode="backend",
    ))
    yield engine
    engine.dispose()


def test_backend_key_rotation_revoke_and_encryption(isolated):
    vault.store("test-provider", "first-token")
    with vault.SessionLocal() as db:
        row = db.get(ProviderCredential, "test-provider")
        assert "first-token" not in row.ciphertext
    assert vault.load("test-provider") == "first-token"
    vault.store("test-provider", "second-token")
    assert vault.load("test-provider") == "second-token"
    assert connections.load_connections()["test-provider"].credential_present()
    vault.remove("test-provider")
    assert vault.load("test-provider") is None
    assert not connections.load_connections()["test-provider"].credential_present()


def test_owner_registration_stays_disabled_and_uncredentialed(isolated, monkeypatch, tmp_path):
    registry_path = tmp_path / "registry.json"
    shutil.copy(REGISTRY_PATH, registry_path)
    monkeypatch.setattr(owner_registry, "REGISTRY_PATH", registry_path)
    monkeypatch.setattr(registry_mod, "REGISTRY_PATH", registry_path)
    registry_mod.get_engine_registry.cache_clear()
    try:
        result = owner_registry.add_engine(
            engine_id="test-provider.probe", provider_id="test-provider", model_id="probe",
            base_url="https://provider.example/v1", auth_env_var=None,
            credential_mode="backend", actor="owner@test.invalid", apply=True,
        )
        assert result["credential_present"] is False
        assert connections.load_connections()["test-provider"].effective_credential_mode == "backend"
        engine = VersionedEngineRegistry.load(path=registry_path).engine_for("test-provider", "probe")
        assert engine.enabled is False
        assert engine.approved_routes == ()
    finally:
        registry_mod.get_engine_registry.cache_clear()


def test_owner_http_requires_role_and_step_up_without_echo(isolated, monkeypatch):
    path = "/v1/superadmin/engines/providers/test-provider/credential"
    client = TestClient(app)
    assert client.put(path, json={"api_key": "first-token"}).status_code == 401
    monkeypatch.setattr(step_up_dep, "verify_step_up_token", lambda *a, **kw: None)
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "owner-1", "role": "admin"}
    try:
        assert client.put(path, json={"api_key": "first-token", "step_up_token": "proof"}).status_code == 403
        app.dependency_overrides[get_current_user] = lambda: {"user_id": "owner-1", "role": "super_admin"}
        assert client.put(path, json={"api_key": "first-token"}).status_code == 403
        response = client.put(path, json={"api_key": "first-token", "step_up_token": "proof"})
        assert response.status_code == 200
        assert response.json() == {"provider_id": "test-provider", "credential_present": True}
        assert "first-token" not in response.text
        rotated = client.put(path, json={"api_key": "second-token", "step_up_token": "proof"})
        assert rotated.status_code == 200
        assert vault.load("test-provider") == "second-token"
        malformed = client.put(path, json={"api_key": {"value": "secret-must-not-echo"}, "step_up_token": "proof"})
        assert malformed.status_code == 400
        assert "secret-must-not-echo" not in malformed.text
        assert client.put(path.replace("test-provider", "moonshot"), json={"api_key": "bad-target", "step_up_token": "proof"}).status_code == 404
        response = client.request("DELETE", path, json={"step_up_token": "proof"})
        assert response.status_code == 200
        assert not vault.present("test-provider")
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_missing_or_revoked_key_never_starts_http(isolated):
    calls = []
    executor = OpenAICompatExecutor(
        base_url="https://provider.example/v1",
        auth_token_provider=lambda: vault.load("test-provider"),
        transport=httpx.MockTransport(lambda req: calls.append(req) or httpx.Response(200)),
    )
    request = SimpleNamespace(model_identity=SimpleNamespace(provider="test-provider", variant="x"))
    with pytest.raises(ExecutorRuntimeError, match="credential_unavailable"):
        executor._build_client(request)
    assert calls == []
    execution = ExecutionRequest(
        model_identity=ModelIdentity(provider="test-provider", family=ModelFamily.QWEN, variant="x"),
        messages=[ChatMessageOut(id="u", thread_id="t", sequence=0, role="user", content="test")],
    )
    with pytest.raises(ExecutorRuntimeError, match="credential_unavailable"):
        asyncio.run(executor.execute(execution))
    assert calls == []
    vault.store("test-provider", "first-token")
    client = executor._build_client(request)
    assert client.headers["Authorization"] == "Bearer first-token"
    vault.remove("test-provider")
    with pytest.raises(ExecutorRuntimeError, match="credential_unavailable"):
        executor._build_client(request)
    assert calls == []


def test_missing_encryption_root_refuses_storage_and_read(isolated, monkeypatch):
    vault.store("test-provider", "first-token")
    monkeypatch.delenv("MFA_ENCRYPTION_KEY")
    with pytest.raises(vault.ProviderCredentialError, match="encryption unavailable"):
        vault.store("test-provider", "second-token")
    with pytest.raises(vault.ProviderCredentialError, match="encryption unavailable"):
        vault.load("test-provider")


@pytest.mark.parametrize("writer_url,role", [
    ("", ""), ("not-a-dsn", "owner"),
    ("postgresql://runtime@localhost/db", "owner"),
])
def test_production_writer_requires_declared_admin_identity(isolated, monkeypatch, writer_url, role):
    monkeypatch.setattr(vault, "get_settings", lambda: SimpleNamespace(
        is_production=True, commerce_admin_database_url=writer_url,
        db_commerce_admin_role=role,
    ))
    with pytest.raises(vault.ProviderCredentialError, match="writer unavailable"):
        vault.store("test-provider", "first-token")
    with pytest.raises(vault.ProviderCredentialError, match="writer unavailable"):
        vault.remove("test-provider")
    assert vault.load("test-provider") is None


@pytest.mark.parametrize("mode,env,valid", [
    ("backend", None, True), ("none", None, True), ("environment", "MODEL_API_KEY", True),
    ("backend", "MODEL_API_KEY", False), ("environment", None, False), ("unknown", None, False),
])
def test_credential_modes_are_exact(mode, env, valid):
    values = {"provider_id": "probe", "base_url": "https://provider.example/v1",
              "credential_mode": mode, "auth_env_var": env}
    if valid:
        assert connections.ProviderConnection(**values).effective_credential_mode == mode
    else:
        with pytest.raises(ValueError):
            connections.ProviderConnection(**values)


@pytest.mark.parametrize("url", [
    "https://user:pass@provider.example/v1", "https://provider.example/v1?token=bad",
    "https://provider.example/v1#secret", "https:///v1",
])
def test_provider_url_rejects_embedded_credentials_and_ambiguous_target(url):
    with pytest.raises(ValueError):
        connections.ProviderConnection(provider_id="probe", base_url=url)
