"""ASGI + PostgreSQL proof that Learning adoption rejects cross-tenant BOLA.

The authenticated principal is a ``super_admin`` in tenant A while every
requested binding belongs to tenant B.  Each public route must reject before
the transaction-local PostgreSQL RLS principal is selected and must leave the
complete Learning authority schema unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import jwt
import sqlalchemy as sa
from app.auth.dependencies import get_current_user
from app.auth.step_up_models import SCOPE_LEARNING_ADOPTION
from app.learning_authority import routes
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

TENANT_A = "tenant-a"
TENANT_B = "tenant-b"
ADMIN_ID = "cross-tenant-admin"
JWT_SECRET = "wp13-cross-tenant-step-up-test-secret"
PREFIX = "/v1/superadmin/learning-adoption"


def _principal() -> dict[str, object]:
    return {
        "user_id": ADMIN_ID,
        "username": "cross-tenant-admin@example.test",
        "role": "super_admin",
        "tenant_id": TENANT_A,
        "must_change_password": False,
        "mfa_enabled": True,
    }


def _step_up_token() -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {
            "sub": ADMIN_ID,
            "type": "step_up",
            "scope": SCOPE_LEARNING_ADOPTION,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=5)).timestamp()),
            "jti": "wp13-cross-tenant-asgi-pg",
        },
        JWT_SECRET,
        algorithm="HS256",
    )


def _session_dependency(connection: sa.Connection) -> Iterator[Session]:
    with Session(bind=connection, join_transaction_mode="create_savepoint") as session:
        yield session


def _learning_row_counts(connection: sa.Connection, schema: str) -> dict[str, int]:
    tables = connection.scalars(
        sa.text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema=:schema AND table_name LIKE 'learning_%' "
            "ORDER BY table_name"
        ),
        {"schema": schema},
    ).all()
    return {
        table: int(connection.scalar(sa.text(f'SELECT count(*) FROM "{schema}"."{table}"')) or 0)
        for table in tables
    }


def _binding() -> dict[str, object]:
    return {
        "tenant_id": TENANT_B,
        "product_id": "simorgh",
        "learning_plane": "adapter",
        "binding_key": "production",
    }


def test_cross_tenant_super_admin_routes_deny_before_rls_and_do_not_mutate_postgres(
    learning_db: tuple[sa.Engine, sa.Connection, str], monkeypatch
) -> None:
    _engine, connection, schema = learning_db
    rls_bind_attempts: list[object] = []

    def forbidden_rls_bind(*args, **kwargs) -> None:
        rls_bind_attempts.append((args, kwargs))
        raise AssertionError("cross-tenant request reached PostgreSQL RLS binding")

    monkeypatch.setenv("JWT_SECRET", JWT_SECRET)
    monkeypatch.setattr(routes, "apply_database_principal", forbidden_rls_bind)

    def database_session() -> Iterator[Session]:
        yield from _session_dependency(connection)

    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = _principal
    app.dependency_overrides[routes.adoption_db] = database_session
    app.dependency_overrides[routes.db] = database_session

    before = _learning_row_counts(connection, schema)
    assert before
    headers = {"X-Step-Up-Token": _step_up_token()}
    binding = _binding()
    requests = (
        (
            "post",
            f"{PREFIX}/adopt",
            {
                "event_id": "cross-tenant-adopt",
                "binding": binding,
                "candidate_id": "candidate-b",
                "eligibility_id": "eligibility-b",
                "expected_generation": 0,
                "idempotency_key": "cross-tenant-adopt-idempotency",
                "reason": "cross-tenant adoption must be denied",
            },
        ),
        (
            "post",
            f"{PREFIX}/rollback",
            {
                "event_id": "cross-tenant-rollback",
                "binding": binding,
                "expected_generation": 2,
                "exact_target_event_id": "tenant-b-event-1",
                "idempotency_key": "cross-tenant-rollback-idempotency",
                "reason": "cross-tenant rollback must be denied",
            },
        ),
        (
            "post",
            f"{PREFIX}/revoke",
            {
                "event_id": "cross-tenant-revoke",
                "binding": binding,
                "expected_generation": 1,
                "idempotency_key": "cross-tenant-revoke-idempotency",
                "reason": "cross-tenant revocation must be denied",
            },
        ),
    )

    with TestClient(app, raise_server_exceptions=True) as client:
        for method, path, body in requests:
            response = client.request(method, path, json=body, headers=headers)
            assert response.status_code == 403
            assert response.json() == {"detail": "learning_adoption_tenant_authority_mismatch"}

        resolved = client.get(
            f"{PREFIX}/binding",
            params=binding,
        )
        assert resolved.status_code == 403
        assert resolved.json() == {"detail": "learning_adoption_tenant_authority_mismatch"}

    assert rls_bind_attempts == []
    assert _learning_row_counts(connection, schema) == before
