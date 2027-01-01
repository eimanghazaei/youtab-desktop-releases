"""Regression tests for legacy routes that must never bypass platform auth."""

from types import SimpleNamespace

from app.auth.dependencies import get_current_user, get_current_user_row
from app.orgs.routes import router as orgs_router
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _orgs_client(*, principal: dict | None = None) -> TestClient:
    app = FastAPI()
    app.include_router(orgs_router)
    if principal is not None:
        app.dependency_overrides[get_current_user] = lambda: principal
        app.dependency_overrides[get_current_user_row] = lambda: SimpleNamespace(
            role=principal.get("role"), permissions=[]
        )
    return TestClient(app)


def test_org_management_rejects_unauthenticated_requests() -> None:
    client = _orgs_client()

    response = client.get("/v1/orgs")

    assert response.status_code == 401


def test_org_management_rejects_authenticated_non_owner() -> None:
    client = _orgs_client(
        principal={
            "user_id": "tenant-admin-a",
            "username": "tenant-admin-a",
            "role": "tenant_admin",
            "tenant_id": "tenant-a",
        }
    )

    response = client.post("/v1/orgs/users/victim/role/super_admin")

    assert response.status_code == 403
