from app.auth.dependencies import get_current_user
from app.model_registry import routes as model_routes
from app.training import routes as training_routes
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient


def _client(*, role: str, actor_tenant: str = "admin-home") -> TestClient:
    app = FastAPI()
    app.include_router(training_routes.router)
    app.include_router(model_routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "global-admin",
        "tenant_id": actor_tenant,
        "role": role,
    }
    return TestClient(app)


def test_authenticated_global_admin_can_select_target_tenant(monkeypatch):
    observed = []
    monkeypatch.setattr(
        training_routes,
        "list_datasets",
        lambda *, tenant_id: observed.append(("datasets", tenant_id)) or [],
    )
    monkeypatch.setattr(
        model_routes,
        "list_models",
        lambda *, tenant_id: observed.append(("models", tenant_id)) or [],
    )

    client = _client(role="super_admin", actor_tenant="admin-home")
    assert client.get("/v1/training/datasets/customer-target").status_code == 200
    assert client.get("/v1/models/customer-target").status_code == 200
    assert observed == [("datasets", "customer-target"), ("models", "customer-target")]


def test_non_global_admin_cannot_authorize_target_locator(monkeypatch):
    called = False

    def must_not_run(*, tenant_id):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(training_routes, "list_datasets", must_not_run)
    response = _client(role="tenant_admin").get("/v1/training/datasets/customer-target")
    assert response.status_code == 403
    assert response.json()["detail"] == "insufficient_permissions"
    assert called is False


def test_authenticated_body_target_is_forwarded_not_actor_home(monkeypatch):
    observed = {}

    def register(req, *, tenant_id):
        observed.update(target=tenant_id, claimed=req.org_id)
        return {"dataset_id": "candidate", "status": "raw"}

    monkeypatch.setattr(training_routes, "register_dataset", register)
    response = _client(role="super_admin", actor_tenant="admin-home").post(
        "/v1/training/datasets/register",
        json={
            "org_id": "customer-target",
            "product_id": "product-a",
            "name": "candidate",
            "storage_path": "opaque://candidate/a",
        },
    )
    assert response.status_code == 200
    assert observed == {"target": "customer-target", "claimed": "customer-target"}


def test_legacy_object_mutation_payloads_remain_compatible_and_fail_closed(monkeypatch):
    observed = []

    def refuse(kind):
        def operation(subject=None, *args, tenant_id, **kwargs):
            subject = subject if subject is not None else kwargs["job_id"]
            object_id = getattr(subject, "model_id", subject)
            observed.append((kind, object_id, tenant_id))
            raise HTTPException(status_code=409, detail=f"{kind}_evidence_required")

        return operation

    monkeypatch.setattr(training_routes, "approve_dataset", refuse("dataset"))
    monkeypatch.setattr(training_routes, "update_training_job_status", refuse("training"))

    def register_candidate(req, *, tenant_id):
        observed.append(("version", req.model_id, tenant_id))
        return {
            "version_id": "candidate-version",
            "model_id": req.model_id,
            "version": req.version,
            "deployment_stage": "development",
            "is_production": False,
        }

    monkeypatch.setattr(model_routes, "register_model_version", register_candidate)
    monkeypatch.setattr(model_routes, "promote_model_version", refuse("model"))

    client = _client(role="super_admin")
    responses = [
        client.post("/v1/training/datasets/approve", json={"dataset_id": "dataset-1"}),
        client.post(
            "/v1/training/jobs/update-status",
            json={"job_id": "job-1", "status": "completed"},
        ),
        client.post(
            "/v1/models/versions/register",
            json={
                "model_id": "model-1",
                "version": "v1",
                "artifact_path": "opaque://candidate/v1",
            },
        ),
        client.post("/v1/models/versions/promote", json={"version_id": "version-1"}),
    ]

    assert [response.status_code for response in responses] == [409, 409, 200, 409]
    assert responses[2].json() == {
        "version_id": "candidate-version",
        "model_id": "model-1",
        "version": "v1",
        "deployment_stage": "development",
        "is_production": False,
    }
    assert observed == [
        ("dataset", "dataset-1", None),
        ("training", "job-1", None),
        ("version", "model-1", None),
        ("model", "version-1", None),
    ]
