from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from app.db.database import Base
from app.db.model_registry_models import ModelRecord, ModelVersion
from app.db.training_models import DatasetRecord, TrainingJob
from app.inference import service as inference_service
from app.model_registry import service as model_service
from app.training import service as training_service
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def session_factory(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(training_service, "SessionLocal", factory)
    monkeypatch.setattr(model_service, "SessionLocal", factory)
    monkeypatch.setattr(inference_service, "SessionLocal", factory)
    try:
        yield factory
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


def _dataset_request(**overrides):
    values = {
        "org_id": "attacker-claim",
        "product_id": "product-a",
        "name": "dataset",
        "source_type": "manual",
        "storage_path": "opaque://candidate/a",
        "rows_count": 3,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _model_request(**overrides):
    values = {
        "org_id": "attacker-claim",
        "product_id": "product-a",
        "name": "candidate",
        "family": "youtab",
        "provider": "self_hosted",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_dataset_scope_uses_authorized_target_and_mutations_fail_closed(session_factory):
    created = training_service.register_dataset(_dataset_request(), tenant_id="tenant-a")

    with session_factory() as db:
        row = db.get(DatasetRecord, created["dataset_id"])
        assert row.org_id == "tenant-a"

    assert len(training_service.list_datasets(tenant_id="tenant-a")) == 1
    assert training_service.list_datasets(tenant_id="attacker-claim") == []

    with pytest.raises(HTTPException) as cross_tenant:
        training_service.approve_dataset(created["dataset_id"], tenant_id="tenant-b")
    assert (cross_tenant.value.status_code, cross_tenant.value.detail) == (
        404,
        "dataset_not_found",
    )

    with pytest.raises(HTTPException) as no_evidence:
        training_service.approve_dataset(created["dataset_id"], tenant_id="tenant-a")
    assert (no_evidence.value.status_code, no_evidence.value.detail) == (
        409,
        "learning_authority_evidence_required",
    )


@pytest.mark.parametrize("legacy_approved", [False, True])
def test_learning_evidence_gate_refuses_legacy_boolean_without_mutation_sqlite(
    session_factory, legacy_approved
):
    with session_factory() as db:
        db.add(
            DatasetRecord(
                id="dataset-a",
                org_id="tenant-a",
                product_id="product-a",
                name="legacy-approved",
                storage_path="opaque://candidate/a",
                approved_for_training=legacy_approved,
                status="approved" if legacy_approved else "raw",
            )
        )
        db.commit()

    request = SimpleNamespace(org_id="tenant-b", dataset_id="dataset-a", model_name="candidate")
    with pytest.raises(HTTPException) as cross_tenant:
        training_service.create_training_job(request, tenant_id="tenant-b")
    assert cross_tenant.value.detail == "dataset_not_found"

    with pytest.raises(HTTPException) as legacy_approval:
        training_service.create_training_job(request, tenant_id="tenant-a")
    assert (legacy_approval.value.status_code, legacy_approval.value.detail) == (
        409,
        "learning_authority_evidence_required",
    )
    with session_factory() as db:
        dataset = db.get(DatasetRecord, "dataset-a")
        assert dataset.approved_for_training is legacy_approved
        assert dataset.status == ("approved" if legacy_approved else "raw")
        assert db.query(TrainingJob).count() == 0


def test_training_status_cannot_self_certify(session_factory):
    with session_factory() as db:
        db.add(
            TrainingJob(
                id="job-a",
                org_id="tenant-a",
                dataset_id="dataset-a",
                model_name="candidate",
                status="queued",
            )
        )
        db.commit()

    with pytest.raises(HTTPException) as cross_status:
        training_service.update_training_job_status("job-a", "completed", tenant_id="tenant-b")
    assert cross_status.value.detail == "training_job_not_found"

    with pytest.raises(HTTPException) as synthetic_success:
        training_service.update_training_job_status("job-a", "completed", tenant_id="tenant-a")
    assert (synthetic_success.value.status_code, synthetic_success.value.detail) == (
        409,
        "training_execution_evidence_required",
    )
    with session_factory() as db:
        assert db.get(TrainingJob, "job-a").status == "queued"


def test_model_and_training_linkage_is_tenant_and_product_scoped(session_factory):
    model_id = model_service.register_model(_model_request(), tenant_id="tenant-a")["model_id"]
    with session_factory() as db:
        model = db.get(ModelRecord, model_id)
        assert model.org_id == "tenant-a"
        assert model.active is False
        db.add_all(
            [
                DatasetRecord(
                    id="dataset-wrong-product",
                    org_id="tenant-a",
                    product_id="product-b",
                    name="wrong",
                    storage_path="opaque://candidate/b",
                ),
                TrainingJob(
                    id="job-wrong-product",
                    org_id="tenant-a",
                    dataset_id="dataset-wrong-product",
                    model_name="candidate",
                ),
                DatasetRecord(
                    id="dataset-other-tenant",
                    org_id="tenant-b",
                    product_id="product-a",
                    name="other",
                    storage_path="opaque://candidate/c",
                ),
                TrainingJob(
                    id="job-other-tenant",
                    org_id="tenant-b",
                    dataset_id="dataset-other-tenant",
                    model_name="candidate",
                ),
            ]
        )
        db.commit()

    base = {
        "model_id": model_id,
        "version": "v1",
        "artifact_path": "/secret/provider/topology/model.bin",
        "eval_score": 99,
    }
    with pytest.raises(HTTPException) as other_tenant:
        model_service.register_model_version(
            SimpleNamespace(**base, training_job_id="job-other-tenant"),
            tenant_id="tenant-a",
        )
    assert other_tenant.value.detail == "training_job_not_found"

    with pytest.raises(HTTPException) as wrong_product:
        model_service.register_model_version(
            SimpleNamespace(**base, training_job_id="job-wrong-product"),
            tenant_id="tenant-a",
        )
    assert wrong_product.value.detail == "model_training_scope_mismatch"

    registered = model_service.register_model_version(
        SimpleNamespace(**base, training_job_id=None), tenant_id="tenant-a"
    )
    listed = model_service.list_models(tenant_id="tenant-a")
    assert listed[0]["versions"][0]["id"] == registered["version_id"]
    assert "artifact_path" not in listed[0]["versions"][0]
    assert "eval_score" not in listed[0]["versions"][0]
    assert listed[0]["versions"][0]["claimed_eval_score"] == 99
    assert listed[0]["versions"][0]["eval_score_verified"] is False

    with pytest.raises(HTTPException) as cross_promotion:
        model_service.promote_model_version(registered["version_id"], tenant_id="tenant-b")
    assert cross_promotion.value.detail == "model_version_not_found"

    with pytest.raises(HTTPException) as no_adoption_evidence:
        model_service.promote_model_version(registered["version_id"], tenant_id="tenant-a")
    assert (no_adoption_evidence.value.status_code, no_adoption_evidence.value.detail) == (
        409,
        "model_adoption_evidence_required",
    )


def test_production_binding_selection_is_deterministic_and_locator_free(session_factory):
    now = datetime.now(UTC)
    with session_factory() as db:
        db.add_all(
            [
                ModelRecord(
                    id="model-a",
                    org_id="tenant-a",
                    product_id="product-a",
                    name="a",
                    active=True,
                    created_at=now,
                ),
                ModelRecord(
                    id="model-b",
                    org_id="tenant-a",
                    product_id="product-a",
                    name="b",
                    active=True,
                    created_at=now,
                ),
                ModelVersion(
                    id="version-old",
                    model_id="model-a",
                    version="old",
                    artifact_path="/secret/old",
                    is_production=True,
                    created_at=now,
                ),
                ModelVersion(
                    id="version-new",
                    model_id="model-b",
                    version="new",
                    artifact_path="/secret/new",
                    is_production=True,
                    created_at=now + timedelta(seconds=1),
                ),
            ]
        )
        db.commit()

    model, version = inference_service.get_production_model("tenant-a", "product-a")
    assert (model.id, version.id) == ("model-b", "version-new")


@pytest.mark.asyncio
async def test_inference_does_not_claim_or_expose_registry_artifact(session_factory, monkeypatch):
    del session_factory
    model = SimpleNamespace(id="model-a", name="candidate")
    version = SimpleNamespace(
        id="version-a",
        version="v1",
        artifact_path="/secret/provider/topology/model.bin",
        deployment_stage="production",
    )
    monkeypatch.setattr(
        inference_service, "get_production_model", lambda *_args, **_kwargs: (model, version)
    )
    monkeypatch.setattr(inference_service, "select_provider", lambda **_kwargs: "actual-provider")

    async def governed(**_kwargs):
        return {"provider": "actual-provider", "message": "result"}

    async def store(**_kwargs):
        return {"stored": True}

    monkeypatch.setattr(inference_service, "governed_chat", governed)
    monkeypatch.setattr(inference_service.memory, "store_interaction", store)

    result = await inference_service.run_inference(
        SimpleNamespace(product_id="product-a", message="hello"),
        tenant_id="tenant-a",
        user_id="user-a",
    )

    assert "artifact_path" not in result["model"]
    assert result["model"]["execution_artifact_verified"] is False


@pytest.mark.parametrize("module", [training_service, model_service])
def test_service_session_rolls_back_and_closes_on_failure(monkeypatch, module):
    class TrackingSession:
        rolled_back = False
        closed = False

        def rollback(self):
            self.rolled_back = True

        def close(self):
            self.closed = True

    session = TrackingSession()
    monkeypatch.setattr(module, "SessionLocal", lambda: session)

    with pytest.raises(RuntimeError, match="write_failed"), module._session():
        raise RuntimeError("write_failed")

    assert session.rolled_back is True
    assert session.closed is True
