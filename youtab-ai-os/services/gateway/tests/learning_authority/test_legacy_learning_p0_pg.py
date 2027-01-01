from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from app.db.model_registry_models import ModelRecord, ModelVersion
from app.db.training_models import DatasetRecord, TrainingJob
from app.inference import service as inference_service
from app.model_registry import service as model_service
from app.training import service as training_service
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PG_URL = os.getenv("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not PG_URL.startswith(("postgresql://", "postgresql+psycopg2://")),
    reason="DATABASE_URL must name real PostgreSQL",
)


@pytest.fixture()
def pg_scope(monkeypatch):
    engine = create_engine(PG_URL)
    factory = sessionmaker(bind=engine)
    tenant = f"wp13-p0-{uuid4()}"
    monkeypatch.setattr(training_service, "SessionLocal", factory)
    monkeypatch.setattr(model_service, "SessionLocal", factory)
    monkeypatch.setattr(inference_service, "SessionLocal", factory)
    try:
        yield factory, tenant
    finally:
        with factory() as database:
            model_ids = [
                row[0]
                for row in database.query(ModelRecord.id).filter(
                    ModelRecord.org_id.in_([tenant, f"{tenant}-other"])
                )
            ]
            if model_ids:
                database.query(ModelVersion).filter(ModelVersion.model_id.in_(model_ids)).delete(
                    synchronize_session=False
                )
            database.query(ModelRecord).filter(
                ModelRecord.org_id.in_([tenant, f"{tenant}-other"])
            ).delete(synchronize_session=False)
            database.query(TrainingJob).filter(
                TrainingJob.org_id.in_([tenant, f"{tenant}-other"])
            ).delete(synchronize_session=False)
            database.query(DatasetRecord).filter(
                DatasetRecord.org_id.in_([tenant, f"{tenant}-other"])
            ).delete(synchronize_session=False)
            database.commit()
        engine.dispose()


def test_pg_target_scope_and_cross_object_mismatch(pg_scope):
    factory, tenant = pg_scope
    other = f"{tenant}-other"
    with factory() as database:
        database.add_all(
            [
                DatasetRecord(
                    id=f"{tenant}-dataset",
                    org_id=tenant,
                    product_id="p1",
                    name="d",
                    storage_path="opaque://d",
                    approved_for_training=True,
                ),
                DatasetRecord(
                    id=f"{other}-dataset",
                    org_id=other,
                    product_id="p1",
                    name="d",
                    storage_path="opaque://d",
                    approved_for_training=True,
                ),
            ]
        )
        database.commit()
    req = SimpleNamespace(dataset_id=f"{tenant}-dataset", model_name="m")
    with pytest.raises(HTTPException) as legacy_approval:
        training_service.create_training_job(req, tenant_id=tenant)
    assert (legacy_approval.value.status_code, legacy_approval.value.detail) == (
        409,
        "learning_authority_evidence_required",
    )
    with pytest.raises(HTTPException) as mismatch:
        training_service.create_training_job(req, tenant_id=other)
    assert mismatch.value.detail == "dataset_not_found"
    with factory() as database:
        dataset = database.get(DatasetRecord, f"{tenant}-dataset")
        assert dataset.approved_for_training is True
        assert database.query(TrainingJob).filter(TrainingJob.org_id == tenant).count() == 0


def test_pg_synthetic_status_and_promotion_refuse_without_mutation(pg_scope):
    factory, tenant = pg_scope
    with factory() as database:
        database.add_all(
            [
                TrainingJob(
                    id=f"{tenant}-job",
                    org_id=tenant,
                    dataset_id="unused",
                    model_name="m",
                    status="queued",
                ),
                ModelRecord(
                    id=f"{tenant}-model", org_id=tenant, product_id="p1", name="m", active=True
                ),
                ModelVersion(
                    id=f"{tenant}-version",
                    model_id=f"{tenant}-model",
                    version="v1",
                    artifact_path="opaque://v1",
                    deployment_stage="development",
                    is_production=False,
                ),
            ]
        )
        database.commit()
    with pytest.raises(HTTPException) as status:
        training_service.update_training_job_status(f"{tenant}-job", "completed", tenant_id=None)
    assert status.value.detail == "training_execution_evidence_required"
    with pytest.raises(HTTPException) as promotion:
        model_service.promote_model_version(f"{tenant}-version", tenant_id=None)
    assert promotion.value.detail == "model_adoption_evidence_required"
    with factory() as database:
        assert database.get(TrainingJob, f"{tenant}-job").status == "queued"
        assert database.get(ModelVersion, f"{tenant}-version").is_production is False


def test_pg_model_training_product_mismatch_is_refused(pg_scope):
    factory, tenant = pg_scope
    with factory() as database:
        database.add_all(
            [
                DatasetRecord(
                    id=f"{tenant}-dataset",
                    org_id=tenant,
                    product_id="p2",
                    name="d",
                    storage_path="opaque://d",
                ),
                TrainingJob(
                    id=f"{tenant}-job",
                    org_id=tenant,
                    dataset_id=f"{tenant}-dataset",
                    model_name="m",
                ),
                ModelRecord(id=f"{tenant}-model", org_id=tenant, product_id="p1", name="m"),
                DatasetRecord(
                    id=f"{tenant}-matching-dataset",
                    org_id=tenant,
                    product_id="p1",
                    name="matching",
                    storage_path="opaque://matching",
                ),
                TrainingJob(
                    id=f"{tenant}-matching-job",
                    org_id=tenant,
                    dataset_id=f"{tenant}-matching-dataset",
                    model_name="m",
                ),
            ]
        )
        database.commit()
    req = SimpleNamespace(
        model_id=f"{tenant}-model",
        version="v1",
        artifact_path="opaque://v1",
        training_job_id=f"{tenant}-job",
        eval_score=100,
    )
    with pytest.raises(HTTPException) as mismatch:
        model_service.register_model_version(req, tenant_id=tenant)
    assert mismatch.value.detail == "model_training_scope_mismatch"

    with pytest.raises(HTTPException) as supplied_target_mismatch:
        model_service.register_model_version(req, tenant_id=f"{tenant}-other")
    assert supplied_target_mismatch.value.detail == "model_not_found"

    compatible_req = SimpleNamespace(
        model_id=f"{tenant}-model",
        version="v-compatible",
        artifact_path="opaque://compatible",
        training_job_id=f"{tenant}-matching-job",
        eval_score=100,
    )
    registered = model_service.register_model_version(compatible_req, tenant_id=None)
    with factory() as database:
        candidate = database.get(ModelVersion, registered["version_id"])
        assert candidate.is_production is False
        assert candidate.eval_score == 100
    listed = model_service.list_models(tenant_id=tenant)
    candidate_view = next(
        version
        for model in listed
        for version in model["versions"]
        if version["id"] == registered["version_id"]
    )
    assert candidate_view["claimed_eval_score"] == 100
    assert candidate_view["eval_score_verified"] is False


def test_pg_production_lookup_is_deterministic(pg_scope):
    factory, tenant = pg_scope
    now = datetime.now(UTC)
    with factory() as database:
        database.add_all(
            [
                ModelRecord(
                    id=f"{tenant}-a", org_id=tenant, product_id="p1", name="a", active=True
                ),
                ModelRecord(
                    id=f"{tenant}-b", org_id=tenant, product_id="p1", name="b", active=True
                ),
                ModelVersion(
                    id=f"{tenant}-old",
                    model_id=f"{tenant}-a",
                    version="old",
                    artifact_path="opaque://old",
                    is_production=True,
                    created_at=now,
                ),
                ModelVersion(
                    id=f"{tenant}-new",
                    model_id=f"{tenant}-b",
                    version="new",
                    artifact_path="opaque://new",
                    is_production=True,
                    created_at=now + timedelta(seconds=1),
                ),
            ]
        )
        database.commit()
    model, version = inference_service.get_production_model(tenant, "p1")
    assert (model.id, version.id) == (f"{tenant}-b", f"{tenant}-new")
