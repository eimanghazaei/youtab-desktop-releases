from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import uuid4

from app.db.database import SessionLocal
from app.db.model_registry_models import ModelRecord, ModelVersion
from app.db.training_models import DatasetRecord, TrainingJob
from fastapi import HTTPException


@contextmanager
def _session():
    database = SessionLocal()
    try:
        yield database
    except BaseException:
        database.rollback()
        raise
    finally:
        database.close()


def register_model(req, *, tenant_id: str):
    with _session() as database:
        model = ModelRecord(
            id=str(uuid4()),
            org_id=tenant_id,
            product_id=req.product_id,
            name=req.name,
            family=req.family,
            provider=req.provider,
            status="registered",
            active=False,
            created_at=datetime.now(UTC),
        )
        database.add(model)
        database.commit()
        return {"model_id": model.id, "name": model.name, "status": model.status}


def register_model_version(req, *, tenant_id: str | None):
    with _session() as database:
        model_query = database.query(ModelRecord).filter(ModelRecord.id == req.model_id)
        if tenant_id is not None:
            model_query = model_query.filter(ModelRecord.org_id == tenant_id)
        model = model_query.first()
        if not model:
            raise HTTPException(status_code=404, detail="model_not_found")
        authoritative_tenant_id = model.org_id
        if req.training_job_id:
            training_job = (
                database.query(TrainingJob)
                .filter(
                    TrainingJob.id == req.training_job_id,
                    TrainingJob.org_id == authoritative_tenant_id,
                )
                .first()
            )
            if not training_job:
                raise HTTPException(status_code=404, detail="training_job_not_found")
            dataset = (
                database.query(DatasetRecord)
                .filter(
                    DatasetRecord.id == training_job.dataset_id,
                    DatasetRecord.org_id == authoritative_tenant_id,
                    DatasetRecord.product_id == model.product_id,
                )
                .first()
            )
            if not dataset:
                raise HTTPException(status_code=409, detail="model_training_scope_mismatch")
        item = ModelVersion(
            id=str(uuid4()),
            model_id=req.model_id,
            version=req.version,
            artifact_path=req.artifact_path,
            training_job_id=req.training_job_id,
            deployment_stage="development",
            is_production=False,
            # This legacy column stores only an unverified caller claim.
            eval_score=req.eval_score,
            created_at=datetime.now(UTC),
        )
        database.add(item)
        database.commit()
        return {
            "version_id": item.id,
            "model_id": item.model_id,
            "version": item.version,
            "deployment_stage": item.deployment_stage,
            "is_production": item.is_production,
        }


def list_models(*, tenant_id: str):
    with _session() as database:
        models = database.query(ModelRecord).filter(ModelRecord.org_id == tenant_id).all()
        result = []
        for model in models:
            versions = database.query(ModelVersion).filter(ModelVersion.model_id == model.id).all()
            result.append(
                {
                    "id": model.id,
                    "org_id": model.org_id,
                    "product_id": model.product_id,
                    "name": model.name,
                    "family": model.family,
                    "provider": model.provider,
                    "status": model.status,
                    "active": model.active,
                    "created_at": model.created_at.isoformat() if model.created_at else None,
                    "versions": [
                        {
                            "id": version.id,
                            "version": version.version,
                            "training_job_id": version.training_job_id,
                            "deployment_stage": version.deployment_stage,
                            "is_production": version.is_production,
                            "claimed_eval_score": version.eval_score,
                            "eval_score_verified": False,
                            "created_at": version.created_at.isoformat()
                            if version.created_at
                            else None,
                        }
                        for version in versions
                    ],
                }
            )
        return result


def promote_model_version(version_id: str, *, tenant_id: str | None):
    with _session() as database:
        query = (
            database.query(ModelVersion)
            .join(ModelRecord, ModelRecord.id == ModelVersion.model_id)
            .filter(ModelVersion.id == version_id)
        )
        if tenant_id is not None:
            query = query.filter(ModelRecord.org_id == tenant_id)
        version = query.first()
        if not version:
            raise HTTPException(status_code=404, detail="model_version_not_found")
        # The current schema cannot bind verifier evidence and rollback target.
        raise HTTPException(status_code=409, detail="model_adoption_evidence_required")
