from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import uuid4

from app.db.database import SessionLocal
from app.db.training_models import DatasetRecord, TrainingJob
from fastapi import HTTPException


@contextmanager
def _session():
    """Close every session and roll back any incomplete/failed transaction."""
    database = SessionLocal()
    try:
        yield database
    except BaseException:
        database.rollback()
        raise
    finally:
        database.close()


def register_dataset(req, *, tenant_id: str):
    with _session() as database:
        item = DatasetRecord(
            id=str(uuid4()),
            org_id=tenant_id,
            product_id=req.product_id,
            name=req.name,
            source_type=req.source_type,
            storage_path=req.storage_path,
            rows_count=req.rows_count,
            status="raw",
            approved_for_training=False,
            created_at=datetime.now(UTC),
        )
        database.add(item)
        database.commit()
        return {
            "dataset_id": item.id,
            "status": item.status,
            "approved_for_training": item.approved_for_training,
        }


def list_datasets(*, tenant_id: str):
    with _session() as database:
        items = database.query(DatasetRecord).filter(DatasetRecord.org_id == tenant_id).all()
        return [
            {
                "id": item.id,
                "org_id": item.org_id,
                "product_id": item.product_id,
                "name": item.name,
                "source_type": item.source_type,
                "storage_path": item.storage_path,
                "status": item.status,
                "rows_count": item.rows_count,
                "approved_for_training": item.approved_for_training,
                "created_at": item.created_at.isoformat() if item.created_at else None,
            }
            for item in items
        ]


def approve_dataset(dataset_id: str, *, tenant_id: str | None):
    with _session() as database:
        query = database.query(DatasetRecord).filter(DatasetRecord.id == dataset_id)
        if tenant_id is not None:
            query = query.filter(DatasetRecord.org_id == tenant_id)
        item = query.first()
        if not item:
            raise HTTPException(status_code=404, detail="dataset_not_found")
        # The legacy boolean has no provenance, rights, evaluator, policy epoch
        # or immutable content identity. Refuse rather than invent evidence.
        raise HTTPException(status_code=409, detail="learning_authority_evidence_required")


def create_training_job(req, *, tenant_id: str):
    with _session() as database:
        dataset = (
            database.query(DatasetRecord)
            .filter(DatasetRecord.id == req.dataset_id, DatasetRecord.org_id == tenant_id)
            .first()
        )
        if not dataset:
            raise HTTPException(status_code=404, detail="dataset_not_found")
        # ``approved_for_training`` predates governed learning evidence.  Both
        # True and False are therefore legacy claims, not authority to create
        # an effect.  Keep dataset registration/recall intact while refusing
        # job creation until the evidence-backed ledger owns this transition.
        raise HTTPException(status_code=409, detail="learning_authority_evidence_required")


def list_training_jobs(*, tenant_id: str):
    with _session() as database:
        items = database.query(TrainingJob).filter(TrainingJob.org_id == tenant_id).all()
        return [
            {
                "id": item.id,
                "org_id": item.org_id,
                "dataset_id": item.dataset_id,
                "model_name": item.model_name,
                "status": item.status,
                "created_at": item.created_at.isoformat() if item.created_at else None,
                "finished_at": item.finished_at.isoformat() if item.finished_at else None,
            }
            for item in items
        ]


def update_training_job_status(job_id: str, status: str, *, tenant_id: str | None):
    if status not in {"queued", "running", "completed", "failed"}:
        raise HTTPException(status_code=400, detail="invalid_status")
    with _session() as database:
        query = database.query(TrainingJob).filter(TrainingJob.id == job_id)
        if tenant_id is not None:
            query = query.filter(TrainingJob.org_id == tenant_id)
        job = query.first()
        if not job:
            raise HTTPException(status_code=404, detail="training_job_not_found")
        # An administrator is not the executor. Without a system receipt this
        # endpoint cannot truthfully claim running, completion or failure.
        raise HTTPException(status_code=409, detail="training_execution_evidence_required")
