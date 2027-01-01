from app.auth.dependencies import require_role
from app.training.schemas import (
    ApproveDatasetRequest,
    CreateTrainingJobRequest,
    RegisterDatasetRequest,
    UpdateTrainingJobStatusRequest,
)
from app.training.service import (
    approve_dataset,
    create_training_job,
    list_datasets,
    list_training_jobs,
    register_dataset,
    update_training_job_status,
)
from fastapi import APIRouter, Depends

router = APIRouter(prefix="/v1/training", tags=["training"])


@router.post("/datasets/register")
async def register_dataset_route(
    req: RegisterDatasetRequest, user=Depends(require_role("super_admin"))
):
    return register_dataset(req, tenant_id=req.org_id)


@router.get("/datasets/{org_id}")
async def list_datasets_route(org_id: str, user=Depends(require_role("super_admin"))):
    return {
        # The server-validated global super_admin role authorizes selecting
        # this target; the path value is a locator, never actor authority.
        "datasets": list_datasets(tenant_id=org_id)
    }


@router.post("/datasets/approve")
async def approve_dataset_route(
    req: ApproveDatasetRequest, user=Depends(require_role("super_admin"))
):
    return approve_dataset(req.dataset_id, tenant_id=req.org_id)


@router.post("/jobs/create")
async def create_training_job_route(
    req: CreateTrainingJobRequest, user=Depends(require_role("super_admin"))
):
    return create_training_job(req, tenant_id=req.org_id)


@router.get("/jobs/{org_id}")
async def list_training_jobs_route(org_id: str, user=Depends(require_role("super_admin"))):
    return {"jobs": list_training_jobs(tenant_id=org_id)}


@router.post("/jobs/update-status")
async def update_training_job_status_route(
    req: UpdateTrainingJobStatusRequest, user=Depends(require_role("super_admin"))
):
    return update_training_job_status(
        job_id=req.job_id,
        status=req.status,
        tenant_id=req.org_id,
    )
