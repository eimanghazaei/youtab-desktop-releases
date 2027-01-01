from app.auth.dependencies import require_role
from app.model_registry.schemas import (
    PromoteModelVersionRequest,
    RegisterModelRequest,
    RegisterModelVersionRequest,
)
from app.model_registry.service import (
    list_models,
    promote_model_version,
    register_model,
    register_model_version,
)
from fastapi import APIRouter, Depends

router = APIRouter(prefix="/v1/models", tags=["model-registry"])


@router.post("/register")
async def register_model_route(
    req: RegisterModelRequest, user=Depends(require_role("super_admin"))
):
    return register_model(req, tenant_id=req.org_id)


@router.post("/versions/register")
async def register_model_version_route(
    req: RegisterModelVersionRequest, user=Depends(require_role("super_admin"))
):
    return register_model_version(req, tenant_id=req.org_id)


@router.get("/{org_id}")
async def list_models_route(org_id: str, user=Depends(require_role("super_admin"))):
    return {
        # The authenticated global admin authorizes this target locator.
        "models": list_models(tenant_id=org_id)
    }


@router.post("/versions/promote")
async def promote_model_version_route(
    req: PromoteModelVersionRequest, user=Depends(require_role("super_admin"))
):
    return promote_model_version(req.version_id, tenant_id=req.org_id)
