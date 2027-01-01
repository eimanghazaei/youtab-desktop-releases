from fastapi import APIRouter, Depends

from app.auth.dependencies import require_role
from app.provider_orchestrator.service import (
    seed_providers,
    list_providers
)

router = APIRouter(
    prefix="/v1/providers/orchestrator",
    tags=["provider-orchestrator"]
)

@router.post("/seed")
async def seed_provider_records(
    user=Depends(require_role("super_admin"))
):
    return seed_providers()

@router.get("")
async def provider_records(
    user=Depends(require_role("super_admin"))
):
    return {
        "providers": list_providers()
    }
