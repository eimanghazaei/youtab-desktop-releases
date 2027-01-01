from fastapi import APIRouter, Depends

from app.auth.dependencies import get_current_user, require_role
from app.releases.schemas import CreateReleaseRequest
from app.releases.service import create_release, list_releases

router = APIRouter(
    prefix="/v1/releases",
    tags=["releases"]
)

@router.post("/create")
async def create_release_route(
    req: CreateReleaseRequest,
    user=Depends(require_role("super_admin"))
):
    return create_release(req)

@router.get("")
async def list_releases_route(user=Depends(get_current_user)):
    # Release notes describe internal deployments and version history — of no
    # use to an anonymous visitor and useful to someone fingerprinting the
    # platform. The only caller is the web console, which attaches its bearer
    # token (apps/web-console/src/api/client.ts), so requiring a session here
    # costs nothing.
    return {
        "releases": list_releases()
    }
