from app.admin.org_schemas import (
    CreateOrganizationRequest,
    CreateUserRequest,
    SuspendUserRequest,
    UpdateUserRoleRequest,
)
from app.admin.org_service import (
    create_organization,
    create_user,
    dashboard_overview,
    list_organizations,
    list_users,
    suspend_user,
    update_user_role,
)
from app.admin.schemas import AssignPlanRequest, RevokeAPIKeyRequest, UpdateAPIKeyScopesRequest
from app.admin.service import (
    assign_plan,
    list_api_keys,
    list_plans,
    list_products,
    revoke_api_key,
    update_api_key_scopes,
    usage_summary,
)
from app.auth.dependencies import require_role
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_ADMIN_WRITE
from fastapi import APIRouter, Depends

router = APIRouter(
    prefix="/v1/admin",
    tags=["admin"]
)

@router.get("/products")
async def admin_products(
    user=Depends(require_role("super_admin"))
):
    return {
        "products": list_products()
    }

@router.get("/plans")
async def admin_plans(
    user=Depends(require_role("super_admin"))
):
    return {
        "plans": list_plans()
    }

@router.post("/subscriptions/assign-plan")
async def admin_assign_plan(
    req: AssignPlanRequest,
    user=Depends(require_role("super_admin"))
):
    return assign_plan(
        org_id=req.org_id,
        product_id=req.product_id,
        plan_id=req.plan_id,
        trial_days=req.trial_days
    )

@router.post("/apikeys/update-scopes")
async def admin_update_scopes(
    req: UpdateAPIKeyScopesRequest,
    user=Depends(require_role("super_admin"))
):
    return update_api_key_scopes(
        key_id=req.key_id,
        scopes=req.scopes
    )

@router.post("/apikeys/revoke")
async def admin_revoke_key(
    req: RevokeAPIKeyRequest,
    user=Depends(require_role("super_admin"))
):
    return revoke_api_key(req.key_id)

@router.get("/usage/{org_id}")
async def admin_usage(
    org_id: str,
    user=Depends(require_role("super_admin"))
):
    return usage_summary(org_id)

@router.get("/overview")
async def admin_overview(
    user=Depends(require_role("super_admin"))
):
    return dashboard_overview()

@router.get("/organizations")
async def admin_orgs(
    user=Depends(require_role("super_admin"))
):
    return {
        "organizations": list_organizations()
    }

@router.post("/organizations/create", dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))])
async def admin_create_org(
    req: CreateOrganizationRequest,
    user=Depends(require_role("super_admin"))
):
    return create_organization(req)

@router.get("/users")
async def admin_users(
    user=Depends(require_role("super_admin"))
):
    return {
        "users": list_users()
    }

@router.post("/users/create")
async def admin_create_user(
    req: CreateUserRequest,
    user=Depends(require_role("super_admin"))
):
    return create_user(req)

@router.post("/users/update-role")
async def admin_update_role(
    req: UpdateUserRoleRequest,
    user=Depends(require_role("super_admin"))
):
    return update_user_role(
        req.user_id,
        req.role
    )

@router.post("/users/suspend")
async def admin_suspend_user(
    req: SuspendUserRequest,
    user=Depends(require_role("super_admin"))
):
    return suspend_user(req.user_id)

@router.get("/apikeys")
async def admin_list_api_keys(
    user=Depends(require_role("super_admin"))
):
    return {
        "api_keys": list_api_keys()
    }
