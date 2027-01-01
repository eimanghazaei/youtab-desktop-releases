"""Read-only projection of the authorization catalogue for Owners."""

from app.auth.dependencies import require_super_admin
from app.auth.permissions_catalog import PERMISSION_LABELS, PERMISSIONS, TEMPLATES
from fastapi import APIRouter, Depends

router = APIRouter(prefix="/v1/superadmin/access-control", tags=["superadmin"])


@router.get("/catalog")
async def permission_catalog(_actor=Depends(require_super_admin())) -> dict:
    return {
        "permissions": [
            {
                "permission": permission,
                "label": PERMISSION_LABELS[permission],
                "resource": permission.split(":", 1)[0],
                "action": permission.split(":", 1)[1],
            }
            for permission in sorted(PERMISSIONS)
        ],
        "templates": {name: sorted(permissions) for name, permissions in sorted(TEMPLATES.items())},
        "super_admin_bypasses_permission_grants": True,
        "default_policy": "deny",
    }


__all__ = ["router"]
