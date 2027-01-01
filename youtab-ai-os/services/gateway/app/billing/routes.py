from app.auth.dependencies import get_current_user, require_role
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_PRICING
from app.billing.service import create_invoice, list_invoices
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict

router = APIRouter(prefix="/v1/billing", tags=["billing"])


class CreateInvoiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    org_id: str
    product_id: str
    step_up_token: str | None = None


@router.post("/invoices/create")
async def create_invoice_route(
    req: CreateInvoiceRequest,
    request: Request,
    _step_up=Depends(require_step_up(SCOPE_PRICING)),
    user=Depends(require_role("super_admin")),
):
    return create_invoice(
        org_id=req.org_id,
        product_id=req.product_id,
        actor_user_id=user["user_id"],
        audit_ctx={
            "ip": request.client.host if request.client else None,
            "ua": request.headers.get("user-agent"),
            "request_id": request.headers.get("x-request-id"),
        },
    )


@router.get("/invoices")
async def admin_invoices(user=Depends(require_role("super_admin"))):
    return {"invoices": list_invoices()}


@router.get("/my-invoices")
async def my_invoices(user=Depends(get_current_user)):
    username = user.get("username")
    org_id = "org_youtab" if username == "admin" else username

    return {"invoices": list_invoices(org_id=org_id)}
