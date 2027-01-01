from fastapi import APIRouter, Depends

from app.auth.dependencies import require_role
from app.email.schemas import (
    SendEmailRequest,
    OTPRequest,
    OTPVerifyRequest,
    InvoiceEmailRequest
)
from app.email.service import (
    send_email,
    request_otp,
    verify_otp,
    send_invoice_email,
    list_email_logs
)

router = APIRouter(
    prefix="/v1/email",
    tags=["email"]
)

@router.post("/send")
async def admin_send_email(
    req: SendEmailRequest,
    user=Depends(require_role("super_admin"))
):
    return send_email(
        to=req.to,
        subject=req.subject,
        html_body=req.body,
        email_type=req.email_type
    )

@router.post("/otp/request")
async def otp_request(req: OTPRequest):
    return request_otp(
        email=req.email,
        purpose=req.purpose
    )

@router.post("/otp/verify")
async def otp_verify(req: OTPVerifyRequest):
    return verify_otp(
        email=req.email,
        code=req.code,
        purpose=req.purpose
    )

@router.post("/invoice/send")
async def invoice_send(
    req: InvoiceEmailRequest,
    user=Depends(require_role("super_admin"))
):
    return send_invoice_email(
        to=req.to,
        invoice_id=req.invoice_id
    )

@router.get("/logs")
async def email_logs(
    user=Depends(require_role("super_admin"))
):
    return {
        "logs": list_email_logs()
    }
