from pydantic import BaseModel, EmailStr

class SendEmailRequest(BaseModel):
    to: EmailStr
    subject: str
    body: str
    email_type: str = "general"

class OTPRequest(BaseModel):
    email: EmailStr
    purpose: str = "login"

class OTPVerifyRequest(BaseModel):
    email: EmailStr
    code: str
    purpose: str = "login"

class InvoiceEmailRequest(BaseModel):
    to: EmailStr
    invoice_id: str
