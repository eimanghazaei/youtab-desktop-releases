from pydantic import BaseModel


class RegisterModelRequest(BaseModel):
    # Target scope selected under authenticated global-super-admin authority.
    org_id: str
    product_id: str = "youtab_ai_os"
    name: str
    family: str = "youtab"
    provider: str = "self_hosted"


class RegisterModelVersionRequest(BaseModel):
    # Existing clients identify the authoritative model by ID. A supplied
    # target remains an optional narrowing locator, never actor authority.
    org_id: str | None = None
    model_id: str
    version: str
    artifact_path: str
    training_job_id: str | None = None
    eval_score: int = 0


class PromoteModelVersionRequest(BaseModel):
    org_id: str | None = None
    version_id: str
