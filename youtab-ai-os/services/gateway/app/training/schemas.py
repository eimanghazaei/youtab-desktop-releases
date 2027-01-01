from pydantic import BaseModel


class RegisterDatasetRequest(BaseModel):
    # A target locator authorized by the route's authenticated global admin;
    # it is never accepted as evidence of the actor's own authority.
    org_id: str
    product_id: str = "youtab_ai_os"
    name: str
    source_type: str = "manual"
    storage_path: str
    rows_count: int = 0


class ApproveDatasetRequest(BaseModel):
    # Optional compatibility locator. Global admin authority comes from auth;
    # when omitted, the authoritative dataset row supplies the target tenant.
    org_id: str | None = None
    dataset_id: str


class CreateTrainingJobRequest(BaseModel):
    org_id: str
    dataset_id: str
    model_name: str


class UpdateTrainingJobStatusRequest(BaseModel):
    org_id: str | None = None
    job_id: str
    status: str
