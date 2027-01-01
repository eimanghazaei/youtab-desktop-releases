
from pydantic import BaseModel


class AssignPlanRequest(BaseModel):
    org_id: str
    product_id: str
    plan_id: str
    trial_days: int | None = None

class UpdateAPIKeyScopesRequest(BaseModel):
    key_id: str
    scopes: str

class RevokeAPIKeyRequest(BaseModel):
    key_id: str
