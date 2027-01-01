from pydantic import BaseModel


class CreateOrganizationRequest(BaseModel):
    id: str
    name: str
    plan: str = "free"

class CreateUserRequest(BaseModel):
    id: str
    org_id: str
    username: str
    hashed_password: str
    role: str = "viewer"

class UpdateUserRoleRequest(BaseModel):
    user_id: str
    role: str

class SuspendUserRequest(BaseModel):
    user_id: str
