from pydantic import BaseModel

class APIKeyCreateRequest(BaseModel):
    name: str

class APIKeyResponse(BaseModel):
    api_key: str
    key_id: str
