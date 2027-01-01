from pydantic import BaseModel
from typing import Optional

class CreateReleaseRequest(BaseModel):
    product_id: str = "youtab_ai_os"
    platform: str
    version: str
    channel: str = "stable"
    file_url: str
    checksum: Optional[str] = None
    size_mb: int = 0
