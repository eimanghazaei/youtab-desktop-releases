from datetime import datetime

from fastapi import Header, HTTPException

from app.apikeys.service import verify_api_key
from app.db.database import SessionLocal

def require_api_key(
    x_api_key: str = Header(default=None)
):

    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="missing_api_key"
        )

    api_key = verify_api_key(x_api_key)

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="invalid_api_key"
        )

    db = SessionLocal()

    api_key.last_used_at = datetime.utcnow()
    api_key.usage_count = (api_key.usage_count or 0) + 1

    db.add(api_key)
    db.commit()
    db.refresh(api_key)

    db.close()

    return api_key
