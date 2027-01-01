from app.db.database import Base
from sqlalchemy import Boolean, Column, DateTime, Integer, String


class APIKey(Base):

    __tablename__ = "api_keys"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False)

    hashed_key = Column(String, nullable=False, unique=True)

    scopes = Column(String, default="chat:write")
    rate_limit = Column(String, default="100/min")

    last_used_at = Column(DateTime, nullable=True)
    usage_count = Column(Integer, default=0)

    active = Column(Boolean, default=True)
    key_kind = Column(String, nullable=False, default="legacy", server_default="legacy")
    workspace_id = Column(String(128), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=True)
