from sqlalchemy import Column, String, Boolean, DateTime, Integer

from app.db.database import Base

class ReleaseRecord(Base):
    __tablename__ = "release_records"

    id = Column(String, primary_key=True, index=True)
    product_id = Column(String, default="youtab_ai_os", index=True)
    platform = Column(String, nullable=False, index=True)
    version = Column(String, nullable=False)
    channel = Column(String, default="stable")
    file_url = Column(String, nullable=False)
    checksum = Column(String, nullable=True)
    size_mb = Column(Integer, default=0)
    active = Column(Boolean, default=True)
    created_at = Column(DateTime, nullable=True)
