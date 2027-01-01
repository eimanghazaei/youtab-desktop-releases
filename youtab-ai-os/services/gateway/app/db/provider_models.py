from sqlalchemy import Column, String, Boolean, Integer, DateTime

from app.db.database import Base

class ProviderRecord(Base):
    __tablename__ = "provider_records"

    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False, unique=True)
    provider_type = Column(String, default="external")

    enabled = Column(Boolean, default=True)
    healthy = Column(Boolean, default=True)

    priority = Column(Integer, default=100)
    latency_ms = Column(Integer, default=0)
    cost_score = Column(Integer, default=50)
    failure_count = Column(Integer, default=0)

    last_checked_at = Column(DateTime, nullable=True)
