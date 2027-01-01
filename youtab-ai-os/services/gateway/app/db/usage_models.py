from sqlalchemy import Column, String, Integer, Date

from app.db.database import Base

class UsageRecord(Base):

    __tablename__ = "usage_records"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, nullable=False, index=True)
    product_id = Column(String, nullable=False, index=True)
    metric = Column(String, nullable=False, index=True)
    usage_date = Column(Date, nullable=False, index=True)
    count = Column(Integer, default=0)
