from sqlalchemy import Column, String, Integer, Boolean, DateTime

from app.db.database import Base

class DatasetRecord(Base):
    __tablename__ = "datasets"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, nullable=False, index=True)
    product_id = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False)
    source_type = Column(String, default="manual")
    storage_path = Column(String, nullable=False)
    status = Column(String, default="raw")
    rows_count = Column(Integer, default=0)
    approved_for_training = Column(Boolean, default=False)
    created_at = Column(DateTime, nullable=True)


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, nullable=False, index=True)
    dataset_id = Column(String, nullable=False, index=True)
    model_name = Column(String, nullable=False)
    status = Column(String, default="queued")
    created_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
