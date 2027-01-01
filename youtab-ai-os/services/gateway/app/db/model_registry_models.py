from sqlalchemy import Column, String, Boolean, DateTime, Integer

from app.db.database import Base

class ModelRecord(Base):
    __tablename__ = "model_records"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, nullable=False, index=True)
    product_id = Column(String, nullable=False, index=True)

    name = Column(String, nullable=False)
    family = Column(String, default="youtab")
    provider = Column(String, default="self_hosted")

    status = Column(String, default="registered")
    active = Column(Boolean, default=True)

    created_at = Column(DateTime, nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(String, primary_key=True, index=True)
    model_id = Column(String, nullable=False, index=True)

    version = Column(String, nullable=False)
    artifact_path = Column(String, nullable=False)

    training_job_id = Column(String, nullable=True, index=True)

    deployment_stage = Column(String, default="development")
    is_production = Column(Boolean, default=False)

    eval_score = Column(Integer, default=0)

    created_at = Column(DateTime, nullable=True)
