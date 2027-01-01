"""Short-lived delivery state. No bearer credentials or raw chat messages."""
from sqlalchemy import JSON, CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, String, func

from app.db.database import Base


class ExplanationJob(Base):
    __tablename__ = "explanation_queue"

    run_id = Column(String(64), ForeignKey("brain_run.brain_run_id"), primary_key=True)
    tenant_id = Column(String(128), nullable=False)
    workspace_id = Column(String(128), nullable=False)
    user_id = Column(String(128), nullable=False)
    status = Column(String(24), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    expires_at = Column(DateTime(timezone=True), nullable=False)
    lease_owner = Column(String(64))
    lease_expires_at = Column(DateTime(timezone=True))
    attempt_count = Column(Integer, nullable=False, server_default="0")
    result_reference = Column(String(128), nullable=False)
    error_code = Column(String(48))
    binding = Column(JSON, nullable=False)
    projection = Column(JSON, nullable=False)
    delivery = Column(JSON, nullable=False)
    wait_ms = Column(Integer, nullable=False, server_default="0")
    __table_args__ = (
        CheckConstraint("status IN ('queued','leased','dispatching','completed','unavailable',"
                        "'capacity_exceeded','cancelled')", name="ck_explanation_state"),
        CheckConstraint("(status IN ('leased','dispatching') AND lease_owner IS NOT NULL AND "
                        "lease_expires_at IS NOT NULL) OR (status NOT IN ('leased','dispatching') "
                        "AND lease_owner IS NULL AND lease_expires_at IS NULL)", name="ck_explanation_lease"),
        Index("ix_explanation_fifo", "status", "created_at", "run_id"),
        Index("ix_explanation_expiry", "expires_at"),
    )
