from datetime import datetime

from app.db.database import Base
from sqlalchemy import Boolean, Column, DateTime, String, Text


class FeedbackSample(Base):
    __tablename__ = "feedback_samples"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, index=True)
    org_id = Column(String, index=True)
    workspace_mode = Column(String, default="ask")
    prompt = Column(Text, nullable=False)
    response = Column(Text, nullable=True)
    feedback = Column(String, default="neutral")
    correction = Column(Text, nullable=True)
    approved_for_training = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class AgentCallTask(Base):
    __tablename__ = "agent_call_tasks"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, index=True)
    user_id = Column(String, index=True)
    contact_name = Column(String, nullable=False)
    phone_number = Column(String, nullable=False)
    message = Column(Text, nullable=False)

    voice_id = Column(String, default="youtab_warm_female_en")
    language = Column(String, default="en-US")
    caller_id = Column(String, nullable=True)
    caller_display_name = Column(String, nullable=True)
    caller_id_mode = Column(String, default="user")
    schedule_type = Column(String, default="now")
    scheduled_at = Column(String, nullable=True)

    status = Column(String, default="queued")
    claimed_at = Column(DateTime(timezone=True), nullable=True)
    recording_url = Column(String, nullable=True)
    transcript = Column(Text, nullable=True)
    report = Column(Text, nullable=True)
    consent_required = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
