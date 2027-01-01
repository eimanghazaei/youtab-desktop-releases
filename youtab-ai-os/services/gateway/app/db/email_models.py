from sqlalchemy import Column, String, Boolean, DateTime, Integer
from app.db.database import Base

class EmailLog(Base):
    __tablename__ = "email_logs"

    id = Column(String, primary_key=True, index=True)
    recipient = Column(String, nullable=False, index=True)
    subject = Column(String, nullable=False)
    email_type = Column(String, nullable=False, index=True)
    status = Column(String, default="queued")
    error = Column(String, nullable=True)
    created_at = Column(DateTime, nullable=True)
    sent_at = Column(DateTime, nullable=True)


class OTPCode(Base):
    __tablename__ = "otp_codes"

    id = Column(String, primary_key=True, index=True)
    email = Column(String, nullable=False, index=True)
    code_hash = Column(String, nullable=False)
    purpose = Column(String, nullable=False)
    attempts = Column(Integer, default=0)
    expires_at = Column(DateTime, nullable=False)
    used = Column(Boolean, default=False)
    created_at = Column(DateTime, nullable=True)
