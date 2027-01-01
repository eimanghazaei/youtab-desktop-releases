from sqlalchemy import Column
from sqlalchemy import String
from sqlalchemy import Text
from sqlalchemy import DateTime
from sqlalchemy import ForeignKey

from datetime import datetime

from app.db.database import Base

class SupportTicket(Base):
    __tablename__ = "support_tickets"

    id = Column(String, primary_key=True)

    user_id = Column(String, nullable=False)

    subject = Column(String, nullable=False)

    message = Column(Text, nullable=False)

    status = Column(
        String,
        default="open"
    )

    priority = Column(
        String,
        default="normal"
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

class SupportReply(Base):
    __tablename__ = "support_replies"

    id = Column(String, primary_key=True)

    ticket_id = Column(
        String,
        ForeignKey("support_tickets.id")
    )

    user_id = Column(String)

    message = Column(Text)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )
