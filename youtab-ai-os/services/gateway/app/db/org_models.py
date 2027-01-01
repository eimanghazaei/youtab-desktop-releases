from sqlalchemy import Column, String, Boolean

from app.db.database import Base

class Organization(Base):

    __tablename__ = "organizations"

    id = Column(
        String,
        primary_key=True,
        index=True
    )

    name = Column(
        String,
        nullable=False,
        unique=True
    )

    plan = Column(
        String,
        default="free"
    )

    active = Column(
        Boolean,
        default=True
    )
