# Imported here because this legacy module is already in the canonical model
# manifest. The WP-13 authority module remains separately reviewable while its
# nine tables are registered in every Alembic/bootstrap interpreter.
from app.db import learning_adoption_models as _learning_adoption_models  # noqa: F401
from app.db.database import Base
from sqlalchemy import Column, Integer, String, Text


class MemoryRecord(Base):
    __tablename__ = "memory_records"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True)
    message = Column(Text)
    response = Column(Text)
