from sqlalchemy import Column, String, Integer, Boolean, DateTime, JSON
from datetime import datetime

from app.db.database import Base

class FileRecord(Base):
    __tablename__ = "file_records"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=False, index=True)

    workspace_mode = Column(String, default="ask")
    analysis_workspace_id = Column(String(128), nullable=True)
    analysis_sha256 = Column(String(64), nullable=True)
    analysis_query = Column(String(2048), nullable=True)
    # A versioned parse is derived upload data, not a second Memory authority.
    document_extraction = Column(JSON, nullable=True)
    analysis_extraction_sha256 = Column(String(64), nullable=True)
    rag_memory_id = Column(String(64), nullable=True)
    filename = Column(String, nullable=False)
    content_type = Column(String, default="application/octet-stream")
    storage_path = Column(String, nullable=False)
    size_bytes = Column(Integer, default=0)

    processed = Column(Boolean, default=False)
    approved_for_rag = Column(Boolean, default=False)

    created_at = Column(DateTime, default=datetime.utcnow)
