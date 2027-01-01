"""Encrypted Owner-installed provider credentials; never part of the Registry."""

from app.db.database import Base
from sqlalchemy import Column, String, Text


class ProviderCredential(Base):
    __tablename__ = "provider_credentials"

    provider_id = Column(String(64), primary_key=True)
    ciphertext = Column(Text, nullable=False)
