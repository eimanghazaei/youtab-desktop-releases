"""Persistence for the Verifier Mesh (V2 primitive #5).

One append-only table, ``cognitive_verifier_verdict``, records every fused
verdict with its full signal set, conflicts and evidence pointers, scoped by the
isolation keys so a tenant/user/agent can never read another's verdicts. The
verdict is immutable evidence — the ACL grants SELECT + INSERT only.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import JSON, Column, DateTime, Index, Integer, String, Text, func


class VerifierVerdictRow(Base):
    """A durable, append-only fused verdict from the Verifier Mesh."""

    __tablename__ = "cognitive_verifier_verdict"

    id = Column(Integer, primary_key=True, autoincrement=True)
    verdict_id = Column(String(96), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=True)
    agent_id = Column(String(64), nullable=True)
    run_id = Column(String(96), nullable=True)  # provenance link to an agent/brain run
    subject_ref = Column(String(256), nullable=False)  # what was verified
    verdict = Column(String(16), nullable=False)  # pass|fail|uncertain
    confidence = Column(String(8), nullable=False)  # stringified [0,1], exact round-trip
    reason = Column(Text, nullable=False)
    signal_count = Column(Integer, nullable=False, server_default="0")
    conflict_count = Column(Integer, nullable=False, server_default="0")
    signals = Column(JSON, default=list, nullable=False)
    conflicts = Column(JSON, default=list, nullable=False)
    evidence_refs = Column(JSON, default=list, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ux_verifier_verdict_id", "verdict_id", unique=True),
        Index("ix_verifier_verdict_tenant", "tenant_id"),
        Index("ix_verifier_verdict_run", "tenant_id", "run_id"),
        Index("ix_verifier_verdict_subject", "tenant_id", "subject_ref"),
    )


__all__ = ["VerifierVerdictRow"]
