"""Durable, tenant-scoped fencing state for the VERIFY phase (Simorgh V2 #5).

The VERIFY phase must fence stale workers and select the authoritative completion
verdict deterministically. That authority is a **typed, structured row** — never
free-form ``evidence_refs`` — with exactly one fence per ``(tenant_id, run_id,
subject_ref)``. The row holds the highest lease *generation* acquired for the
subject and the id/value/reason of the verdict authoritative at that generation.

The fence is updated in place under ``SELECT ... FOR UPDATE`` (see
``app.cognitive.loop.verify_phase``), so the ACL grants SELECT + INSERT + UPDATE
(never DELETE): fence state is retained, and a rollback must never silently
destroy it.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import BigInteger, Column, DateTime, Index, Integer, String, Text, func


class VerifyPhaseFenceRow(Base):
    """Authoritative fencing/lease state for one verification subject on one run."""

    __tablename__ = "verify_phase_fence"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(String(64), nullable=False)
    run_id = Column(String(96), nullable=False)  # fencing is meaningless without a run
    subject_ref = Column(String(256), nullable=False)
    # Highest lease generation durably acquired for this subject. BigInteger so a
    # monotonic lease cannot overflow a 32-bit column. ``-1`` is the pre-acquire
    # sentinel written by the idempotent bootstrap insert.
    fence_generation = Column(BigInteger, nullable=False, server_default="-1")
    # The verdict authoritative at ``fence_generation`` (nullable only at bootstrap).
    verdict_id = Column(String(96), nullable=True)
    verdict = Column(String(16), nullable=True)  # pass|fail|uncertain
    reason = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    __table_args__ = (
        # One fence per subject per run per tenant — the row we lock FOR UPDATE.
        Index("ux_verify_fence_scope", "tenant_id", "run_id", "subject_ref", unique=True),
        Index("ix_verify_fence_tenant", "tenant_id"),
    )


__all__ = ["VerifyPhaseFenceRow"]
