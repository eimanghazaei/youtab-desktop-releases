"""Durable records for the ADR-0049 consolidation engine.

Three tables, all created by migration ``0080_consolidation_provenance`` and
all registered through ``app.db.model_registry`` so ``create_all`` and the
migration agree:

- ``memory_consolidation_provenance`` — one edge per (consolidated claim,
  source memory). This is *why* a semantic fact or procedure exists: which
  episodes produced it, by what method, and with what confidence contribution.
  ADR-0049's core invariant is "every consolidated claim records durable
  provenance" — this table is where that durability lives, rather than the
  soft ``sources`` JSON blob on ``memory_semantic`` which nothing can join or
  audit. The ``(tenant_id, target_kind, target_id, source_kind, source_id)``
  unique key makes a re-run of the same consolidation window idempotent: the
  second insert of the same edge is a no-op, not a duplicate.

- ``memory_consolidation_cursor`` — the durable resume point for each job, per
  tenant. A job reads ``(cursor.window_end, now]``; a crash mid-run leaves the
  cursor untouched so the window is reprocessed rather than skipped. This is the
  "idempotent and resumable" half of ND-06/ND-08: progress is a committed row,
  not in-memory state.

- ``memory_learning_stage`` — an append-only trail of learning-lifecycle stage
  transitions for each memory (``captured → consolidating → promoted →
  archived``, all reversible). ND-03 requires the stage to be stable across an
  Engine swap and ND-12 requires it to be reversible with full history retained;
  an append-only transition log gives both — the current stage is the latest
  row, and reversing is another row, never a destructive edit.

Tenancy: every table carries ``tenant_id`` and every query in the engine filters
on it before any limit (ND-09). Provenance edges are written only between rows of
one tenant; the writer asserts it, and ``tests/memory/test_consolidation_engine``
proves a cross-tenant edge is refused.

Expand-only: this schema only adds tables and one lexical index. Downgrade drops
exactly these and leaves every memory row intact (ND-12).
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)

#: Version stamped onto every provenance edge and stage transition this build
#: writes. A consumer that understands major N reads rows at major N; an
#: unsupported major fails explicitly rather than being silently reinterpreted
#: (ND-10). Bumping the major is a schema-compatible, additive event because the
#: column already exists to carry it.
PROVENANCE_CONTRACT_VERSION: int = 1
LEARNING_STAGE_CONTRACT_VERSION: int = 1


class MemoryConsolidationProvenance(Base):
    """One durable edge: a consolidated claim and a source memory that fed it."""

    __tablename__ = "memory_consolidation_provenance"

    id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False)

    #: The consolidated claim this edge explains.
    target_kind = Column(String, nullable=False)  # "semantic" | "procedural"
    target_id = Column(String, nullable=False)

    #: The memory that contributed to it.
    source_kind = Column(String, nullable=False)  # "episodic" | ...
    source_id = Column(String, nullable=False)

    #: How the claim was produced — the job name, so provenance is engine-neutral
    #: (ND-02): it records the stored method, never the Engine that ran it.
    method = Column(String, nullable=False)

    #: This source's contribution to the claim's confidence, in [0, 1].
    confidence = Column(Float, nullable=False, default=0.0)

    contract_version = Column(
        Integer, nullable=False, server_default=str(PROVENANCE_CONTRACT_VERSION)
    )
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        # Idempotency: one edge per (claim, source) within a tenant. A second
        # consolidation pass over the same window re-derives the same edge and
        # the insert is a no-op instead of a duplicate.
        UniqueConstraint(
            "tenant_id",
            "target_kind",
            "target_id",
            "source_kind",
            "source_id",
            name="uq_consolidation_provenance_edge",
        ),
        Index("ix_consolidation_provenance_target", "tenant_id", "target_kind", "target_id"),
        Index("ix_consolidation_provenance_source", "tenant_id", "source_kind", "source_id"),
    )


class MemoryConsolidationCursor(Base):
    """The durable high-water mark for one job in one tenant."""

    __tablename__ = "memory_consolidation_cursor"

    id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False)
    user_id = Column(String, nullable=False, server_default="")
    workspace_id = Column(String(128), nullable=False, server_default="")
    authority_decision_id = Column(String(64), nullable=False, server_default="")
    job_name = Column(String, nullable=False)

    #: Everything at or before this instant has been consolidated. The next run
    #: reads ``(window_end, now]``. Advanced only when the window's writes commit.
    window_end = Column(DateTime(timezone=True), nullable=False)

    contract_version = Column(
        Integer, nullable=False, server_default=str(PROVENANCE_CONTRACT_VERSION)
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "workspace_id",
            "authority_decision_id",
            "job_name",
            name="uq_consolidation_cursor_job",
        ),
    )


class MemoryLearningStage(Base):
    """Append-only learning-lifecycle stage transition for one memory.

    The primary key is an autoincrement integer (as ``memory_audit`` does), so
    the insertion order is total and monotonic. Ordering by ``occurred_at`` alone
    is not enough: ``now()`` is the transaction timestamp, so several transitions
    written in one transaction share it, and history must still be read back in
    the order it was written.
    """

    __tablename__ = "memory_learning_stage"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(String, nullable=False)

    memory_kind = Column(String, nullable=False)
    memory_id = Column(String, nullable=False)

    stage = Column(String, nullable=False)  # captured | consolidating | promoted | archived
    previous_stage = Column(String, nullable=True)
    reason = Column(String, nullable=True)

    contract_version = Column(
        Integer, nullable=False, server_default=str(LEARNING_STAGE_CONTRACT_VERSION)
    )
    occurred_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ix_learning_stage_memory", "tenant_id", "memory_kind", "memory_id", "occurred_at"),
    )


__all__ = [
    "LEARNING_STAGE_CONTRACT_VERSION",
    "PROVENANCE_CONTRACT_VERSION",
    "MemoryConsolidationCursor",
    "MemoryConsolidationProvenance",
    "MemoryLearningStage",
]
