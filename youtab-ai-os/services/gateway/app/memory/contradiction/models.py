"""The supersession edge — durable, append-only record of a correction.

One row per correction: it points from the *superseded* claim to the
*superseding* one, carries the resolution ``confidence`` and its ``provenance``,
and names the versioned edge kind (ADR-0043 ND-10). The superseded claim row is
**never** mutated or deleted by a supersession; this edge is the entire durable
footprint, which is what keeps a correction non-destructive and reversible.

Retention is enforced in the database, not merely by convention: migration
``0079_memory_supersession`` installs a ``BEFORE DELETE OR UPDATE`` trigger that
refuses to delete an edge or to rewrite its load-bearing columns. Only the
``status`` flag may move — ``active`` → ``reversed`` — when a later supersession
reverses this one (ND-12). This module declares the table; the trigger lives
with the migration so the append-only guarantee travels with the schema.

Kept deliberately free of any dependency beyond ``Base`` and SQLAlchemy: it is
imported by ``app.db.model_registry`` for schema bootstrap, which must not drag
in routers or provider clients.
"""

from __future__ import annotations

from app.db.database import Base
from app.memory.contradiction.types import (
    EDGE_KIND_SUPERSEDES,
    EDGE_KIND_VERSION,
    EDGE_STATUS_ACTIVE,
)
from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    func,
)

#: Canonical index names. Declared once here and reused verbatim by the
#: migration, so the ORM ``create_all`` and the Alembic revision agree on the
#: names a downgrade drops.
IX_SUPERSEDED = "ix_memory_supersession_superseded"
IX_SUPERSEDING = "ix_memory_supersession_superseding"


class MemorySupersession(Base):
    """A supersession edge: superseded_id → superseding_id, with confidence."""

    __tablename__ = "memory_supersession"

    id = Column(String, primary_key=True)

    # Owner scope. An edge may never cross a tenant or workspace boundary
    # (ADR-0043 ND-09); the manager refuses to write one that would, and the
    # recall predicate correlates on ``tenant_id`` as defence in depth. Scope
    # columns are covered by the composite indexes below, not single-column
    # ones, so the ORM ``create_all`` and the migration build the same indexes.
    tenant_id = Column(String, nullable=False)
    user_id = Column(String, nullable=True)
    workspace_id = Column(String, nullable=True)

    # The two endpoints. ``kind`` is the MemoryKind value ("episodic" /
    # "reflective") so a single edge table spans both recall pools.
    superseded_kind = Column(String, nullable=False)
    superseded_id = Column(String, nullable=False)
    superseding_kind = Column(String, nullable=False)
    superseding_id = Column(String, nullable=False)

    # Resolution metadata.
    confidence = Column(Float, nullable=False)
    edge_kind = Column(String, nullable=False, server_default=EDGE_KIND_SUPERSEDES)
    edge_kind_version = Column(Integer, nullable=False, server_default=str(EDGE_KIND_VERSION))
    status = Column(String, nullable=False, server_default=EDGE_STATUS_ACTIVE)
    provenance = Column(JSON, default=dict, nullable=False)

    # Temporal validity: when the superseding claim became current.
    valid_from = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        # Recall exclusion probes (tenant, superseded_kind, superseded_id,
        # status) — the exact shape of ``not_superseded``. An index here speeds
        # ranking without dropping retention (ND-11): superseded rows stay in
        # their own tables, only excluded from the read.
        Index(
            IX_SUPERSEDED,
            "tenant_id",
            "superseded_kind",
            "superseded_id",
            "status",
        ),
        Index(
            IX_SUPERSEDING,
            "tenant_id",
            "superseding_kind",
            "superseding_id",
        ),
    )


__all__ = ["MemorySupersession", "IX_SUPERSEDED", "IX_SUPERSEDING"]
