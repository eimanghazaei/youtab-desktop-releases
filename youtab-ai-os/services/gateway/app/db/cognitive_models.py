"""Phase 6.0 — ORM for the ``cognitive_layer_flags`` table.

Single-table schema lands via migration 0022. The 13-flag set is mirrored
from :data:`app.cognitive.flags_registry.KNOWN_FLAG_NAMES`; the property
test in ``tests/cognitive/test_flags_registry.py`` asserts the three
copies (registry, ORM, migration) stay in sync.

Schema (per design doc §6):

* ``tenant_id`` (varchar 64, NOT NULL)
* ``flag_name`` (varchar 64, NOT NULL, CHECK in known set)
* ``enabled`` (boolean, NOT NULL DEFAULT false)
* ``updated_at`` (timestamptz, NOT NULL DEFAULT now())
* ``updated_by_user_id`` (varchar 64, FK users.id, nullable)
* PRIMARY KEY (tenant_id, flag_name)
* INDEX on tenant_id
"""

from __future__ import annotations

from app.cognitive.flags_registry import KNOWN_FLAG_NAMES
from app.db.database import Base
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    PrimaryKeyConstraint,
    String,
    false,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column


def _known_flag_check_expression() -> str:
    """Build the CHECK constraint expression literal-by-literal.

    Values are hard-coded constants from
    :data:`app.cognitive.flags_registry.KNOWN_FLAG_NAMES` — never user
    input — so no escape handling is needed. Sorted for stable expression
    text across migrations.
    """
    quoted = ", ".join(f"'{n}'" for n in sorted(KNOWN_FLAG_NAMES))
    return f"flag_name IN ({quoted})"


class CognitiveLayerFlag(Base):
    """One row per ``(tenant_id, flag_name)`` pair.

    Missing rows mean the flag is default-false. The PATCH endpoint
    (Phase 6.0.8) is the only writer; reads go through
    :func:`app.cognitive.feature_flags.all_flags_for`.
    """

    __tablename__ = "cognitive_layer_flags"

    tenant_id = Column(String(64), nullable=False)
    flag_name = Column(String(64), nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=false())
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_by_user_id = Column(
        String(64),
        ForeignKey("users.id"),
        nullable=True,
    )

    __table_args__ = (
        PrimaryKeyConstraint(
            "tenant_id",
            "flag_name",
            name="pk_cognitive_layer_flags",
        ),
        CheckConstraint(
            _known_flag_check_expression(),
            name="ck_cognitive_layer_flags_known_flag",
        ),
        Index("ix_cognitive_layer_flags_tenant", "tenant_id"),
    )


__all__ = ["CognitiveLayerFlag"]
