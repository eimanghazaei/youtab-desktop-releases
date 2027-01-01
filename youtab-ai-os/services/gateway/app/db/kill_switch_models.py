"""ORM model for the platform kill switch singleton.

Mirrors migration ``0040_platform_kill_switch``. The row is always
``id=1`` — see the migration's ``ck_kill_switch_single_row`` check
constraint. Callers should read + update the row inside a transaction
using ``SELECT ... FOR UPDATE`` to serialise concurrent flips.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, Integer, String, Text
from sqlalchemy.sql import func

# Fixed primary key — see migration for the ``ck_kill_switch_single_row``
# check constraint that pins the ID to 1.
KILL_SWITCH_ROW_ID = 1


class PlatformKillSwitch(Base):
    __tablename__ = "platform_kill_switch"

    id = Column(Integer, primary_key=True)
    armed = Column(Boolean, nullable=False, server_default="false", default=False)
    armed_at = Column(DateTime(timezone=True), nullable=True)
    armed_by = Column(String(255), nullable=True)
    armed_by_username = Column(String(255), nullable=True)
    reason = Column(Text, nullable=True)
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    version = Column(Integer, nullable=False, server_default="0", default=0)

    # Table-level constraints (mirrored from migration for documentation
    # only — the DB enforces them regardless of what the ORM says).
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_kill_switch_single_row"),
        CheckConstraint(
            "(armed = false) OR " "(armed_at IS NOT NULL AND armed_by IS NOT NULL)",
            name="ck_kill_switch_armed_audited",
        ),
    )


__all__ = ["PlatformKillSwitch", "KILL_SWITCH_ROW_ID"]
