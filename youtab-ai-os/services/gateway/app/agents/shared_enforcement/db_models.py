"""Persistence for shared, durable enforcement counters (ADR-0046).

One table, ``shared_enforcement_counters``, holds every counter that must mean
the same thing across workers: request-rate windows, daily spend caps, and live
concurrency slots. A single row per ``(scope, resource_key, window_key)`` is the
whole point — the count lives in the database, not in a per-process dict, so
raising the worker count cannot multiply a ceiling.

Key shape
---------
The composite primary key ``(scope, resource_key, window_key)`` is also the
conflict target for the atomic ``INSERT … ON CONFLICT DO UPDATE`` in
:mod:`app.agents.shared_enforcement.counters`; PostgreSQL needs a unique
constraint there and the primary key supplies it.

* ``scope`` — the enforcement domain, e.g. ``"rate_limit:http"``,
  ``"voice_spend:provider_daily"``, ``"voice_spend:tenant_daily"``,
  ``"concurrency:agent_run"``.
* ``resource_key`` — the principal or resource being counted *within* the scope:
  a caller IP, an SMS provider, a tenant id. Tenant and workspace isolation
  (ADR-0046 ND-09) is structural: two tenants produce two different
  ``resource_key`` values and therefore two different rows, so one principal's
  spend can never touch another's counter.
* ``window_key`` — the time bucket. A fixed-window rate limit uses the window
  index; a daily spend cap uses the UTC date; a live concurrency slot uses the
  constant ``"live"``.

``counter`` is the accumulated amount (a request count, a send count, or the
number of active slots). ``expires_at`` lets stale windows be swept without
affecting correctness — a new window is a new key and starts fresh regardless of
whether the old row was pruned. ``limit_snapshot`` records the ceiling in force
at the last write, for observability and for the versioned-schema obligation
(ND-10): fields are added, never a limit weakened.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    Index,
    String,
    func,
)


class SharedEnforcementCounter(Base):
    """A single shared-durable counter row.

    Mutated only through the atomic helpers in
    :mod:`app.agents.shared_enforcement.counters`; nothing should ``UPDATE`` the
    ``counter`` column with a read-modify-write, which is exactly the race the
    process-local versions had once more than one worker ran.
    """

    __tablename__ = "shared_enforcement_counters"

    scope = Column(String(64), primary_key=True, nullable=False)
    resource_key = Column(String(320), primary_key=True, nullable=False)
    window_key = Column(String(64), primary_key=True, nullable=False)

    counter = Column(BigInteger, nullable=False, server_default="0")
    limit_snapshot = Column(BigInteger, nullable=True)

    window_started_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        # A counter is a floor of zero: release clamps at zero and no consume
        # ever drives it negative. Encoded in the schema so a stray write fails
        # closed at the database rather than silently under-counting a limit.
        CheckConstraint("counter >= 0", name="ck_shared_enforcement_counters_nonneg"),
        # Sweeping stale windows is a range scan on the expiry instant.
        Index("ix_shared_enforcement_counters_expiry", "expires_at"),
    )
