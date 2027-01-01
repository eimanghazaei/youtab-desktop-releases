"""The shared, durable counter primitive (ADR-0046).

Every mutation is a single atomic statement — an ``INSERT … ON CONFLICT DO
UPDATE … WHERE … RETURNING`` — so that N workers hitting the same key serialize
on one row instead of racing N in-process copies. The ``WHERE`` on the conflict
clause is what makes the check-and-commit linearizable: PostgreSQL evaluates
``existing_counter + amount <= limit`` while holding the row lock, so on the last
unit exactly one concurrent caller is granted and the rest read back a refusal
without ever over-counting.

The primitive is deliberately tiny and side-effect-free about *policy*: it never
logs, never audits, never decides whether a refusal should become a 429, a
fail-closed money decision, or retryable backpressure. Those are the callers'
jobs (``app.security.rate_limit`` and ``app.voice.verification.cost_guard``). It
returns a truthful :class:`ConsumeResult` and lets the caller map it.
"""

from __future__ import annotations

import enum
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

if TYPE_CHECKING:
    from sqlalchemy import CursorResult

from .db_models import SharedEnforcementCounter

_TABLE = SharedEnforcementCounter.__table__

#: Env var selecting where enforcement counters live. ``"process"`` (the
#: default) keeps the historical in-process behaviour, which is correct while the
#: gateway runs a single Uvicorn worker — one process is trivially "shared".
#: ``"database"`` engages the shared-durable path in this package and is the
#: prerequisite that must be set in the same authorized change that raises the
#: worker count. Anything else is treated as ``"process"`` (fail safe: never
#: silently assume a shared backend that is not configured).
BACKEND_ENV = "SHARED_ENFORCEMENT_BACKEND"
_DATABASE_BACKEND = "database"

#: The constant ``window_key`` for a live (non-windowed) concurrency counter.
LIVE_WINDOW = "live"


def shared_enforcement_backend() -> str:
    """Return ``"database"`` or ``"process"`` from the environment."""
    return (
        _DATABASE_BACKEND
        if os.getenv(BACKEND_ENV, "").strip().lower() == _DATABASE_BACKEND
        else "process"
    )


def uses_shared_backend() -> bool:
    """True when counters must be read from and written to shared durable state."""
    return shared_enforcement_backend() == _DATABASE_BACKEND


class Outcome(str, enum.Enum):
    """Why a consume/acquire succeeded or did not.

    The distinction between the two refusals is ADR-0046's fail-visible
    contract, not cosmetics:

    * ``LIMIT_EXCEEDED`` — a genuine ceiling breach (rate window full, daily
      spend cap reached). The caller refuses visibly.
    * ``AT_CAPACITY`` — a concurrency slot is momentarily full. The caller
      signals retryable backpressure so the work is re-enqueued and resumes when
      a slot frees; it is never a fabricated success and never silent loss.
    """

    GRANTED = "granted"
    LIMIT_EXCEEDED = "limit_exceeded"
    AT_CAPACITY = "at_capacity"


@dataclass(frozen=True, slots=True)
class ConsumeResult:
    """Outcome of one atomic consume/acquire against the shared counter."""

    outcome: Outcome
    #: Counter value after the grant, or the observed value on a refusal.
    current: int
    #: The ceiling this consume was evaluated against.
    limit: int

    @property
    def granted(self) -> bool:
        return self.outcome is Outcome.GRANTED

    @property
    def retryable(self) -> bool:
        """True when the refusal is backpressure (re-enqueue), not a breach."""
        return self.outcome is Outcome.AT_CAPACITY


def _dialect_insert(session: Session):
    name = session.get_bind().dialect.name
    if name == "postgresql":
        return pg_insert
    if name == "sqlite":
        return sqlite_insert
    raise NotImplementedError(
        f"shared enforcement counters require PostgreSQL (or SQLite for unit "
        f"tests); dialect {name!r} has no atomic conditional-increment path"
    )


def current_value(session: Session, *, scope: str, resource_key: str, window_key: str) -> int:
    """Read the current counter, or ``0`` when the row does not exist yet."""
    value = session.execute(
        select(_TABLE.c.counter).where(
            _TABLE.c.scope == scope,
            _TABLE.c.resource_key == resource_key,
            _TABLE.c.window_key == window_key,
        )
    ).scalar()
    return int(value) if value is not None else 0


def try_consume(
    session: Session,
    *,
    scope: str,
    resource_key: str,
    window_key: str,
    limit: int,
    amount: int = 1,
    window_started_at: datetime | None = None,
    ttl_seconds: int | None = None,
    refuse_outcome: Outcome = Outcome.LIMIT_EXCEEDED,
) -> ConsumeResult:
    """Atomically grant ``amount`` iff the resulting total stays within ``limit``.

    Emits a single ``INSERT … ON CONFLICT DO UPDATE … WHERE … RETURNING``. On a
    brand-new key the row is inserted at ``amount`` (guarded by the pre-check
    below); on a conflict the ``WHERE`` clause admits the increment only while
    ``existing + amount <= limit``. When the clause is false PostgreSQL performs
    no update and ``RETURNING`` yields nothing — the linearizable refusal.

    The mutation is not committed here; the caller owns the transaction boundary
    (the rate limiter commits its own short-lived session, the cost guard commits
    after both provider and tenant caps clear together).
    """
    if amount <= 0:
        raise ValueError(f"amount must be positive, got {amount}")

    # ``amount`` alone exceeding ``limit`` can never fit (this is also how a
    # limit of 0 blocks everything). Report the current value without mutating.
    if amount > limit:
        return ConsumeResult(
            refuse_outcome,
            current_value(session, scope=scope, resource_key=resource_key, window_key=window_key),
            limit,
        )

    now = datetime.now(UTC)
    expires_at = now + timedelta(seconds=ttl_seconds) if ttl_seconds else None
    insert = _dialect_insert(session)

    stmt = (
        insert(_TABLE)
        .values(
            scope=scope,
            resource_key=resource_key,
            window_key=window_key,
            counter=amount,
            limit_snapshot=limit,
            window_started_at=window_started_at or now,
            expires_at=expires_at,
            created_at=now,
            updated_at=now,
        )
        .on_conflict_do_update(
            index_elements=[
                _TABLE.c.scope,
                _TABLE.c.resource_key,
                _TABLE.c.window_key,
            ],
            set_={
                "counter": _TABLE.c.counter + amount,
                "limit_snapshot": limit,
                "updated_at": now,
            },
            where=_TABLE.c.counter + amount <= limit,
        )
        .returning(_TABLE.c.counter)
    )

    granted = session.execute(stmt).scalar()
    if granted is None:
        # WHERE excluded the update: at or over the ceiling. Read the current
        # value for the caller's decision payload; the counter is untouched.
        return ConsumeResult(
            refuse_outcome,
            current_value(session, scope=scope, resource_key=resource_key, window_key=window_key),
            limit,
        )
    return ConsumeResult(Outcome.GRANTED, int(granted), limit)


def try_acquire_slot(
    session: Session, *, scope: str, resource_key: str, limit: int
) -> ConsumeResult:
    """Take one live concurrency slot, or signal retryable backpressure.

    A full pool is ``AT_CAPACITY`` — a temporary condition the durable-execution
    substrate re-enqueues and resumes, never a fabricated grant and never a 503
    refusal. Release the slot with :func:`release_slot` when the work finishes.
    """
    return try_consume(
        session,
        scope=scope,
        resource_key=resource_key,
        window_key=LIVE_WINDOW,
        limit=limit,
        amount=1,
        refuse_outcome=Outcome.AT_CAPACITY,
    )


def release_slot(session: Session, *, scope: str, resource_key: str) -> int:
    """Return one live concurrency slot; returns the counter after release.

    Guarded by ``counter > 0`` so a double release cannot drive the count
    negative (the schema's non-negative CHECK is the backstop). Releasing a slot
    that never existed is a no-op that returns ``0``.
    """
    now = datetime.now(UTC)
    remaining = session.execute(
        update(_TABLE)
        .where(
            _TABLE.c.scope == scope,
            _TABLE.c.resource_key == resource_key,
            _TABLE.c.window_key == LIVE_WINDOW,
            _TABLE.c.counter > 0,
        )
        .values(counter=_TABLE.c.counter - 1, updated_at=now)
        .returning(_TABLE.c.counter)
    ).scalar()
    return int(remaining) if remaining is not None else 0


def sweep_expired(session: Session, *, now: datetime | None = None) -> int:
    """Delete counter rows whose window has expired. Returns rows removed.

    Pruning is storage hygiene only: a stale row cannot corrupt a limit because a
    new window is a new ``window_key`` that starts from zero regardless. Rows
    with a NULL ``expires_at`` (live concurrency slots, un-TTL'd counters) are
    never swept.
    """
    now = now or datetime.now(UTC)
    result = session.execute(
        delete(_TABLE).where(_TABLE.c.expires_at.is_not(None), _TABLE.c.expires_at < now)
    )
    return int(cast("CursorResult[Any]", result).rowcount or 0)


__all__ = [
    "BACKEND_ENV",
    "LIVE_WINDOW",
    "ConsumeResult",
    "Outcome",
    "current_value",
    "release_slot",
    "shared_enforcement_backend",
    "sweep_expired",
    "try_acquire_slot",
    "try_consume",
    "uses_shared_backend",
]
