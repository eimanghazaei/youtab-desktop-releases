"""Authorization and single-claim primitives for side-effecting agent calls."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from app.auth.permissions_catalog import PERM_AGENT_CALLS_EXECUTE


def _value(principal: Any, key: str, default: Any = None) -> Any:
    if isinstance(principal, dict):
        return principal.get(key, default)
    return getattr(principal, key, default)


def is_agent_call_authorized(principal: Any) -> bool:
    """Fail closed unless an active principal may initiate paid calls."""

    if not principal or not bool(_value(principal, "active", False)):
        return False
    if bool(_value(principal, "locked", False)):
        return False
    if _value(principal, "role") == "super_admin":
        return True
    permissions = _value(principal, "permissions", ()) or ()
    return PERM_AGENT_CALLS_EXECUTE in permissions


def parse_scheduled_at(value: str | None) -> datetime | None:
    """Parse an explicitly zoned ISO timestamp and normalize it to UTC."""

    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


def agent_call_recovery_status(
    voice_call: Any,
    *,
    now: datetime,
    grace_period: timedelta = timedelta(minutes=5),
) -> str | None:
    """Resolve durable provider state without retrying an uncertain paid call."""

    if voice_call is None:
        return None
    status = _value(voice_call, "status")
    if not status:
        return None
    if _value(voice_call, "external_call_sid") or status != "initiated":
        return str(status)

    started_at = _value(voice_call, "started_at")
    if not isinstance(started_at, datetime):
        return None
    if started_at.tzinfo is None or started_at.utcoffset() is None:
        started_at = started_at.replace(tzinfo=UTC)
    else:
        started_at = started_at.astimezone(UTC)
    if started_at <= now.astimezone(UTC) - grace_period:
        return "dispatch_unknown"
    return None


def is_agent_call_claim_expired(
    task: Any,
    *,
    now: datetime,
    lease: timedelta = timedelta(minutes=5),
) -> bool:
    """Fail closed for legacy or expired claims with no durable call row."""

    claimed_at = _value(task, "claimed_at")
    if not isinstance(claimed_at, datetime):
        return True
    if claimed_at.tzinfo is None or claimed_at.utcoffset() is None:
        claimed_at = claimed_at.replace(tzinfo=UTC)
    else:
        claimed_at = claimed_at.astimezone(UTC)
    return claimed_at <= now.astimezone(UTC) - lease


def transition_agent_call_task_status(
    database: Any,
    task_model: Any,
    *,
    task_id: str,
    tenant_id: str,
    user_id: str,
    allowed_statuses: tuple[str, ...],
    new_status: str,
    updates: dict[Any, Any] | None = None,
) -> bool:
    """Atomically transition a scoped task from an expected state."""

    values = dict(updates or {})
    values[task_model.status] = new_status
    if new_status != "calling" and hasattr(task_model, "claimed_at"):
        values[task_model.claimed_at] = None
    updated = (
        database.query(task_model)
        .filter(
            task_model.id == task_id,
            task_model.org_id == tenant_id,
            task_model.user_id == user_id,
            task_model.status.in_(allowed_statuses),
        )
        .update(values, synchronize_session=False)
    )
    if updated != 1:
        database.rollback()
        return False
    database.commit()
    return True


def block_agent_call_task(
    database: Any,
    task_model: Any,
    *,
    task_id: str,
    tenant_id: str,
    user_id: str,
    allowed_statuses: tuple[str, ...],
) -> bool:
    """Atomically block only a task that has not already been claimed."""

    return transition_agent_call_task_status(
        database,
        task_model,
        task_id=task_id,
        tenant_id=tenant_id,
        user_id=user_id,
        allowed_statuses=allowed_statuses,
        new_status="blocked",
    )


def claim_agent_call_task(
    database: Any,
    task_model: Any,
    *,
    task_id: str,
    tenant_id: str,
    user_id: str,
    allowed_statuses: tuple[str, ...],
) -> Any | None:
    """Atomically transition exactly one eligible task to ``calling``.

    The conditional UPDATE is the serialization point shared by the HTTP route
    and scheduler. A competing claimant observes zero updated rows and performs
    no external side effect.
    """

    updated = (
        database.query(task_model)
        .filter(
            task_model.id == task_id,
            task_model.org_id == tenant_id,
            task_model.user_id == user_id,
            task_model.status.in_(allowed_statuses),
        )
        .update(
            {
                task_model.status: "calling",
                task_model.claimed_at: datetime.now(UTC),
            },
            synchronize_session=False,
        )
    )
    if updated != 1:
        database.rollback()
        return None

    database.commit()
    return (
        database.query(task_model)
        .filter(
            task_model.id == task_id,
            task_model.org_id == tenant_id,
            task_model.user_id == user_id,
            task_model.status == "calling",
        )
        .first()
    )
