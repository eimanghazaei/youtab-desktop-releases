"""Pydantic schemas for the platform kill switch routes."""

from __future__ import annotations

from pydantic import BaseModel, Field


class KillSwitchState(BaseModel):
    """Public shape of the singleton kill switch row."""

    armed: bool
    armed_at: str | None = None  # ISO-8601 UTC
    armed_by: str | None = None  # user_id (never a raw email)
    armed_by_username: str | None = None
    reason: str | None = None
    version: int
    updated_at: str  # ISO-8601 UTC
    # Cache TTL — clients should assume the state may be stale for up
    # to this many seconds after a flip until the middleware cache
    # rolls over. Mirrors _CACHE_TTL_SECONDS in kill_switch_middleware.
    middleware_cache_seconds: int = 5


class ArmRequest(BaseModel):
    """Body for POST /v1/superadmin/kill-switch/arm."""

    reason: str = Field(
        min_length=6,
        max_length=1024,
        description=(
            "Free-form operator note explaining why the switch is being "
            "armed. Required so the audit log always carries context."
        ),
    )


__all__ = ["KillSwitchState", "ArmRequest"]
