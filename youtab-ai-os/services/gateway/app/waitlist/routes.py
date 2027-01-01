"""Waitlist status endpoint.

Coming Soon phase — the frontend at ``/welcome/`` calls this to render
the user's waitlist position + a launch countdown. The number is
derived deterministically from ``users.created_at`` order plus a fixed
seed offset so early adopters see meaningful "you're #N" copy without
us having to persist a separate waitlist table.

Formula
-------
``waitlist_number = SEED + count(users.created_at < caller.created_at)``

Where ``SEED = 2148`` (owner-specified starting point). The first-ever
verified user is #2148, the second is #2149, and so on.

Auth
----
Requires a valid access-token JWT (Bearer). Anonymous callers get
401 from the shared ``get_current_user_row`` dependency. This lets the
welcome page personalise the greeting from the DB row rather than
trusting a client-side session blob.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

from app.auth.dependencies import get_current_user_row
from app.db.database import SessionLocal
from app.db.user_models import User
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/waitlist", tags=["waitlist"])


# ---------------------------------------------------------------------------
# Configuration (env-tunable so we can move launch or reseed without deploy)
# ---------------------------------------------------------------------------


def _seed() -> int:
    """Base waitlist number for the first verified user. Owner spec: 2148."""
    try:
        return int(os.getenv("WAITLIST_SEED", "2148"))
    except ValueError:
        return 2148


def _launch_iso() -> str:
    """Public launch date (ISO 8601 UTC). Default 2026-08-09."""
    return os.getenv("WAITLIST_LAUNCH_ISO", "2026-08-09T00:00:00+00:00")


# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------


class WaitlistStatus(BaseModel):
    first_name: str
    last_name: str
    waitlist_number: int
    launch_date: str  # ISO 8601 UTC timestamp
    seconds_until_launch: int  # can go negative once launched


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.get("/status", response_model=WaitlistStatus)
async def waitlist_status(
    current: User = Depends(get_current_user_row),
) -> WaitlistStatus:
    """Return the caller's waitlist position + launch countdown.

    The number is monotonic per user: reordering never happens (we
    always count by ``created_at ASC``). Deleting a user does move
    later users' numbers down by one — acceptable for a marketing
    counter, and DELETEs are exceptional in this table anyway.
    """
    seed = _seed()

    db: Session = SessionLocal()
    try:
        # Count users who verified strictly before this caller. Ties on
        # ``created_at`` are broken by id lexicographic order so two
        # users created in the same millisecond always get distinct
        # numbers.
        ahead = (
            db.query(func.count(User.id))
            .filter(
                (User.created_at < current.created_at)
                | ((User.created_at == current.created_at) & (User.id < current.id)),
            )
            .scalar()
            or 0
        )
    finally:
        db.close()

    waitlist_number = seed + int(ahead)

    launch_iso = _launch_iso()
    try:
        launch_dt = datetime.fromisoformat(launch_iso)
    except ValueError:
        launch_dt = datetime(2026, 8, 9, tzinfo=UTC)

    now = datetime.now(UTC)
    seconds_until_launch = int((launch_dt - now).total_seconds())

    return WaitlistStatus(
        first_name=(current.first_name or "").strip(),
        last_name=(current.last_name or "").strip(),
        waitlist_number=waitlist_number,
        launch_date=launch_dt.isoformat(),
        seconds_until_launch=seconds_until_launch,
    )


__all__ = ["router", "WaitlistStatus"]
