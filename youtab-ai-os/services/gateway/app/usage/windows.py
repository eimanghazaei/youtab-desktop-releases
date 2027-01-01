"""Rolling-window consumption, computed from reservation state.

Why the reservations table and not the ledger
---------------------------------------------
Both would give the same answer, and the ledger is the evidence — but a window
query runs on every request, and folding every event ever written for an
account is the wrong shape for that. The reservation row carries the current
state and the current amounts, so one indexed range scan answers "what has this
account consumed in the last N seconds". The ledger remains the record; a test
reconciles the two so the fast path can never quietly disagree with the
evidence.

What counts, and what stops counting
------------------------------------
A reservation counts at its worst-case reserved amount while it is in flight —
an in-flight request has already committed that allowance, and pretending
otherwise is how two concurrent requests each spend the last of a budget.
Once it settles, it counts at what actually happened. Once it is released,
failed, or expired without settling, it counts for nothing and the allowance
returns.

Exempt profiles are excluded from the Compute Unit and provider-cost sums and
from nothing else. They still occupy a concurrency slot and still produce
ledger evidence.

Clock
-----
Every bound is computed from an explicit ``now``, which callers take from the
database (``SELECT now()``) so that window edges and ``effective_from``
comparisons sit on one timeline. A window is ``occurred > now - duration``:
strictly greater, so an event exactly one window old has fallen out. That
boundary is asserted in both directions rather than left to chance.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from app.db.usage_ledger_models import UsageReservation
from app.entitlements.contracts import EntitlementDocument, ProfileMetering
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .contracts import (
    ALLOWANCE_CONSUMING_STATES,
    CONCURRENCY_HOLDING_STATES,
    REQUEST_CONSUMING_STATES,
    ReservationState,
)

#: Amount a reservation contributes right now: its worst case while in flight,
#: its actual once settled, nothing once returned. Expressed once, as SQL, so
#: the CU and cost sums cannot drift apart.
_RESERVED = ReservationState.RESERVED.value
_SETTLED_STATES = (ReservationState.SETTLED.value, ReservationState.EXPIRED_SETTLED.value)


def _contribution(column_reserved, column_settled):
    from sqlalchemy import case

    return case(
        (UsageReservation.state == _RESERVED, column_reserved),
        (UsageReservation.state.in_(_SETTLED_STATES), func.coalesce(column_settled, 0)),
        else_=0,
    )


def _window_filter(
    billing_account_id: str,
    product_id: str,
    now: datetime,
    seconds: int,
    workload: str | None = None,
):
    """Rows inside one rolling window, optionally for ONE workload.

    ``workload=None`` counts every governed workload together and exists only
    for account-wide questions. Every per-package budget passes a workload, so
    an Agent run cannot draw down the Chat window and vice versa — the two
    counts never touch the same rows, the same property the per-profile windows
    already rely on.
    """
    clauses = [
        UsageReservation.billing_account_id == billing_account_id,
        UsageReservation.product_id == product_id,
        UsageReservation.created_at > now - timedelta(seconds=seconds),
    ]
    if workload is not None:
        clauses.append(UsageReservation.operation == workload)
    return tuple(clauses)


def compute_units_used(
    db: Session,
    *,
    billing_account_id: str,
    product_id: str,
    now: datetime,
    window_seconds: int,
    workload: str | None = None,
) -> int:
    """Compute Units consumed in the rolling window. Exempt profiles excluded."""
    stmt = select(
        func.coalesce(
            func.sum(
                _contribution(
                    UsageReservation.reserved_compute_units,
                    UsageReservation.settled_compute_units,
                )
            ),
            0,
        )
    ).where(
        *_window_filter(billing_account_id, product_id, now, window_seconds, workload),
        UsageReservation.metering == ProfileMetering.METERED.value,
        UsageReservation.state.in_([s.value for s in ALLOWANCE_CONSUMING_STATES]),
    )
    return int(db.execute(stmt).scalar_one())


def provider_cost_used(
    db: Session,
    *,
    billing_account_id: str,
    product_id: str,
    now: datetime,
    window_seconds: int,
    workload: str | None = None,
) -> int:
    """Provider cost in micro-EUR over the rolling window. Integers only."""
    stmt = select(
        func.coalesce(
            func.sum(
                _contribution(
                    UsageReservation.reserved_micro_usd, UsageReservation.settled_micro_usd
                )
            ),
            0,
        )
    ).where(
        *_window_filter(billing_account_id, product_id, now, window_seconds, workload),
        UsageReservation.metering == ProfileMetering.METERED.value,
        UsageReservation.state.in_([s.value for s in ALLOWANCE_CONSUMING_STATES]),
    )
    return int(db.execute(stmt).scalar_one())


def profile_requests_used(
    db: Session,
    *,
    billing_account_id: str,
    product_id: str,
    profile_id: str,
    now: datetime,
    window_seconds: int,
    workload: str | None = None,
) -> int:
    """Requests against ONE profile's rolling window.

    Per profile id, which is what makes "Eco must never draw down Amour's
    window" true by construction rather than by a rule somebody has to
    remember: the two counts never touch the same rows.
    """
    stmt = select(func.count()).where(
        *_window_filter(billing_account_id, product_id, now, window_seconds, workload),
        UsageReservation.profile_id == profile_id,
        UsageReservation.state.in_([s.value for s in REQUEST_CONSUMING_STATES]),
    )
    return int(db.execute(stmt).scalar_one())


def active_concurrency(
    db: Session, *, billing_account_id: str, product_id: str, workload: str | None = None
) -> int:
    """In-flight reservations for the account, across every device and tab.

    No time window: a slot is held until the reservation leaves RESERVED, by
    settling, failing, being released, or having its lease expire. Exempt
    profiles are counted — Eco costs nothing and still occupies capacity.
    """
    clauses = [
        UsageReservation.billing_account_id == billing_account_id,
        UsageReservation.product_id == product_id,
        UsageReservation.state.in_([s.value for s in CONCURRENCY_HOLDING_STATES]),
    ]
    if workload is not None:
        clauses.append(UsageReservation.operation == workload)
    stmt = select(func.count()).where(*clauses)
    return int(db.execute(stmt).scalar_one())


def window_reset_at(
    db: Session,
    *,
    billing_account_id: str,
    product_id: str,
    profile_id: str,
    now: datetime,
    window_seconds: int,
    workload: str | None = None,
) -> datetime | None:
    """When the oldest consuming request in the window falls out of it.

    This is the server-authoritative ``reset_at`` a limit response carries. A
    client must never compute it: the browser does not know which request was
    oldest, and a countdown guessed from the current time is wrong by exactly
    the age of that request.
    """
    stmt = select(func.min(UsageReservation.created_at)).where(
        *_window_filter(billing_account_id, product_id, now, window_seconds, workload),
        UsageReservation.profile_id == profile_id,
        UsageReservation.state.in_([s.value for s in REQUEST_CONSUMING_STATES]),
    )
    oldest = db.execute(stmt).scalar_one_or_none()
    return None if oldest is None else oldest + timedelta(seconds=window_seconds)


def account_window_reset_at(
    db: Session,
    *,
    billing_account_id: str,
    product_id: str,
    now: datetime,
    window_seconds: int,
    workload: str | None = None,
) -> datetime | None:
    """When the oldest allowance-consuming (metered) reservation falls out.

    Account-wide, unlike :func:`window_reset_at` which is per-profile. This is
    the reset instant a Compute Unit or provider-cost ceiling refusal carries:
    the moment the window's oldest consuming reservation ages out and the
    budget begins to return.
    """
    stmt = select(func.min(UsageReservation.created_at)).where(
        *_window_filter(billing_account_id, product_id, now, window_seconds, workload),
        UsageReservation.metering == ProfileMetering.METERED.value,
        UsageReservation.state.in_([s.value for s in ALLOWANCE_CONSUMING_STATES]),
    )
    oldest = db.execute(stmt).scalar_one_or_none()
    return None if oldest is None else oldest + timedelta(seconds=window_seconds)


def entitlement_metering(document: EntitlementDocument, profile_id: str, workload: str) -> str:
    from app.usage.contracts import Workload

    return document.metering_for(profile_id, Workload(workload)).value


__all__ = [
    "account_window_reset_at",
    "active_concurrency",
    "compute_units_used",
    "entitlement_metering",
    "profile_requests_used",
    "provider_cost_used",
    "window_reset_at",
]
