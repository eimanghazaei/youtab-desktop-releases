"""The atomic reservation lifecycle: reserve, settle, release, expire, adjust.

One lock, and why that is the whole concurrency design
------------------------------------------------------
Two requests racing for the last Compute Unit conflict over rows that do not
exist yet. No ``SELECT ... FOR UPDATE`` can serialize them, because there is
nothing to lock: both read the same total, both see room, both insert. That is
write skew, and it is the default outcome of the obvious implementation.

So every mutating path takes ``pg_advisory_xact_lock`` keyed on the billing
account and product, and does its counting and its insert inside that lock.
Unrelated accounts never contend. The ``_xact_`` variant releases on commit
**or rollback**, so a worker that dies mid-transaction cannot leave the lock
held — which a session-level advisory lock would.

Exactly one lock is ever acquired, so lock-order deadlock is not merely
unlikely, it is unrepresentable: there is no second lock to order against.

What is NOT used, deliberately: no process-local mutex, no in-memory counter,
no "one worker" assumption. Those work until the service runs twice.

Idempotency
-----------
``(billing_account_id, product_id, idempotency_key)`` is unique. A duplicate
reserve loses the insert race, reads the winner back, and returns it — so a
retry from any instance gets the same reservation rather than a second one. If
the retry carries *different* parameters under the same key it is refused: the
same key describing two different requests is a client bug or an attack, and
returning the first answer to the second question would be silently wrong.

Settlement is exactly-once through the state machine rather than a flag: a
second settle finds the reservation already terminal and replays the stored
result. Nothing is added twice because the transition does not exist twice.

No document crosses this boundary
---------------------------------
Neither ``reserve`` nor ``settle`` accepts an entitlement or a pricing
document. They accept a :class:`~app.usage.binding.BoundAuthority`, which
carries row identifiers and is re-derived from those rows on every call — so
the limits and rates that get enforced are always the published ones. An
earlier shape passed the documents in and checked the pricing *version string*
against the reservation; that check cannot see the numbers inside the object,
so a caller with the right version string could still settle at any rates it
chose. The seam is gone rather than guarded.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Final

from app.commerce.catalogue import CommerceRefused, retail_for_entitlement
from app.commerce.contracts import CommerceContractError, offering_digest
from app.db.usage_ledger_models import (
    SimorghApiPurchase,
    UsageCreditFunding,
    UsageLedgerEvent,
    UsageReservation,
)
from app.entitlements.contracts import ProfileMetering
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .binding import (
    BoundAuthority,
    authority_for_reservation,
    resolve_authority,
    verify_authority,
)
from .contracts import (
    CODE_FIRST_ROUTE_ID,
    LedgerEventType,
    ProviderUsage,
    ReservationState,
    UsageRefusalCode,
    UsageRefused,
    UsageSource,
    next_state,
    parse_workload,
)
from .windows import (
    account_window_reset_at,
    active_concurrency,
    compute_units_used,
    profile_requests_used,
    provider_cost_used,
    window_reset_at,
)

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from app.brain.contracts import BrainRequest, BrainResult

#: How long a reservation may hold a concurrency slot without an outcome.
#: Generous enough for a slow streamed answer, short enough that a crashed
#: worker's slot returns without an operator noticing.
DEFAULT_LEASE_SECONDS = 15 * 60

def _account_lock_key(product_id: str, billing_account_id: str) -> int:
    """Deterministic 63-bit advisory-lock key for one account and product.

    A collision costs liveness — two unrelated accounts serialize — and never
    correctness, because the lock is only ever used to make one account's
    counting atomic. blake2b rather than Python's ``hash`` because the latter
    is salted per process, so two workers would compute different keys for the
    same account and the lock would protect nothing.
    """
    digest = hashlib.blake2b(
        f"{product_id}\x00{billing_account_id}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") & 0x7FFF_FFFF_FFFF_FFFF


def _lock_account(db: Session, *, product_id: str, billing_account_id: str) -> None:
    db.execute(
        text("SELECT pg_advisory_xact_lock(:key)"),
        {"key": _account_lock_key(product_id, billing_account_id)},
    )


def _db_now(db: Session) -> datetime:
    """The DATABASE clock. Every window edge and every lease deadline uses it.

    Taking ``now`` from the application host would put reservation timestamps
    and the SQL that reads them on two different clocks, and a few seconds of
    drift between workers is enough to make a boundary test pass on one machine
    and fail on another.
    """
    return db.execute(text("SELECT now()")).scalar_one()


def _fingerprint(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


#: Every caller-supplied string, with the width of the column it lands in.
#: ``provenance_ref`` has no column limit — it is TEXT so an Owner can explain a
#: correction in a sentence — so it carries a deliberate one instead.
_FIELD_LIMITS: Final[dict[str, int]] = {
    "billing_account_id": 64,
    "tenant_id": 64,
    "principal_user_id": 64,
    "product_id": 64,
    "profile_id": 64,
    "engine_id": 64,
    "operation": 32,
    "idempotency_key": 128,
    "correlation_id": 64,
    "provenance_ref": 512,
}


def _bounded(field: str, value: str | None, *, required: bool = True) -> None:
    """Refuse an oversized or empty identifier BEFORE the database sees it.

    Letting the column refuse it looks equivalent and is not. A driver's
    constraint error quotes the failing statement's parameters, so an oversized
    value — which is attacker-supplied by definition, since no legitimate client
    sends a four-kilobyte idempotency key — comes back inside a multi-kilobyte
    exception message and lands in every log that catches it. Measured on this
    path before the check existed: 149 characters of the hostile value echoed in
    a 2.6 KB message.

    So the refusal happens here, and it carries the field, the limit and the
    length. Never the value: a length is what an operator needs to act, and the
    content is exactly what must not be repeated.

    Empty is refused too, for the required fields. An empty idempotency key is
    not a missing key — it is a key every request in the account shares, so the
    second request would replay the first.
    """
    limit = _FIELD_LIMITS[field]
    if value is None:
        if required:
            raise UsageRefused(
                UsageRefusalCode.IDENTIFIER_TOO_LONG, f"{field} is required", field=field
            )
        return
    if required and not value.strip():
        raise UsageRefused(
            UsageRefusalCode.IDENTIFIER_TOO_LONG, f"{field} must not be empty", field=field
        )
    if len(value) > limit:
        log.warning("usage outcome=identifier_too_long field=%s length=%d", field, len(value))
        raise UsageRefused(
            UsageRefusalCode.IDENTIFIER_TOO_LONG,
            f"{field} is longer than this system accepts",
            field=field,
            limit=limit,
            length=len(value),
        )


@dataclass(frozen=True)
class ReservationOutcome:
    """What a lifecycle call did. Safe to log; carries no credential material."""

    reservation_id: str
    state: ReservationState
    compute_units: int
    micro_usd: int
    replayed: bool = False
    overage_compute_units: int = 0
    overage_micro_usd: int = 0
    earned_retail_units: int = 0


def _append_event(
    db: Session,
    *,
    reservation: UsageReservation,
    event_type: LedgerEventType,
    state_before: ReservationState | None,
    state_after: ReservationState,
    occurred_at: datetime,
    delta_cu: int = 0,
    delta_micro_usd: int = 0,
    retail_delta_units: int = 0,
    usage: ProviderUsage | None = None,
    engine_id: str | None = None,
    reason_code: str | None = None,
    provenance_ref: str | None = None,
    requires_reconciliation: bool = False,
) -> UsageLedgerEvent:
    """Append one immutable event. The ONLY way the ledger grows.

    ``sequence`` is computed under the account lock, so two events for one
    reservation cannot collide — and the unique constraint on
    ``(reservation_id, sequence)`` catches it if that reasoning is ever wrong.
    """
    seq = (
        db.execute(
            select(func.coalesce(func.max(UsageLedgerEvent.sequence), 0)).where(
                UsageLedgerEvent.reservation_id == reservation.id
            )
        ).scalar_one()
        + 1
    )
    usage = usage or ProviderUsage()
    event = UsageLedgerEvent(
        id=f"led_{uuid.uuid4().hex}",
        sequence=seq,
        reservation_id=reservation.id,
        event_type=event_type.value,
        state_before=state_before.value if state_before else None,
        state_after=state_after.value,
        occurred_at=occurred_at,
        billing_account_id=reservation.billing_account_id,
        tenant_id=reservation.tenant_id,
        principal_user_id=reservation.principal_user_id,
        product_id=reservation.product_id,
        package_key=reservation.package_key,
        entitlement_version_id=reservation.entitlement_version_id,
        pricing_policy_id=reservation.pricing_policy_id,
        pricing_policy_version=reservation.pricing_policy_version,
        retail_commercial_version_id=reservation.retail_commercial_version_id,
        retail_commercial_digest=reservation.retail_commercial_digest,
        profile_id=reservation.profile_id,
        operation=reservation.operation,
        engine_id=engine_id,
        delta_compute_units=delta_cu,
        delta_micro_usd=delta_micro_usd,
        retail_delta_units=retail_delta_units,
        cached_input_tokens=usage.cached_input_tokens,
        uncached_input_tokens=usage.uncached_input_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        image_units=usage.image_units,
        audio_units=usage.audio_units,
        file_processing_units=usage.file_processing_units,
        tool_calls=usage.tool_calls,
        agent_steps=usage.agent_steps,
        usage_source=usage.source.value,
        reason_code=reason_code,
        provenance_ref=provenance_ref,
        correlation_id=reservation.correlation_id,
        requires_reconciliation=requires_reconciliation,
    )
    db.add(event)
    db.flush()
    return event


def sweep_expired(db: Session, *, billing_account_id: str, product_id: str, now: datetime) -> int:
    """Expire leases that have run out, returning their slots.

    Called at the head of every reserve, under the lock, rather than left to a
    background job. A crashed worker's slot must come back without depending on
    a sweeper having run recently — otherwise one crash reduces an account's
    concurrency until somebody notices.
    """
    stale = (
        db.execute(
            select(UsageReservation).where(
                UsageReservation.billing_account_id == billing_account_id,
                UsageReservation.product_id == product_id,
                UsageReservation.state == ReservationState.RESERVED.value,
                UsageReservation.lease_expires_at <= now,
            )
        )
        .scalars()
        .all()
    )
    for reservation in stale:
        before = ReservationState(reservation.state)
        after = next_state(before, LedgerEventType.EXPIRED)
        _append_event(
            db,
            reservation=reservation,
            event_type=LedgerEventType.EXPIRED,
            state_before=before,
            state_after=after,
            occurred_at=now,
            # Returns the whole reservation: running sum goes back to zero.
            delta_cu=-reservation.reserved_compute_units,
            delta_micro_usd=-reservation.reserved_micro_usd,
            retail_delta_units=-reservation.retail_reserved_units,
            reason_code="lease_expired",
        )
        reservation.state = after.value
        reservation.resolved_at = now
    db.flush()
    return len(stale)


def reserve(
    db: Session,
    *,
    billing_account_id: str,
    tenant_id: str,
    product_id: str,
    principal_user_id: str | None,
    profile_id: str,
    operation: str,
    estimated_usage: ProviderUsage,
    engine_id: str,
    idempotency_key: str,
    authority: BoundAuthority | None = None,
    retail_required: bool = False,
    retail_code_only: bool | None = None,
    correlation_id: str | None = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> ReservationOutcome:
    """Acquire a slot and a worst-case allowance, atomically, or refuse.

    Order matters and is fixed: lock, sweep, authority, entitlement,
    concurrency, per-tier windows, aggregate CU, hard cost ceiling, then
    insert. Cheap identity checks first so an unentitled profile never consumes
    a slot; the ceiling last because it is the one that must be evaluated
    against the freshest counts.

    ``authority`` is optional and never trusted. Omitted, it is resolved from
    the authenticated billing account. Supplied, only its row identifiers are
    read and the rows behind them are re-verified — so what binds is always a
    published, digest-intact document, whatever object was passed.
    """
    # BEFORE the lock and before any statement: a refusal here costs one
    # comparison, while the same refusal from the database costs a transaction,
    # an aborted savepoint and a log line quoting the value that caused it.
    _bounded("billing_account_id", billing_account_id)
    _bounded("tenant_id", tenant_id)
    _bounded("product_id", product_id)
    _bounded("profile_id", profile_id)
    _bounded("engine_id", engine_id)
    _bounded("operation", operation)
    # From here on the workload is a typed, closed value. `operation` arrived as
    # a caller-supplied string; parse_workload refuses anything this layer does
    # not govern — an unlisted capability, or Agent Call, which is a separate
    # product and must never draw down a Chat/Agent package allowance.
    workload = parse_workload(operation)
    _bounded("idempotency_key", idempotency_key)
    _bounded("principal_user_id", principal_user_id, required=False)
    _bounded("correlation_id", correlation_id, required=False)
    if retail_required and not isinstance(retail_code_only, bool):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "retail execution mode is required"
        )
    if retail_required and (not correlation_id or not principal_user_id):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "retail principal and run binding are required"
        )
    if engine_id == CODE_FIRST_ROUTE_ID and not (retail_required and retail_code_only):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "code-only route requires a retail code hold"
        )
    if engine_id == CODE_FIRST_ROUTE_ID and (
        profile_id != CODE_FIRST_ROUTE_ID or workload.value != "chat"
    ):
        raise UsageRefused(
            UsageRefusalCode.PROFILE_NOT_ENTITLED,
            "code-only route requires its published chat profile",
        )

    _lock_account(db, product_id=product_id, billing_account_id=billing_account_id)
    now = _db_now(db)
    if retail_required and db.scalar(select(SimorghApiPurchase.id).where(
        SimorghApiPurchase.billing_account_id == billing_account_id,
        SimorghApiPurchase.state == "refunded",
    ).limit(1)):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            "customer payment reversal requires reconciliation",
        )

    # An idempotent replay must return the winner rather than race it.
    existing = db.execute(
        select(UsageReservation).where(
            UsageReservation.billing_account_id == billing_account_id,
            UsageReservation.product_id == product_id,
            UsageReservation.idempotency_key == idempotency_key,
        )
    ).scalar_one_or_none()

    # WHAT THE CALLER ASKED FOR, and nothing the server derived. The bound
    # entitlement and pricing versions are deliberately absent: they are
    # resolved server-side, so a publication landing between an attempt and its
    # retry would otherwise turn a legitimate retry into a conflict — and the
    # retry is asking exactly the same question. A genuinely different question
    # still differs here, because a different tier, capability or route is the
    # only way one request differs from another as far as a caller is concerned.
    fingerprint_data = {"profile_id": profile_id, "operation": operation, "engine_id": engine_id}
    if retail_required:
        fingerprint_data.update(
            correlation_id=correlation_id,
            retail_code_only=retail_code_only,
            estimated_usage={
                "input": estimated_usage.total_input_tokens,
                "output": estimated_usage.output_tokens,
                "reasoning": estimated_usage.reasoning_tokens,
                "image": estimated_usage.image_units,
                "audio": estimated_usage.audio_units,
                "file": estimated_usage.file_processing_units,
                "tools": estimated_usage.tool_calls,
                "steps": estimated_usage.agent_steps,
            },
        )
    fingerprint = _fingerprint(fingerprint_data)
    if existing is not None:
        if (
            existing.request_fingerprint != fingerprint
            or (existing.retail_commercial_version_id is not None) != retail_required
        ):
            raise UsageRefused(
                UsageRefusalCode.IDEMPOTENCY_CONFLICT,
                "this idempotency key was used for a different request",
            )
        return ReservationOutcome(
            reservation_id=existing.id,
            state=ReservationState(existing.state),
            compute_units=existing.reserved_compute_units,
            micro_usd=existing.reserved_micro_usd,
            replayed=True,
        )

    sweep_expired(db, billing_account_id=billing_account_id, product_id=product_id, now=now)

    # THE authority for this operation. Either resolved from the authenticated
    # account or re-derived from the rows a supplied authority names — never
    # taken on trust from the object itself.
    bound = (
        verify_authority(db, authority, product_id=product_id, now=now)
        if authority is not None
        else resolve_authority(
            db, billing_account_id=billing_account_id, product_id=product_id, now=now
        )
    )
    entitlements = bound.entitlements
    pricing = bound.pricing
    retail = None
    if retail_required:
        try:
            retail = retail_for_entitlement(
                db, product_id=product_id, entitlement_version_id=bound.entitlement_version_id
            )
        except CommerceRefused as error:
            raise UsageRefused(
                UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
                "the account's published retail tariff is unavailable",
            ) from error
    retail_hold = 0
    if retail is not None:
        tariff = retail.document.simorgh_usage_tariff
        if tariff is None or any(
            (estimated_usage.image_units, estimated_usage.audio_units,
             estimated_usage.file_processing_units, estimated_usage.tool_calls,
             estimated_usage.agent_steps)
        ) or (retail_code_only and not estimated_usage.is_empty):
            raise UsageRefused(
                UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
                "unsupported or unbounded retail usage",
            )
        try:
            retail_hold = tariff.charge_units(
                code_verified=retail_code_only,
                input_tokens=0 if retail_code_only else estimated_usage.total_input_tokens,
                output_tokens=0 if retail_code_only else (
                    estimated_usage.output_tokens + estimated_usage.reasoning_tokens
                ),
            )
        except CommerceContractError as error:
            raise UsageRefused(
                UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "retail usage bound is unavailable"
            ) from error
        if retail_hold <= 0 or retail_hold > 9_223_372_036_854_775_807:
            raise UsageRefused(
                UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "retail hold exceeds supported precision"
            )

    binding_version, permitted_at_reserve = (
        (0, (CODE_FIRST_ROUTE_ID,))
        if retail_required and retail_code_only and engine_id == CODE_FIRST_ROUTE_ID
        else authorized_binding(profile_id)
    )
    if engine_id not in permitted_at_reserve:
        raise UsageRefused(
            UsageRefusalCode.PROFILE_NOT_ENTITLED,
            "the selected route is not authorized for this tier",
            profile_id=profile_id,
        )

    if not entitlements.allows_workload(workload):
        raise UsageRefused(
            UsageRefusalCode.WORKLOAD_NOT_ENTITLED,
            f"this package does not include {workload.value}",
            workload=workload.value,
            granted=list(entitlements.granted_workloads()),
        )

    if not entitlements.allows_profile(profile_id, workload):
        raise UsageRefused(
            UsageRefusalCode.PROFILE_NOT_ENTITLED,
            "this package does not include the requested tier",
            profile_id=profile_id,
        )

    concurrency_limit = entitlements.concurrency_for(workload).max_active_requests
    in_flight = active_concurrency(
        db,
        billing_account_id=billing_account_id,
        product_id=product_id,
        workload=workload.value,
    )
    if in_flight >= concurrency_limit:
        raise UsageRefused(
            UsageRefusalCode.CONCURRENCY_LIMIT,
            "too many requests in flight for this account",
            limit=concurrency_limit,
            used=in_flight,
        )

    for limit in entitlements.request_limits_for(profile_id, workload):
        used = profile_requests_used(
            db,
            billing_account_id=billing_account_id,
            product_id=product_id,
            profile_id=profile_id,
            now=now,
            window_seconds=limit.window_seconds,
            workload=workload.value,
        )
        if used >= limit.max_requests:
            reset_at = window_reset_at(
                db,
                billing_account_id=billing_account_id,
                product_id=product_id,
                profile_id=profile_id,
                now=now,
                window_seconds=limit.window_seconds,
            )
            raise UsageRefused(
                UsageRefusalCode.PROFILE_REQUEST_LIMIT,
                "the rolling request limit for this tier is exhausted",
                profile_id=profile_id,
                limit=limit.max_requests,
                used=used,
                window_seconds=limit.window_seconds,
                reset_at=reset_at.isoformat() if reset_at else None,
                retry_after_seconds=(
                    max(0, int((reset_at - now).total_seconds())) if reset_at else None
                ),
            )

    metering = entitlements.metering_for(profile_id, workload)
    exempt = metering is ProfileMetering.EXEMPT

    # Exempt profiles reserve nothing commercially. They still take a slot,
    # still get a row and still get ledger evidence — zero cost is not zero
    # record.
    if exempt:
        reserved_cu = 0
        reserved_cost = 0
    else:
        reserved_cu = pricing.with_safety_margin(
            pricing.compute_units(estimated_usage, engine_id=engine_id)
        )
        reserved_cost = pricing.with_safety_margin(
            pricing.cost_micro_eur(estimated_usage, engine_id=engine_id)
        )

        cu_limit = entitlements.compute_units_for(workload).max_units
        cu_used = compute_units_used(
            db,
            billing_account_id=billing_account_id,
            product_id=product_id,
            now=now,
            window_seconds=entitlements.compute_units_for(workload).window_seconds,
            workload=workload.value,
        )
        if cu_used + reserved_cu > cu_limit:
            cu_reset = account_window_reset_at(
                db,
                billing_account_id=billing_account_id,
                product_id=product_id,
                now=now,
                window_seconds=entitlements.compute_units_for(workload).window_seconds,
                workload=workload.value,
            )
            raise UsageRefused(
                UsageRefusalCode.COMPUTE_UNIT_LIMIT,
                "the Compute Unit allowance for this period is exhausted",
                limit=cu_limit,
                used=cu_used,
                requested=reserved_cu,
                reset_at=cu_reset.isoformat() if cu_reset else None,
                retry_after_seconds=max(0, int((cu_reset - now).total_seconds()))
                if cu_reset
                else None,
            )

        ceiling = entitlements.provider_cost_for(workload).hard_ceiling_micro_usd
        cost_used = provider_cost_used(
            db,
            billing_account_id=billing_account_id,
            product_id=product_id,
            now=now,
            window_seconds=entitlements.provider_cost_for(workload).window_seconds,
            workload=workload.value,
        )
        # The hard ceiling is a barrier, not an allowance: a request that would
        # cross it does not start. No paid-provider call happens after this.
        if cost_used + reserved_cost > ceiling:
            cost_reset = account_window_reset_at(
                db,
                billing_account_id=billing_account_id,
                product_id=product_id,
                now=now,
                window_seconds=entitlements.provider_cost_for(workload).window_seconds,
                workload=workload.value,
            )
            raise UsageRefused(
                UsageRefusalCode.COST_HARD_CEILING,
                "the provider-cost ceiling for this period has been reached",
                limit=ceiling,
                used=cost_used,
                reset_at=cost_reset.isoformat() if cost_reset else None,
                retry_after_seconds=max(0, int((cost_reset - now).total_seconds()))
                if cost_reset
                else None,
            )

    if retail is not None:
        mismatched = db.execute(
            select(UsageReservation.id).where(
                UsageReservation.billing_account_id == billing_account_id,
                UsageReservation.product_id == product_id,
                UsageReservation.state == ReservationState.RESERVED.value,
                UsageReservation.retail_commercial_version_id.is_not(None),
                (UsageReservation.retail_currency != tariff.currency)
                | (UsageReservation.retail_units_per_major != tariff.units_per_major),
            ).limit(1)
        ).first()
        if mismatched:
            raise UsageRefused(
                UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
                "an older retail currency or precision has an active hold",
            )
        funded = db.scalar(select(func.coalesce(func.sum(UsageCreditFunding.amount_units), 0)).where(
            UsageCreditFunding.billing_account_id == billing_account_id,
            UsageCreditFunding.product_id == product_id,
            UsageCreditFunding.currency == tariff.currency,
            UsageCreditFunding.units_per_major == tariff.units_per_major,
        ))
        held = db.scalar(select(func.coalesce(func.sum(UsageReservation.retail_reserved_units), 0)).where(
            UsageReservation.billing_account_id == billing_account_id,
            UsageReservation.product_id == product_id,
            UsageReservation.retail_currency == tariff.currency,
            UsageReservation.retail_units_per_major == tariff.units_per_major,
            UsageReservation.state == ReservationState.RESERVED.value,
        ))
        earned = db.scalar(select(func.coalesce(func.sum(UsageLedgerEvent.retail_delta_units), 0))
            .join(UsageReservation, UsageReservation.id == UsageLedgerEvent.reservation_id).where(
                UsageReservation.billing_account_id == billing_account_id,
                UsageReservation.product_id == product_id,
                UsageReservation.retail_currency == tariff.currency,
                UsageReservation.retail_units_per_major == tariff.units_per_major,
                UsageLedgerEvent.event_type.in_(
                    (LedgerEventType.SETTLED.value, LedgerEventType.SETTLED_LATE.value)
                ),
            ))
        if funded - held - earned < retail_hold:
            raise UsageRefused(
                UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT,
                "verified customer credit is insufficient for this operation",
            )

    reservation = UsageReservation(
        id=f"res_{uuid.uuid4().hex}",
        billing_account_id=billing_account_id,
        tenant_id=tenant_id,
        principal_user_id=principal_user_id,
        product_id=product_id,
        package_key=bound.package_key,
        entitlement_version_id=bound.entitlement_version_id,
        pricing_policy_id=bound.pricing_policy_id,
        pricing_policy_version=bound.pricing_policy_version,
        retail_commercial_version_id=retail.version_id if retail else None,
        retail_commercial_digest=offering_digest(retail.document) if retail else None,
        retail_currency=tariff.currency if retail else None,
        retail_units_per_major=tariff.units_per_major if retail else None,
        retail_reserved_units=retail_hold,
        profile_id=profile_id,
        engine_id=engine_id,
        binding_version=binding_version,
        authorized_engine_ids=list(permitted_at_reserve),
        operation=operation,
        state=ReservationState.RESERVED.value,
        created_at=now,
        lease_expires_at=now + timedelta(seconds=lease_seconds),
        reserved_compute_units=reserved_cu,
        reserved_micro_usd=reserved_cost,
        metering=metering.value,
        idempotency_key=idempotency_key,
        request_fingerprint=fingerprint,
        correlation_id=correlation_id,
    )
    db.add(reservation)
    try:
        db.flush()
    except IntegrityError:
        # Lost the unique race despite the lock (different product/account key
        # collision, or a caller reusing a key across a lock boundary). Read
        # the winner back rather than surfacing a database error.
        db.rollback()
        raise UsageRefused(
            UsageRefusalCode.IDEMPOTENCY_CONFLICT,
            "a reservation for this idempotency key already exists",
        ) from None

    _append_event(
        db,
        reservation=reservation,
        event_type=LedgerEventType.RESERVED,
        state_before=None,
        state_after=ReservationState.RESERVED,
        occurred_at=now,
        delta_cu=reserved_cu,
        delta_micro_usd=reserved_cost,
        retail_delta_units=retail_hold,
        engine_id=engine_id,
        usage=ProviderUsage(source=estimated_usage.source),
    )
    return ReservationOutcome(
        reservation_id=reservation.id,
        state=ReservationState.RESERVED,
        compute_units=reserved_cu,
        micro_usd=reserved_cost,
    )


def authorized_binding(profile_id: str) -> tuple[int, tuple[str, ...]]:
    """(binding_version, authorized engine ids) from the AUTHORITATIVE catalogue.

    Read at RESERVE time only, then snapshotted onto the reservation. Never
    consulted at settlement: the catalogue is versioned and mutable, and a
    rebind between reserve and settle would otherwise refuse work that ran
    legitimately under the old binding, or retroactively authorise an engine
    that was not permitted when the request ran. The second is a hole; both are
    time-of-check/time-of-use bugs the snapshot removes entirely.

    Primary plus declared alternates, never anything a caller sent. An absent
    binding yields an empty set, which refuses — a governance gap is not a
    licence.
    """
    from app.engine_registry.profiles import get_profile_catalogue

    try:
        profile = get_profile_catalogue().profile(profile_id)
    except Exception:
        return 0, ()
    binding = profile.current_binding()
    if binding is None:
        return 0, ()
    return int(profile.current_binding_version or 0), tuple(binding.engine_ids())


def authorized_engines(profile_id: str) -> tuple[str, ...]:
    """Reserve-time convenience wrapper."""
    return authorized_binding(profile_id)[1]


#: What every lifecycle call answers when the reservation is not this account's,
#: WORD FOR WORD what it answers when there is no such reservation at all.
#:
#: A reservation id is a random 32-hex string, but "not yours" and "not there"
#: must still be indistinguishable: any difference — a different code, a
#: different message, a different latency profile — turns the id space into an
#: oracle that confirms which ids exist. Object-level authorization is the
#: control; not leaking existence is what stops the control from being mapped.
_NO_SUCH_RESERVATION = "no such reservation"


def _load_locked(db: Session, reservation_id: str, *, billing_account_id: str) -> UsageReservation:
    """Load one reservation THIS ACCOUNT owns, and lock the account.

    ``billing_account_id`` is required rather than optional, and comes from the
    authenticated principal's database row. A reservation id alone must never
    be sufficient to settle, release, fail or adjust: an id that leaked into a
    log, a trace or another tenant's error message would otherwise let its
    holder move somebody else's usage — the classic broken-object-level
    authorization shape, where the object reference *is* the authorization.
    """
    reservation = db.get(UsageReservation, reservation_id)
    if reservation is None or reservation.billing_account_id != billing_account_id:
        if reservation is not None:
            log.warning("usage outcome=cross_account_reservation_access")
        raise UsageRefused(UsageRefusalCode.ILLEGAL_TRANSITION, _NO_SUCH_RESERVATION)
    _lock_account(
        db,
        product_id=reservation.product_id,
        billing_account_id=reservation.billing_account_id,
    )
    db.refresh(reservation)
    return reservation


def settle(
    db: Session,
    *,
    reservation_id: str,
    billing_account_id: str,
    usage: ProviderUsage,
    engine_id: str,
) -> ReservationOutcome:
    """Record what actually happened. Exactly once, whatever the retry count.

    Late settlement — a settle arriving after the lease expired — is a distinct
    transition to its own terminal state. The usage really happened, so it is
    recorded and it counts against the account's windows; but the reservation
    is not revived and the concurrency slot, already returned at expiry, is not
    re-acquired. If recording it takes a window past its limit, the excess is
    stored as an explicit overage and flagged for reconciliation rather than
    silently absorbed or silently discarded.
    """
    reservation = _load_locked(db, reservation_id, billing_account_id=billing_account_id)
    before = ReservationState(reservation.state)
    now = _db_now(db)
    if reservation.retail_commercial_version_id is not None:
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            "retail verification and settlement are not yet available",
        )

    # AUTHORITY 1 — the engine must be one the catalogue authorises for the
    # RESERVED logical profile. Without this, settlement accepts any engine id
    # the caller passes and prices it, which is how a cheap tier gets settled
    # at another engine's rates. A caller can no more choose the engine at
    # settlement than it could at reservation.
    # THE snapshot taken at reserve time — deliberately NOT the catalogue's
    # current binding. See authorized_binding().
    permitted = tuple(reservation.authorized_engine_ids or ())
    if engine_id not in permitted:
        log.warning(
            "usage outcome=unauthorized_settlement_engine profile=%s",
            reservation.profile_id,
        )
        raise UsageRefused(
            UsageRefusalCode.ILLEGAL_TRANSITION,
            "the execution evidence does not match an authorized route for this tier",
            profile_id=reservation.profile_id,
        )
    # A conflicting replay: a second settlement naming a DIFFERENT engine than
    # the one already recorded is not a retry, it is contradictory evidence.
    recorded = (
        db.execute(
            select(UsageLedgerEvent.engine_id).where(
                UsageLedgerEvent.reservation_id == reservation.id,
                UsageLedgerEvent.event_type.in_(
                    (LedgerEventType.SETTLED.value, LedgerEventType.SETTLED_LATE.value)
                ),
            )
        )
        .scalars()
        .first()
    )
    if recorded is not None and recorded != engine_id:
        raise UsageRefused(
            UsageRefusalCode.IDEMPOTENCY_CONFLICT,
            "settlement evidence conflicts with what was already recorded",
        )
    # An authorised engine other than the one reserved is a FAILOVER: allowed,
    # but recorded as such and flagged, never silently absorbed.
    failover = engine_id != reservation.engine_id

    # Exactly-once: a terminal settled state replays its stored result.
    if before in (ReservationState.SETTLED, ReservationState.EXPIRED_SETTLED):
        return ReservationOutcome(
            reservation_id=reservation.id,
            state=before,
            compute_units=reservation.settled_compute_units or 0,
            micro_usd=reservation.settled_micro_usd or 0,
            replayed=True,
            overage_compute_units=reservation.overage_compute_units,
            overage_micro_usd=reservation.overage_micro_usd,
        )

    late = before is ReservationState.EXPIRED
    event_type = LedgerEventType.SETTLED_LATE if late else LedgerEventType.SETTLED
    after = next_state(before, event_type)  # refuses from released / failed

    # AUTHORITY 2 — the entitlement and the prices are the ones THIS
    # RESERVATION bound at reserve time, loaded from their published rows and
    # re-verified against their digests. There is no parameter to override them
    # and no lookup of what is effective now: re-resolving would re-rate work
    # already done, and accepting a document would let the caller pick its own
    # rates. Loaded here rather than at the top of the function so a replay of
    # an already-settled reservation, which needs neither, cannot be refused by
    # a policy row that changed after the fact.
    bound = authority_for_reservation(db, reservation)
    entitlements = bound.entitlements
    pricing = bound.pricing

    if reservation.metering == ProfileMetering.EXEMPT.value:
        settled_cu = 0
        settled_cost = 0
    else:
        settled_cu = pricing.compute_units(usage, engine_id=engine_id)
        settled_cost = pricing.cost_micro_eur(usage, engine_id=engine_id)

    # The workload is read back from the stored reservation, never taken from
    # the settling caller: the budgets to check are the ones this reservation
    # was admitted under, and a caller that could name a different workload at
    # settlement could settle an Agent run against the Chat budget.
    workload = parse_workload(reservation.operation)

    # Overage: what this settlement pushes past a limit. Computed BEFORE the
    # row is updated so the sums exclude this reservation's own new amount.
    overage_cu = overage_cost = 0
    if reservation.metering == ProfileMetering.METERED.value:
        cu_used = compute_units_used(
            db,
            billing_account_id=reservation.billing_account_id,
            product_id=reservation.product_id,
            now=now,
            window_seconds=entitlements.compute_units_for(workload).window_seconds,
            workload=workload.value,
        )
        cost_used = provider_cost_used(
            db,
            billing_account_id=reservation.billing_account_id,
            product_id=reservation.product_id,
            now=now,
            window_seconds=entitlements.provider_cost_for(workload).window_seconds,
            workload=workload.value,
        )
        # The in-flight row is already inside those sums at its reserved
        # amount; replace that contribution with the settled one.
        held_cu = reservation.reserved_compute_units if before is ReservationState.RESERVED else 0
        held_cost = reservation.reserved_micro_usd if before is ReservationState.RESERVED else 0
        projected_cu = cu_used - held_cu + settled_cu
        projected_cost = cost_used - held_cost + settled_cost
        overage_cu = max(0, projected_cu - entitlements.compute_units_for(workload).max_units)
        overage_cost = max(
            0, projected_cost - entitlements.provider_cost_for(workload).hard_ceiling_micro_usd
        )

    delta_cu = settled_cu - (
        reservation.reserved_compute_units if before is ReservationState.RESERVED else 0
    )
    delta_cost = settled_cost - (
        reservation.reserved_micro_usd if before is ReservationState.RESERVED else 0
    )

    _append_event(
        db,
        reservation=reservation,
        event_type=event_type,
        state_before=before,
        state_after=after,
        occurred_at=now,
        delta_cu=delta_cu,
        delta_micro_usd=delta_cost,
        usage=usage,
        engine_id=engine_id,
        reason_code=("settled_after_expiry" if late else ("engine_failover" if failover else None)),
        requires_reconciliation=bool(late or failover or overage_cu or overage_cost),
    )
    reservation.state = after.value
    reservation.settled_compute_units = settled_cu
    reservation.settled_micro_usd = settled_cost
    reservation.overage_compute_units = overage_cu
    reservation.overage_micro_usd = overage_cost
    reservation.resolved_at = now
    db.flush()

    if late or failover or overage_cu or overage_cost:
        log.warning(
            "usage outcome=%s profile=%s overage_cu=%d overage_micro_usd=%d",
            "settled_after_expiry"
            if late
            else ("engine_failover" if failover else "settled_over_limit"),
            reservation.profile_id,
            overage_cu,
            overage_cost,
        )
    return ReservationOutcome(
        reservation_id=reservation.id,
        state=after,
        compute_units=settled_cu,
        micro_usd=settled_cost,
        overage_compute_units=overage_cu,
        overage_micro_usd=overage_cost,
    )


def settle_verified_code(
    db: Session,
    *,
    reservation_id: str,
    billing_account_id: str,
    request: BrainRequest,
    result: BrainResult,
) -> ReservationOutcome:
    """Earn one frozen retail code-task charge after durable Brain verification.

    The caller must commit this transaction before releasing a verified answer.
    """
    from app.usage.retail_code_evidence import require_verified_code_turn

    reservation = _load_locked(db, reservation_id, billing_account_id=billing_account_id)
    if db.scalar(select(SimorghApiPurchase.id).where(
        SimorghApiPurchase.billing_account_id == billing_account_id,
        SimorghApiPurchase.state == "refunded",
    ).limit(1)):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            "customer payment reversal requires reconciliation",
        )
    before = ReservationState(reservation.state)
    require_verified_code_turn(
        db, reservation=reservation, billing_account_id=billing_account_id,
        request=request, result=result,
    )
    expected_fingerprint = _fingerprint({
        "profile_id": reservation.profile_id,
        "operation": reservation.operation,
        "engine_id": reservation.engine_id,
        "correlation_id": reservation.correlation_id,
        "retail_code_only": True,
        "estimated_usage": {
            "input": 0, "output": 0, "reasoning": 0, "image": 0,
            "audio": 0, "file": 0, "tools": 0, "steps": 0,
        },
    })
    if reservation.request_fingerprint != expected_fingerprint:
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "code-only hold unavailable")
    try:
        retail = retail_for_entitlement(
            db, product_id=reservation.product_id,
            entitlement_version_id=reservation.entitlement_version_id,
        )
        tariff = retail.document.simorgh_usage_tariff
        if tariff is None:
            raise CommerceContractError("retail tariff missing")
        charge = tariff.charge_units(code_verified=True, input_tokens=0, output_tokens=0)
    except (CommerceRefused, CommerceContractError) as error:
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "frozen retail tariff unavailable"
        ) from error
    if (
        retail.version_id != reservation.retail_commercial_version_id
        or offering_digest(retail.document) != reservation.retail_commercial_digest
        or tariff.currency != reservation.retail_currency
        or tariff.units_per_major != reservation.retail_units_per_major
        or charge != reservation.retail_reserved_units
    ):
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "frozen retail tariff mismatch")

    if before is ReservationState.SETTLED:
        event = db.execute(select(UsageLedgerEvent).where(
            UsageLedgerEvent.reservation_id == reservation.id,
            UsageLedgerEvent.event_type == LedgerEventType.SETTLED.value,
        )).scalar_one_or_none()
        if event is None or event.retail_delta_units != charge or any((
            event.cached_input_tokens, event.uncached_input_tokens,
            event.output_tokens, event.reasoning_tokens, event.image_units,
            event.audio_units, event.file_processing_units,
            event.tool_calls, event.agent_steps,
        )):
            raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "earned code receipt unavailable")
        return ReservationOutcome(
            reservation_id=reservation.id, state=before, compute_units=0,
            micro_usd=0, replayed=True, earned_retail_units=charge,
        )
    if before is not ReservationState.RESERVED:
        raise UsageRefused(UsageRefusalCode.ILLEGAL_TRANSITION, "code hold is no longer active")

    now = _db_now(db)
    if now >= reservation.lease_expires_at:
        raise UsageRefused(UsageRefusalCode.ILLEGAL_TRANSITION, "code hold has expired")
    after = next_state(before, LedgerEventType.SETTLED)
    _append_event(
        db, reservation=reservation, event_type=LedgerEventType.SETTLED,
        state_before=before, state_after=after, occurred_at=now,
        delta_cu=-reservation.reserved_compute_units,
        delta_micro_usd=-reservation.reserved_micro_usd,
        retail_delta_units=charge, usage=ProviderUsage(),
        reason_code="verified_code_task",
    )
    reservation.state = after.value
    reservation.settled_compute_units = 0
    reservation.settled_micro_usd = 0
    reservation.resolved_at = now
    db.flush()
    return ReservationOutcome(
        reservation_id=reservation.id, state=after, compute_units=0, micro_usd=0,
        earned_retail_units=charge,
    )


def settle_verified_model_calculation(
    db: Session,
    *,
    reservation_id: str,
    billing_account_id: str,
    request: BrainRequest,
    estimated_usage: ProviderUsage,
    candidate_response: str,
) -> ReservationOutcome:
    """Earn measured retail usage only after exact independent calculation proof.

    The caller must commit this transaction before releasing the answer.
    """
    from app.usage.retail_model_evidence import require_verified_model_calculation

    reservation = _load_locked(db, reservation_id, billing_account_id=billing_account_id)
    if db.scalar(select(SimorghApiPurchase.id).where(
        SimorghApiPurchase.billing_account_id == billing_account_id,
        SimorghApiPurchase.state == "refunded",
    ).limit(1)):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            "customer payment reversal requires reconciliation",
        )
    counts = require_verified_model_calculation(
        db, reservation=reservation, billing_account_id=billing_account_id,
        request=request, estimated_usage=estimated_usage,
        candidate_response=candidate_response,
    )
    prompt, completion, cached, reasoning = counts
    if (
        prompt > estimated_usage.total_input_tokens
        or completion > estimated_usage.output_tokens + estimated_usage.reasoning_tokens
    ):
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "model usage exceeds hold")
    try:
        retail = retail_for_entitlement(
            db, product_id=reservation.product_id,
            entitlement_version_id=reservation.entitlement_version_id,
        )
        tariff = retail.document.simorgh_usage_tariff
        if tariff is None:
            raise CommerceContractError("retail tariff missing")
        charge = tariff.charge_units(
            code_verified=False, input_tokens=prompt, output_tokens=completion,
        )
    except (CommerceRefused, CommerceContractError) as error:
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "frozen retail tariff unavailable",
        ) from error
    if (
        retail.version_id != reservation.retail_commercial_version_id
        or offering_digest(retail.document) != reservation.retail_commercial_digest
        or tariff.currency != reservation.retail_currency
        or tariff.units_per_major != reservation.retail_units_per_major
        or charge <= 0 or charge > reservation.retail_reserved_units
    ):
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "frozen retail tariff mismatch")

    usage = ProviderUsage(
        cached_input_tokens=cached, uncached_input_tokens=prompt - cached,
        output_tokens=completion - reasoning, reasoning_tokens=reasoning,
        source=UsageSource.PROVIDER_REPORTED,
    )
    bound = authority_for_reservation(db, reservation)
    if reservation.metering == ProfileMetering.EXEMPT.value:
        settled_cu = settled_cost = 0
    else:
        settled_cu = bound.pricing.compute_units(usage, engine_id=reservation.engine_id)
        settled_cost = bound.pricing.cost_micro_eur(usage, engine_id=reservation.engine_id)
    if (
        settled_cu > reservation.reserved_compute_units
        or settled_cost > reservation.reserved_micro_usd
    ):
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "model usage exceeds internal hold")

    before = ReservationState(reservation.state)
    if before is ReservationState.SETTLED:
        event = db.execute(select(UsageLedgerEvent).where(
            UsageLedgerEvent.reservation_id == reservation.id,
            UsageLedgerEvent.event_type == LedgerEventType.SETTLED.value,
        )).scalar_one_or_none()
        if event is None or (
            event.retail_delta_units != charge
            or event.reason_code != "verified_model_calculation"
            or event.engine_id != reservation.engine_id
            or event.usage_source != UsageSource.PROVIDER_REPORTED.value
            or reservation.settled_compute_units != settled_cu
            or reservation.settled_micro_usd != settled_cost
            or (event.cached_input_tokens, event.uncached_input_tokens,
                event.output_tokens, event.reasoning_tokens) != (
                    cached, prompt - cached, completion - reasoning, reasoning,
                )
        ):
            raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "earned model receipt unavailable")
        return ReservationOutcome(
            reservation_id=reservation.id, state=before, compute_units=settled_cu,
            micro_usd=settled_cost, replayed=True, earned_retail_units=charge,
        )
    if before is not ReservationState.RESERVED:
        raise UsageRefused(UsageRefusalCode.ILLEGAL_TRANSITION, "model hold is no longer active")

    now = _db_now(db)
    if now >= reservation.lease_expires_at:
        raise UsageRefused(UsageRefusalCode.ILLEGAL_TRANSITION, "model hold has expired")
    after = next_state(before, LedgerEventType.SETTLED)
    _append_event(
        db, reservation=reservation, event_type=LedgerEventType.SETTLED,
        state_before=before, state_after=after, occurred_at=now,
        delta_cu=settled_cu - reservation.reserved_compute_units,
        delta_micro_usd=settled_cost - reservation.reserved_micro_usd,
        retail_delta_units=charge,
        usage=usage,
        engine_id=reservation.engine_id,
        reason_code="verified_model_calculation",
    )
    reservation.state = after.value
    reservation.settled_compute_units = settled_cu
    reservation.settled_micro_usd = settled_cost
    reservation.resolved_at = now
    db.flush()
    return ReservationOutcome(
        reservation_id=reservation.id, state=after,
        compute_units=settled_cu, micro_usd=settled_cost,
        earned_retail_units=charge,
    )


def settle_retail_model_turn(
    db: Session,
    *,
    reservation_id: str,
    billing_account_id: str,
    request: "BrainRequest",
    estimated_usage: ProviderUsage,
    candidate_response: str,
) -> ReservationOutcome:
    """Earn measured retail usage after a verified single-turn Brain model response.

    Verifies the Brain hash chain and provider-reported token counts without requiring
    arithmetic equality. The caller must commit before releasing the answer.
    """
    from app.usage.retail_model_evidence import require_reported_model_turn

    reservation = _load_locked(db, reservation_id, billing_account_id=billing_account_id)
    if db.scalar(select(SimorghApiPurchase.id).where(
        SimorghApiPurchase.billing_account_id == billing_account_id,
        SimorghApiPurchase.state == "refunded",
    ).limit(1)):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            "customer payment reversal requires reconciliation",
        )
    counts = require_reported_model_turn(
        db, reservation=reservation, billing_account_id=billing_account_id,
        request=request, estimated_usage=estimated_usage,
        candidate_response=candidate_response,
    )
    prompt, completion, cached, reasoning = counts
    if (
        prompt > estimated_usage.total_input_tokens
        or completion > estimated_usage.output_tokens + estimated_usage.reasoning_tokens
    ):
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "model usage exceeds hold")
    try:
        retail = retail_for_entitlement(
            db, product_id=reservation.product_id,
            entitlement_version_id=reservation.entitlement_version_id,
        )
        tariff = retail.document.simorgh_usage_tariff
        if tariff is None:
            raise CommerceContractError("retail tariff missing")
        charge = tariff.charge_units(
            code_verified=False, input_tokens=prompt, output_tokens=completion,
        )
    except (CommerceRefused, CommerceContractError) as error:
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "frozen retail tariff unavailable",
        ) from error
    if (
        retail.version_id != reservation.retail_commercial_version_id
        or offering_digest(retail.document) != reservation.retail_commercial_digest
        or tariff.currency != reservation.retail_currency
        or tariff.units_per_major != reservation.retail_units_per_major
        or charge <= 0 or charge > reservation.retail_reserved_units
    ):
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "frozen retail tariff mismatch")

    usage = ProviderUsage(
        cached_input_tokens=cached, uncached_input_tokens=prompt - cached,
        output_tokens=completion - reasoning, reasoning_tokens=reasoning,
        source=UsageSource.PROVIDER_REPORTED,
    )
    bound = authority_for_reservation(db, reservation)
    if reservation.metering == ProfileMetering.EXEMPT.value:
        settled_cu = settled_cost = 0
    else:
        settled_cu = bound.pricing.compute_units(usage, engine_id=reservation.engine_id)
        settled_cost = bound.pricing.cost_micro_eur(usage, engine_id=reservation.engine_id)
    if (
        settled_cu > reservation.reserved_compute_units
        or settled_cost > reservation.reserved_micro_usd
    ):
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "model usage exceeds internal hold")

    before = ReservationState(reservation.state)
    if before is ReservationState.SETTLED:
        event = db.execute(select(UsageLedgerEvent).where(
            UsageLedgerEvent.reservation_id == reservation.id,
            UsageLedgerEvent.event_type == LedgerEventType.SETTLED.value,
        )).scalar_one_or_none()
        if event is None or (
            event.retail_delta_units != charge
            or event.reason_code != "retail_model_turn"
            or event.engine_id != reservation.engine_id
            or event.usage_source != UsageSource.PROVIDER_REPORTED.value
            or reservation.settled_compute_units != settled_cu
            or reservation.settled_micro_usd != settled_cost
            or (event.cached_input_tokens, event.uncached_input_tokens,
                event.output_tokens, event.reasoning_tokens) != (
                    cached, prompt - cached, completion - reasoning, reasoning,
                )
        ):
            raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "earned model receipt unavailable")
        return ReservationOutcome(
            reservation_id=reservation.id, state=before, compute_units=settled_cu,
            micro_usd=settled_cost, replayed=True, earned_retail_units=charge,
        )
    if before is not ReservationState.RESERVED:
        raise UsageRefused(UsageRefusalCode.ILLEGAL_TRANSITION, "model hold is no longer active")

    now = _db_now(db)
    if now >= reservation.lease_expires_at:
        raise UsageRefused(UsageRefusalCode.ILLEGAL_TRANSITION, "model hold has expired")
    after = next_state(before, LedgerEventType.SETTLED)
    _append_event(
        db, reservation=reservation, event_type=LedgerEventType.SETTLED,
        state_before=before, state_after=after, occurred_at=now,
        delta_cu=settled_cu - reservation.reserved_compute_units,
        delta_micro_usd=settled_cost - reservation.reserved_micro_usd,
        retail_delta_units=charge,
        usage=usage,
        engine_id=reservation.engine_id,
        reason_code="retail_model_turn",
    )
    reservation.state = after.value
    reservation.settled_compute_units = settled_cu
    reservation.settled_micro_usd = settled_cost
    reservation.resolved_at = now
    db.flush()
    return ReservationOutcome(
        reservation_id=reservation.id, state=after,
        compute_units=settled_cu, micro_usd=settled_cost,
        earned_retail_units=charge,
    )


def _terminate(
    db: Session,
    *,
    reservation_id: str,
    billing_account_id: str,
    event_type: LedgerEventType,
    reason_code: str,
) -> ReservationOutcome:
    reservation = _load_locked(db, reservation_id, billing_account_id=billing_account_id)
    before = ReservationState(reservation.state)
    now = _db_now(db)

    target = next_state(before, event_type)  # refuses from any terminal state
    _append_event(
        db,
        reservation=reservation,
        event_type=event_type,
        state_before=before,
        state_after=target,
        occurred_at=now,
        delta_cu=-reservation.reserved_compute_units,
        delta_micro_usd=-reservation.reserved_micro_usd,
        retail_delta_units=-reservation.retail_reserved_units,
        reason_code=reason_code,
    )
    reservation.state = target.value
    reservation.resolved_at = now
    db.flush()
    return ReservationOutcome(
        reservation_id=reservation.id, state=target, compute_units=0, micro_usd=0
    )


def release(
    db: Session,
    *,
    reservation_id: str,
    billing_account_id: str,
    reason_code: str = "released",
) -> ReservationOutcome:
    """Return an unused reservation. Refused after settlement."""
    return _terminate(
        db,
        reservation_id=reservation_id,
        billing_account_id=billing_account_id,
        event_type=LedgerEventType.RELEASED,
        reason_code=reason_code,
    )


def fail(
    db: Session,
    *,
    reservation_id: str,
    billing_account_id: str,
    reason_code: str = "execution_failed",
) -> ReservationOutcome:
    """Execution errored with no billable usage. Distinct from a release."""
    return _terminate(
        db,
        reservation_id=reservation_id,
        billing_account_id=billing_account_id,
        event_type=LedgerEventType.FAILED,
        reason_code=reason_code,
    )


def adjust(
    db: Session,
    *,
    reservation_id: str,
    billing_account_id: str,
    delta_compute_units: int,
    delta_micro_usd: int,
    provenance_ref: str,
) -> ReservationOutcome:
    """Owner-authorised correction to an already-settled amount.

    Bounded in three ways, all enforced under the account lock:

    * only from a settled state — there is nothing to correct in a reservation
      that never settled, and ``next_state`` refuses the rest;
    * the cumulative settled amount may not go negative, because a negative
      consumption would credit an account allowance it never had;
    * the original settlement event is never touched. The correction is a new
      append-only event carrying a signed delta, so both remain readable and
      the running sum still reconciles.
    """
    if not provenance_ref or not provenance_ref.strip():
        raise UsageRefused(
            UsageRefusalCode.ILLEGAL_TRANSITION, "an adjustment requires a provenance reference"
        )
    # TEXT has no width to refuse an oversized reference, so the contract does.
    _bounded("provenance_ref", provenance_ref)
    _bounded("billing_account_id", billing_account_id)
    reservation = _load_locked(db, reservation_id, billing_account_id=billing_account_id)
    before = ReservationState(reservation.state)
    now = _db_now(db)
    after = next_state(before, LedgerEventType.ADJUSTED)  # settled states only

    # Exactly-once on the provenance reference. An Owner correction has no
    # idempotency key of its own, but it does have the approval it cites, and
    # applying one approval twice doubles the correction. A retried Admin
    # request therefore replays rather than compounds — refusing would be the
    # other defensible answer, but it turns an ordinary network retry into an
    # incident for an operator who did exactly the right thing.
    already = db.execute(
        select(UsageLedgerEvent.id).where(
            UsageLedgerEvent.reservation_id == reservation.id,
            UsageLedgerEvent.event_type == LedgerEventType.ADJUSTED.value,
            UsageLedgerEvent.provenance_ref == provenance_ref,
        )
    ).first()
    if already is not None:
        return ReservationOutcome(
            reservation_id=reservation.id,
            state=after,
            compute_units=reservation.settled_compute_units or 0,
            micro_usd=reservation.settled_micro_usd or 0,
            replayed=True,
            overage_compute_units=reservation.overage_compute_units,
            overage_micro_usd=reservation.overage_micro_usd,
        )

    new_cu = (reservation.settled_compute_units or 0) + delta_compute_units
    new_cost = (reservation.settled_micro_usd or 0) + delta_micro_usd
    if new_cu < 0 or new_cost < 0:
        raise UsageRefused(
            UsageRefusalCode.ILLEGAL_TRANSITION,
            "an adjustment may not drive cumulative usage below zero",
            current_compute_units=reservation.settled_compute_units,
            current_micro_usd=reservation.settled_micro_usd,
        )

    _append_event(
        db,
        reservation=reservation,
        event_type=LedgerEventType.ADJUSTED,
        state_before=before,
        state_after=after,
        occurred_at=now,
        delta_cu=delta_compute_units,
        delta_micro_usd=delta_micro_usd,
        reason_code="adjustment",
        provenance_ref=provenance_ref,
        requires_reconciliation=True,
    )
    reservation.settled_compute_units = new_cu
    reservation.settled_micro_usd = new_cost
    db.flush()
    return ReservationOutcome(
        reservation_id=reservation.id, state=after, compute_units=new_cu, micro_usd=new_cost
    )


def reconcile(db: Session, reservation_id: str) -> tuple[int, int, int, int]:
    """(ledger CU sum, ledger cost sum, reservation CU, reservation cost).

    The fast path reads reservation rows; the ledger is the evidence. This is
    what proves they agree — the running sum of signed deltas must equal what
    the reservation currently consumes.

    Internal and read-only: no route calls it in this PR, and a later
    reconciliation surface must scope it to an account the way the mutating
    calls do. A missing reservation refuses rather than being reported as
    "zero everywhere", which would read as a reconciled account rather than as
    an absent one.
    """
    reservation = db.get(UsageReservation, reservation_id)
    if reservation is None:
        raise UsageRefused(UsageRefusalCode.ILLEGAL_TRANSITION, _NO_SUCH_RESERVATION)
    sums = db.execute(
        select(
            func.coalesce(func.sum(UsageLedgerEvent.delta_compute_units), 0),
            func.coalesce(func.sum(UsageLedgerEvent.delta_micro_usd), 0),
        ).where(UsageLedgerEvent.reservation_id == reservation_id)
    ).one()
    state = ReservationState(reservation.state)
    if state is ReservationState.RESERVED:
        expect = (reservation.reserved_compute_units, reservation.reserved_micro_usd)
    elif state in (ReservationState.SETTLED, ReservationState.EXPIRED_SETTLED):
        expect = (reservation.settled_compute_units or 0, reservation.settled_micro_usd or 0)
    else:
        expect = (0, 0)
    return int(sums[0]), int(sums[1]), expect[0], expect[1]


__all__ = [
    "DEFAULT_LEASE_SECONDS",
    "ReservationOutcome",
    "adjust",
    "authorized_binding",
    "authorized_engines",
    "fail",
    "reconcile",
    "release",
    "reserve",
    "settle",
    "sweep_expired",
]
