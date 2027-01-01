"""Wire the usage governance (reserve/settle) into the chat path.

This is the single enforcement seam. It maps the admitted engine to its
logical profile, estimates the turn's cost before streaming, reserves it
atomically (refusing when a ceiling is reached), and settles the real usage
after the stream.

Failure semantics — the reason this module exists
-------------------------------------------------
* A genuine ceiling (:class:`UsageRefused` with a limit code) FAILS CLOSED:
  the turn is refused and the caller returns a structured "locked" response
  carrying ``reset_at`` and the upgrade flag.
* An authorization/config refusal (profile or workload not entitled, an
  idempotency conflict, an illegal transition, an over-long identifier) ALSO
  FAILS CLOSED: serving on any of those is an un-metered or un-authorized turn.
* Unavailable policy or database means no model dispatch. A previously
  verified calculation remains available without its optional explanation.

The daily control is the per-model rolling request limit (Amour 12/6h, Alpha
3/6h+12/24h, …), which counts REQUESTS and is independent of the token
estimate. The monthly control is the provider-cost ceiling (Free v3: $1.00).
The reserve therefore estimates only INPUT tokens (what we are about to send);
output cost is captured for real at settlement, and a turn that carries a
window past its limit is recorded as an explicit overage rather than dropped.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Callable, NoReturn
from uuid import uuid4

from app.commerce.canonical import PRODUCT_ID
from app.engine_registry import get_engine_registry
from app.engine_registry.profiles import get_profile_catalogue
from app.usage.contracts import (
    ProviderUsage,
    UsageRefusalCode,
    UsageRefused,
    UsageSource,
    Workload,
)
from app.usage.binding import resolve_authority
from app.usage.reservation import ReservationOutcome, reserve, settle
from sqlalchemy.exc import SQLAlchemyError

log = logging.getLogger(__name__)


def raise_usage_problem(refused: UsageRefused) -> NoReturn:
    """Keep operator diagnostics private and distinguish outages from user limits."""
    from app.core.problems import raise_problem

    if refused.code == UsageRefusalCode.GOVERNANCE_UNAVAILABLE:
        raise_problem(status=503, type_slug="usage/governance-unavailable",
                      detail="Usage authorization is temporarily unavailable.")
    raise_problem(
        status=429, type_slug="usage/limit-reached", detail="You have reached your usage limit.",
        limit_kind=refused.code.value, reset_at=refused.context.get("reset_at"),
        retry_after_seconds=refused.context.get("retry_after_seconds"),
        upgrade_available=refused.context.get("upgrade_available", True),
    )


def engine_id_for_identity(provider: str, variant: str) -> str | None:
    """The physical engine id for a routed provider/variant, or ``None``.

    An unresolved pair prevents reservation and dispatch.
    """
    try:
        return get_engine_registry().engine_for(provider, variant).engine_id
    except Exception:  # pragma: no cover - registry misread must not break chat
        log.warning(
            "usage_gate outcome=engine_lookup_failed provider=%r variant=%r", provider, variant
        )
        return None


def profile_id_for_engine(engine_id: str) -> str | None:
    """The logical profile whose current binding names ``engine_id``.

    Reverse of :meth:`LogicalProfileCatalogue.eligible_engine_ids`. The binding
    is authoritative: a profile that does not currently name the engine is not
    the profile this turn runs under.
    """
    try:
        catalogue = get_profile_catalogue()
        for profile in catalogue.snapshot.profiles:
            if engine_id in catalogue.eligible_engine_ids(profile.profile_id):
                return profile.profile_id
    except Exception:  # pragma: no cover
        log.warning("usage_gate outcome=profile_lookup_failed engine_id=%r", engine_id)
    return None


def estimate_turn_usage(input_tokens: int) -> ProviderUsage:
    """A conservative, honest reservation estimate: input only.

    Output is unknown before the turn runs and is settled for real afterwards.
    ``source`` is ESTIMATED so a reader can tell this apart from a measurement.
    """
    return ProviderUsage(
        uncached_input_tokens=max(0, input_tokens),
        output_tokens=0,
        source=UsageSource.ESTIMATED,
    )


def snapshot_to_provider_usage(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int,
    cached_prompt_tokens: int,
    reported: bool,
) -> ProviderUsage:
    """Map the chat UsageSnapshot onto the governance ProviderUsage shape.

    Cached and uncached input are kept separate because they are priced
    differently. ``source`` carries the measured/estimated distinction.
    """
    cached = max(0, cached_prompt_tokens)
    prompt = max(0, prompt_tokens)
    return ProviderUsage(
        cached_input_tokens=min(cached, prompt),
        uncached_input_tokens=max(0, prompt - cached),
        output_tokens=max(0, completion_tokens),
        reasoning_tokens=max(0, reasoning_tokens),
        source=UsageSource.PROVIDER_REPORTED if reported else UsageSource.ESTIMATED,
    )


def reserve_turn(
    session_factory,
    *,
    billing_account_id: str,
    principal_user_id: str,
    profile_id: str,
    engine_id: str,
    estimated_usage: ProviderUsage,
    idempotency_key: str,
) -> ReservationOutcome:
    """Reserve a slot and a worst-case allowance, or refuse (a ceiling was hit).

    Opens its own session (same lifecycle as ``record_engine_call``): commits on
    success and refuses dispatch if governance or the commit fails. The caller
    passes a session factory, never a shared session, so a leak or a rollback
    here cannot poison the request path's own session.

    ``product_id`` is the canonical commerce product ("youtab"), not the legacy
    plans id.
    """
    db = None
    try:
        db = session_factory()
        outcome = reserve(
            db,
            billing_account_id=billing_account_id,
            tenant_id=billing_account_id,
            product_id=PRODUCT_ID,
            principal_user_id=principal_user_id,
            profile_id=profile_id,
            operation=Workload.CHAT.value,
            estimated_usage=estimated_usage,
            engine_id=engine_id,
            idempotency_key=idempotency_key,
        )
        if not outcome or not outcome.reservation_id:
            raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "Reservation missing")
        db.commit()
        return outcome
    except UsageRefused as refused:
        if db is not None:
            with contextlib.suppress(Exception):
                db.rollback()
        if refused.code == UsageRefusalCode.GOVERNANCE_UNAVAILABLE:
            log.error(
                "usage_gate outcome=reserve_refused code=%s",
                getattr(refused, "operational_code", refused.code.value),
            )
        raise
    except SQLAlchemyError as exc:
        if db is not None:
            with contextlib.suppress(Exception):
                db.rollback()
        log.error("usage_gate outcome=reserve_db_unavailable kind=%s", type(exc).__name__)
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "Usage reservation unavailable"
        ) from exc
    finally:
        if db is not None:
            with contextlib.suppress(Exception):
                db.close()


def settle_turn(
    session_factory,
    *,
    reservation_id: str,
    billing_account_id: str,
    engine_id: str,
    usage: ProviderUsage,
    on_settled: Callable | None = None,
) -> None:
    """Record what actually happened. Best-effort: a failed settle only logs.

    The engine-call telemetry ledger already captured the tokens regardless, so
    a settle failure degrades the commercial ledger, not the audit trail. Opens
    its own session and never lets a failure escape to the stream.
    """
    db = None
    try:
        db = session_factory()
        outcome = settle(
            db,
            reservation_id=reservation_id,
            billing_account_id=billing_account_id,
            usage=usage,
            engine_id=engine_id,
        )
        # A durable delivery is visible only with its original settlement.
        # A replay cannot supply a different presentation for a settled run.
        if on_settled is not None and not outcome.replayed:
            on_settled(db)
        db.commit()
    except Exception as exc:  # pragma: no cover - settle failure must not break the turn
        if db is not None:
            with contextlib.suppress(Exception):
                db.rollback()
        log.error(
            "usage_gate outcome=settle_failed reservation=%r err=%r",
            reservation_id,
            exc,
            exc_info=True,
        )
    finally:
        if db is not None:
            with contextlib.suppress(Exception):
                db.close()


def new_idempotency_key() -> str:
    """A fresh, bounded idempotency key for one turn."""
    return f"chat_{uuid4().hex}"


def active_context_tokens_for(session_factory, *, billing_account_id: str) -> int | None:
    """The tenant's entitled per-request active context, or ``None``.

    Owner mandate §7. ``EntitlementDocument.active_context_tokens`` has existed
    since the entitlement contract was written — declared, defaulted to 32,768 in
    every Free package, and documented there as "A CEILING, not a target: the
    Context Budgeter still sends the smallest context that answers the turn".
    No runtime path read it. Meanwhile a compiled ladder in
    :mod:`app.youtab_chat.context_budget` collapsed a short turn's context to
    4,096 tokens regardless of what the tenant was entitled to. This is the read
    that makes the declared entitlement the actual authority.

    ``None`` on any failure, and ``None`` means "no artificial ceiling — bound
    this turn by the engine's real capacity". Two reasons that is right rather
    than merely convenient:

    * This optional sizing hint does not authorize dispatch. The mandatory
      reservation independently checks the effective usage policy.
    * The remaining bound is the engine's ``context_window``, a physical
      property of the provider. Falling back to a physical limit is not the same
      as falling back to a compiled opinion, which is what the mandate forbids.

    Resolution is the same one :func:`reserve_turn` already performs on this
    path: :func:`app.usage.binding.resolve_authority` →
    ``resolve_effective_package``, which resolves every unverified, pending,
    failed, cancelled or missing payment state to **Free**. A tenant with no
    subscription therefore gets Free's allowance — never unlimited, and never a
    refusal.
    """
    db = None
    try:
        db = session_factory()
        authority = resolve_authority(
            db,
            billing_account_id=billing_account_id,
            product_id=PRODUCT_ID,
        )
        value = int(authority.entitlements.active_context_tokens)
        return value if value > 0 else None
    except (UsageRefused, SQLAlchemyError) as exc:
        log.warning(
            "usage_gate outcome=active_context_unresolved billing_account=%r err=%r",
            billing_account_id,
            type(exc).__name__,
        )
        return None
    finally:
        if db is not None:
            with contextlib.suppress(Exception):
                db.close()


__all__ = [
    "PRODUCT_ID",
    "active_context_tokens_for",
    "engine_id_for_identity",
    "estimate_turn_usage",
    "new_idempotency_key",
    "profile_id_for_engine",
    "raise_usage_problem",
    "reserve_turn",
    "settle_turn",
    "snapshot_to_provider_usage",
]
