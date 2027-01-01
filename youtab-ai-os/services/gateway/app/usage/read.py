"""Read-side usage aggregation for the account-usage endpoint.

Aggregates from two sources:

* the governance reservation table — provider cost (the monthly ceiling) and
  per-profile rolling request counts; and
* the chat engine-call telemetry — raw token totals.

The governance read fails OPEN: if the entitlement cannot be resolved (missing,
corrupt, or the governance tables are unavailable), the token totals are still
returned and the governed figures read zero. A metering outage must never blank
a user's usage page.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from app.commerce.canonical import PRODUCT_ID
from app.engine_registry.profiles import get_profile_catalogue
from app.entitlements.resolver import UsageGovernanceUnavailable, resolve_effective_package
from app.usage.contracts import Workload
from app.usage.windows import profile_requests_used, provider_cost_used, window_reset_at
from app.youtab_chat.orm import YoutabChatEngineCall
from sqlalchemy import func, select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

#: Token telemetry window — 30 rolling days, matching the monthly cost ceiling.
_TOKEN_WINDOW_SECONDS = 30 * 24 * 60 * 60


def _token_totals(db: Session, *, tenant_id: str, now: datetime, window_seconds: int) -> dict:
    stmt = select(
        func.coalesce(func.sum(YoutabChatEngineCall.prompt_tokens), 0),
        func.coalesce(func.sum(YoutabChatEngineCall.completion_tokens), 0),
        func.coalesce(func.sum(YoutabChatEngineCall.reasoning_tokens), 0),
        func.coalesce(func.sum(YoutabChatEngineCall.cached_prompt_tokens), 0),
        func.count(),
    ).where(
        YoutabChatEngineCall.tenant_id == tenant_id,
        YoutabChatEngineCall.created_at > now - timedelta(seconds=window_seconds),
    )
    prompt, completion, reasoning, cached, count = db.execute(stmt).one()
    prompt, completion, reasoning, cached = map(int, (prompt, completion, reasoning, cached))
    return {
        "input_tokens": prompt,
        "output_tokens": completion,
        "reasoning_tokens": reasoning,
        "cached_input_tokens": cached,
        "total_tokens": prompt + completion + reasoning,
        "request_count": int(count),
    }


def _profile_label(profile_id: str) -> str:
    try:
        return get_profile_catalogue().profile(profile_id).public_label
    except Exception:  # pragma: no cover - a missing label must not break the read
        return profile_id


def account_usage_summary(db: Session, *, tenant_id: str, now: datetime) -> dict:
    """The usage summary for one authenticated account.

    ``tenant_id`` is the authenticated org id (the billing account). It is never
    read from a request body, so a caller cannot query another account's usage.
    """
    tokens = _token_totals(db, tenant_id=tenant_id, now=now, window_seconds=_TOKEN_WINDOW_SECONDS)

    monthly = {
        "cost_used_micro_usd": 0,
        "cost_ceiling_micro_usd": 0,
        "usage_percent": 0,
        "window_seconds": _TOKEN_WINDOW_SECONDS,
    }
    daily_limits: list[dict] = []
    plan = "Free"
    upgrade_available = True

    try:
        package = resolve_effective_package(
            db, billing_account_id=tenant_id, product_id=PRODUCT_ID, now=now
        )
        document = package.entitlements
        plan = document.public_name
        upgrade_available = document.upgrade_available

        cost = document.provider_cost
        cost_used = provider_cost_used(
            db,
            billing_account_id=tenant_id,
            product_id=PRODUCT_ID,
            now=now,
            window_seconds=cost.window_seconds,
            workload=Workload.CHAT.value,
        )
        ceiling = cost.hard_ceiling_micro_usd
        # Integer arithmetic, never float: micro-EUR is a BIGINT and a float
        # percentage would lose precision on large ledger values. Rounded
        # half-up, then clamped.
        percent = (cost_used * 100 + ceiling // 2) // ceiling if ceiling else 0
        monthly = {
            "cost_used_micro_usd": cost_used,
            "cost_ceiling_micro_usd": ceiling,
            "usage_percent": max(0, min(100, percent)),
            "window_seconds": cost.window_seconds,
        }

        for profile_id, limits in document.profile_request_limits.items():
            for limit in limits:
                used = profile_requests_used(
                    db,
                    billing_account_id=tenant_id,
                    product_id=PRODUCT_ID,
                    profile_id=profile_id,
                    now=now,
                    window_seconds=limit.window_seconds,
                    workload=Workload.CHAT.value,
                )
                reset_at = window_reset_at(
                    db,
                    billing_account_id=tenant_id,
                    product_id=PRODUCT_ID,
                    profile_id=profile_id,
                    now=now,
                    window_seconds=limit.window_seconds,
                    workload=Workload.CHAT.value,
                )
                daily_limits.append(
                    {
                        "profile_id": profile_id,
                        "label": _profile_label(profile_id),
                        "used": used,
                        "limit": limit.max_requests,
                        "window_seconds": limit.window_seconds,
                        "reset_at": reset_at.isoformat() if reset_at else None,
                    }
                )
    except UsageGovernanceUnavailable as exc:
        log.error("usage_read outcome=governance_unavailable tenant=%r err=%r", tenant_id, exc)
    except Exception as exc:  # fail open: token totals already computed
        log.error("usage_read outcome=read_failed tenant=%r err=%r", tenant_id, exc, exc_info=True)

    return {
        "plan": plan,
        "upgrade_available": upgrade_available,
        "monthly": monthly,
        "tokens": tokens,
        "daily_limits": daily_limits,
    }


__all__ = ["account_usage_summary"]
