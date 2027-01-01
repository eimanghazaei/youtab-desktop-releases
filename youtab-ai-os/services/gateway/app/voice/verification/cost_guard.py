"""Phase 5.G.1 — Three-layer SMS cost guardrail (shared across providers).

This module is the operator-locked **cost / fraud defence** for the
regional-SMS provider chain shipped in Phase 5.G. Per the design doc's
threat-model emphasis (operator-locked 2026-05-14), SMS cost / fraud
abuse is the larger real-world risk than provider downtime — so the
guard is treated as a first-class defence layer, not an afterthought
log line.

Three layers, in evaluation order:

  Layer 1 — Per-provider daily cap
     Each provider has an env-configurable cap on SMS sent per UTC day.
     When hit, the provider is locked out for the remainder of the day.
     Audit kind ``SMS_PROVIDER_COST_CAP_HIT`` (cap_kind='provider_daily')
     fires on the first hit per day per provider.

  Layer 2 — Per-tenant daily cap
     Each tenant has an env-configurable cap on TOTAL SMS sent per UTC
     day (across all providers). Once hit, every SMS channel is locked
     out for that tenant for the remainder of the day. Audit kind
     ``SMS_PROVIDER_COST_CAP_HIT`` (cap_kind='tenant_daily').

  Layer 3 — Route-layer rate-limit
     Already shipped in Phase 5.0 (``app.security.rate_limit``). Not
     re-implemented here; this module's role is to layer atop it.

Observation-only signals (logging-only in v1; auto-block deferred):

  * ``SMS_DESTINATION_PREFIX_FLAGGED`` — destination matches a known
    high-risk prefix (premium-rate / IRSF) from
    ``docs/ops/SMS_HIGH_RISK_PREFIXES.md``.
  * ``SMS_DESTINATION_VELOCITY_ANOMALY`` — a single tenant has shipped
    more than ``N`` SMS to the same destination prefix within ``W``
    seconds (default N=10, W=60).

Counters are in-process for v1 (matches the existing
``app.security.rate_limit`` pattern). Redis migration is tracked as a
Phase 8 follow-up — single-instance gateway today means in-process is
correct, and Phase 8 ratchets when horizontal scaling lands.

OWASP mapping (per design doc §6):
  * A03 Injection — destination strings normalised before counter
    keying; provider-specific URL params handled by the SDK layer.
  * A05 Security Misconfiguration — env-var defaults are conservative
    (low caps) so an unconfigured deployment fails closed, not open.
  * A09 Logging/Monitoring — every cap hit + every flagged prefix +
    every velocity anomaly emits an audit row with full payload.

Per the design doc §5 #7 invariant: this module never silently routes
to another SMS provider when a cap fires. It returns ``CapDecision``
with ``allowed=False`` and a structured ``reason`` so the router can
fail-close into WhatsApp / email per policy.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.admin.safety_controls import audit_kinds
from app.auth.audit import record as audit_record

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration — env vars + conservative defaults
# ---------------------------------------------------------------------------

#: Default per-provider daily cap when ``<PROVIDER>_DAILY_SEND_CAP`` is
#: unset. Conservative — operator must opt-in to higher caps. Dev gets
#: a low cap; production should set the env var explicitly. The class
#: docstring §"Layer 1" describes the layer this controls.
DEFAULT_PROVIDER_DAILY_CAP: int = 1000

#: Default per-tenant daily cap when ``SMS_TENANT_DAILY_CAP_DEFAULT`` is
#: unset. Also conservative. Operators tune this per environment.
DEFAULT_TENANT_DAILY_CAP: int = 100

#: Default velocity-anomaly threshold — N SMS to the same destination
#: prefix within W seconds from the same tenant fires the audit kind.
#: v1 is logging-only.
DEFAULT_VELOCITY_THRESHOLD: int = 10
DEFAULT_VELOCITY_WINDOW_SECONDS: int = 60

#: Env-var names — exposed for tests + smoke scripts.
TENANT_DAILY_CAP_ENV: str = "SMS_TENANT_DAILY_CAP_DEFAULT"
VELOCITY_THRESHOLD_ENV: str = "SMS_VELOCITY_THRESHOLD"
VELOCITY_WINDOW_ENV: str = "SMS_VELOCITY_WINDOW_SECONDS"
HIGH_RISK_PREFIXES_ENV: str = "SMS_HIGH_RISK_PREFIXES"


def _provider_cap_env_var(provider: str) -> str:
    """Build the env-var name for a provider's daily cap.

    Mapping is deterministic per design doc §7 env-var contract:
      sms_at      → AT_DAILY_SEND_CAP
      sms_vonage  → VONAGE_DAILY_SEND_CAP
      sms_aliyun  → ALIYUN_DAILY_SEND_CAP
      sms_infobip → INFOBIP_DAILY_SEND_CAP
    """
    suffix = provider.removeprefix("sms_").upper()
    return f"{suffix}_DAILY_SEND_CAP"


def get_provider_daily_cap(provider: str) -> int:
    """Read the per-provider daily cap from env, with conservative default."""
    raw = os.getenv(_provider_cap_env_var(provider), "")
    try:
        n = int(raw) if raw else DEFAULT_PROVIDER_DAILY_CAP
        return max(0, n)  # negative caps treated as 0 (block all)
    except ValueError:
        log.warning(
            "cost_guard: %s has non-integer value %r; using default %d",
            _provider_cap_env_var(provider),
            raw,
            DEFAULT_PROVIDER_DAILY_CAP,
        )
        return DEFAULT_PROVIDER_DAILY_CAP


def get_tenant_daily_cap() -> int:
    """Read the per-tenant daily cap from env, with conservative default."""
    raw = os.getenv(TENANT_DAILY_CAP_ENV, "")
    try:
        n = int(raw) if raw else DEFAULT_TENANT_DAILY_CAP
        return max(0, n)
    except ValueError:
        return DEFAULT_TENANT_DAILY_CAP


def get_velocity_threshold() -> int:
    raw = os.getenv(VELOCITY_THRESHOLD_ENV, "")
    try:
        return max(1, int(raw)) if raw else DEFAULT_VELOCITY_THRESHOLD
    except ValueError:
        return DEFAULT_VELOCITY_THRESHOLD


def get_velocity_window_seconds() -> int:
    raw = os.getenv(VELOCITY_WINDOW_ENV, "")
    try:
        return max(1, int(raw)) if raw else DEFAULT_VELOCITY_WINDOW_SECONDS
    except ValueError:
        return DEFAULT_VELOCITY_WINDOW_SECONDS


def get_high_risk_prefixes() -> dict[str, str]:
    """Parse the env-configured high-risk prefix list.

    Format: ``<prefix>:<reason>,<prefix>:<reason>,...``
    Example: ``88216:premium_irsf_known,98810:premium_test_prefix``

    The canonical operator-reviewed list lives in
    ``docs/ops/SMS_HIGH_RISK_PREFIXES.md``; the env var is the runtime
    enablement seam so the gateway can be reconfigured without a code
    deploy.
    """
    raw = os.getenv(HIGH_RISK_PREFIXES_ENV, "")
    if not raw:
        return {}
    out: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        prefix, reason = entry.split(":", 1)
        prefix = prefix.strip()
        reason = reason.strip() or "high_risk_prefix"
        if prefix.isdigit():
            out[prefix] = reason
    return out


# ---------------------------------------------------------------------------
# In-process counters — UTC-day-keyed
# ---------------------------------------------------------------------------

_lock = threading.Lock()

# {(utc_date_str, provider): int}
_provider_daily: dict[tuple[str, str], int] = defaultdict(int)
# {(utc_date_str, tenant_id): int}
_tenant_daily: dict[tuple[str, str], int] = defaultdict(int)
# {(tenant_id, prefix): deque[float (epoch_seconds)]} — rolling window for velocity
_velocity_log: dict[tuple[str, str], deque[float]] = defaultdict(deque)
# Set of (utc_date_str, provider) where we already audited the cap-hit.
_provider_cap_audited: set[tuple[str, str]] = set()
# Set of (utc_date_str, tenant_id) where we already audited the cap-hit.
_tenant_cap_audited: set[tuple[str, str]] = set()


def _utc_date_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _normalise_destination(destination: str) -> str:
    """Normalise an E.164 number to the digits-only form for counter keys.

    `+31612345678` → `31612345678`.
    """
    return destination.lstrip("+").strip()


def _destination_prefix(destination: str, length: int = 5) -> str:
    """Take the first ``length`` digits of the normalised destination —
    coarse-grained enough for IRSF-style prefix matching without
    over-fragmenting the counter cardinality."""
    n = _normalise_destination(destination)
    return n[:length] if len(n) >= length else n


# ---------------------------------------------------------------------------
# Public API — CapDecision + check_and_increment
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CapDecision:
    """Result of a cost-guard check. Mirrors the router's Candidate
    shape — the router treats ``allowed=False`` as "filter this
    provider for this request" and fails closed into WhatsApp/email
    per §5 #7."""

    allowed: bool
    reason: str  # 'ok' | 'provider_daily' | 'tenant_daily' | 'velocity_blocked'
    cap_kind: str | None = None  # for audit payload
    observed_count: int | None = None
    cap_limit: int | None = None


def check_and_increment(
    db: Session,
    *,
    provider: str,
    tenant_id: str,
    destination: str,
) -> CapDecision:
    """Run all three layers + the observation-only signals.

    On ``allowed=True``, the per-provider and per-tenant counters have
    been INCREMENTED. The caller can assume the send will proceed and
    counters reflect that.

    On ``allowed=False``, counters are NOT incremented. The audit row
    for the cap-hit is emitted (first-hit-per-day-per-{provider,tenant};
    subsequent hits within the same UTC day are silent to avoid log
    spam).

    Side effects beyond counters:
      * ``SMS_DESTINATION_PREFIX_FLAGGED`` audit if destination matches
        a high-risk prefix (logging-only; does NOT change allowed=).
      * ``SMS_DESTINATION_VELOCITY_ANOMALY`` audit if the velocity
        threshold is crossed (logging-only; does NOT change allowed=).

    Per design doc §5 #7: the caller fails-closed into WhatsApp / email
    when allowed=False. This module never selects a different SMS
    provider.

    Backend selection (ADR-0046): the daily spend caps are **money**, so with
    ``SHARED_ENFORCEMENT_BACKEND=database`` the two cap layers move to a shared
    PostgreSQL counter with a linearizable check-and-commit — N workers share one
    daily budget instead of N. The default keeps the in-process counters below,
    which are correct while the gateway runs a single worker.
    """
    from app.agents.shared_enforcement.counters import uses_shared_backend

    if uses_shared_backend():
        return _check_and_increment_shared(
            db, provider=provider, tenant_id=tenant_id, destination=destination
        )

    today = _utc_date_str()
    prefix = _destination_prefix(destination)
    now_epoch = datetime.now(timezone.utc).timestamp()

    provider_cap = get_provider_daily_cap(provider)
    tenant_cap = get_tenant_daily_cap()

    with _lock:
        # Layer 1 — per-provider daily cap.
        provider_key = (today, provider)
        observed_provider = _provider_daily[provider_key]
        if observed_provider >= provider_cap:
            already_audited = provider_key in _provider_cap_audited
            if not already_audited:
                _provider_cap_audited.add(provider_key)
            decision = CapDecision(
                allowed=False,
                reason="provider_daily",
                cap_kind="provider_daily",
                observed_count=observed_provider,
                cap_limit=provider_cap,
            )
            if not already_audited:
                _emit_cap_hit_audit(
                    db,
                    provider=provider,
                    tenant_id=tenant_id,
                    decision=decision,
                )
            return decision

        # Layer 2 — per-tenant daily cap.
        tenant_key = (today, tenant_id)
        observed_tenant = _tenant_daily[tenant_key]
        if observed_tenant >= tenant_cap:
            already_audited = tenant_key in _tenant_cap_audited
            if not already_audited:
                _tenant_cap_audited.add(tenant_key)
            decision = CapDecision(
                allowed=False,
                reason="tenant_daily",
                cap_kind="tenant_daily",
                observed_count=observed_tenant,
                cap_limit=tenant_cap,
            )
            if not already_audited:
                _emit_cap_hit_audit(
                    db,
                    provider="any",  # tenant cap is provider-agnostic
                    tenant_id=tenant_id,
                    decision=decision,
                )
            return decision

        # All caps clear — INCREMENT before releasing the lock so a
        # concurrent caller sees the updated count.
        _provider_daily[provider_key] = observed_provider + 1
        _tenant_daily[tenant_key] = observed_tenant + 1

        # Velocity log — append + prune.
        velocity_key = (tenant_id, prefix)
        window = _velocity_log[velocity_key]
        threshold = get_velocity_threshold()
        window_seconds = get_velocity_window_seconds()
        cutoff = now_epoch - window_seconds
        while window and window[0] < cutoff:
            window.popleft()
        window.append(now_epoch)
        velocity_count = len(window)

    # Outside the lock: emit observation-only audits if applicable.
    # These don't change `allowed=True` — they're signals for dashboards.
    _maybe_emit_prefix_flag(
        db,
        provider=provider,
        tenant_id=tenant_id,
        destination_prefix=prefix,
    )
    if velocity_count >= threshold:
        _emit_velocity_anomaly(
            db,
            tenant_id=tenant_id,
            destination_prefix=prefix,
            count_in_window=velocity_count,
            window_seconds=window_seconds,
        )

    return CapDecision(allowed=True, reason="ok")


# ---------------------------------------------------------------------------
# Shared durable spend caps (ADR-0046) — the money path under multiple workers
# ---------------------------------------------------------------------------

#: Enforcement domains for the two daily spend caps in the shared counter table.
#: The tenant cap keys on ``tenant_id``, so two tenants land on two rows and one
#: cannot spend the other's budget (ADR-0046 ND-09).
PROVIDER_DAILY_SCOPE = "voice_spend:provider_daily"
TENANT_DAILY_SCOPE = "voice_spend:tenant_daily"


class _CapExceeded(Exception):
    """Internal signal that a shared cap layer refused (rolls back the savepoint)."""

    def __init__(self, reason: str, observed: int, limit: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.observed = observed
        self.limit = limit


def _record_velocity(tenant_id: str, prefix: str, now_epoch: float) -> tuple[int, int, int]:
    """Update the in-process velocity deque; return (count, window_seconds, threshold).

    Velocity is a logging-only observation signal — it never gates money or the
    ``allowed`` decision — so it stays in-process even under the shared-durable
    backend. Only the daily spend *caps* are money and move to shared state.
    """
    threshold = get_velocity_threshold()
    window_seconds = get_velocity_window_seconds()
    with _lock:
        window = _velocity_log[(tenant_id, prefix)]
        cutoff = now_epoch - window_seconds
        while window and window[0] < cutoff:
            window.popleft()
        window.append(now_epoch)
        velocity_count = len(window)
    return velocity_count, window_seconds, threshold


def _check_and_increment_shared(
    db: Session,
    *,
    provider: str,
    tenant_id: str,
    destination: str,
) -> CapDecision:
    """Shared-durable equivalent of :func:`check_and_increment`.

    The provider and tenant caps are consumed inside one SAVEPOINT so the
    original both-or-neither semantics hold under concurrency: if the tenant cap
    refuses after the provider cap was taken, the savepoint rollback undoes the
    provider increment, so a refused send charges nothing. Each ``try_consume``
    is a linearizable conditional increment, so two workers spending against the
    same daily budget cannot both take the last unit.

    This is money, so on a database error the guard fails **closed** — it returns
    ``allowed=False`` (``reason="enforcement_unavailable"``) rather than falling
    back to a per-process counter that would double-spend, which is the exact
    hazard ADR-0046 names.
    """
    from app.agents.shared_enforcement.counters import try_consume

    today = _utc_date_str()
    prefix = _destination_prefix(destination)
    now_epoch = datetime.now(timezone.utc).timestamp()

    provider_cap = get_provider_daily_cap(provider)
    tenant_cap = get_tenant_daily_cap()

    try:
        with db.begin_nested():
            provider_result = try_consume(
                db,
                scope=PROVIDER_DAILY_SCOPE,
                resource_key=provider,
                window_key=today,
                limit=provider_cap,
                amount=1,
            )
            if not provider_result.granted:
                raise _CapExceeded("provider_daily", provider_result.current, provider_cap)
            tenant_result = try_consume(
                db,
                scope=TENANT_DAILY_SCOPE,
                resource_key=tenant_id,
                window_key=today,
                limit=tenant_cap,
                amount=1,
            )
            if not tenant_result.granted:
                raise _CapExceeded("tenant_daily", tenant_result.current, tenant_cap)
        db.commit()
    except _CapExceeded as exc:
        # The savepoint already rolled back on the exception, undoing any partial
        # increment; leave the session clean for the audit write below.
        db.rollback()
        audit_provider = provider if exc.reason == "provider_daily" else "any"
        audit_key = (today, provider) if exc.reason == "provider_daily" else (today, tenant_id)
        audited_set = (
            _provider_cap_audited if exc.reason == "provider_daily" else _tenant_cap_audited
        )
        decision = CapDecision(
            allowed=False,
            reason=exc.reason,
            cap_kind=exc.reason,
            observed_count=exc.observed,
            cap_limit=exc.limit,
        )
        with _lock:
            already_audited = audit_key in audited_set
            if not already_audited:
                audited_set.add(audit_key)
        if not already_audited:
            _emit_cap_hit_audit(db, provider=audit_provider, tenant_id=tenant_id, decision=decision)
        return decision
    except SQLAlchemyError:
        # Money fails CLOSED: never a per-process fallback that would double-spend.
        try:
            db.rollback()
        except SQLAlchemyError:
            pass
        log.exception("cost_guard: shared spend-cap enforcement unavailable; failing closed")
        return CapDecision(
            allowed=False,
            reason="enforcement_unavailable",
            cap_kind=None,
            observed_count=None,
            cap_limit=None,
        )

    # Both caps cleared and committed. Observation-only signals, exactly as the
    # in-process path emits them (logging-only; they never change allowed=True).
    _maybe_emit_prefix_flag(db, provider=provider, tenant_id=tenant_id, destination_prefix=prefix)
    velocity_count, window_seconds, threshold = _record_velocity(tenant_id, prefix, now_epoch)
    if velocity_count >= threshold:
        _emit_velocity_anomaly(
            db,
            tenant_id=tenant_id,
            destination_prefix=prefix,
            count_in_window=velocity_count,
            window_seconds=window_seconds,
        )

    return CapDecision(allowed=True, reason="ok")


# ---------------------------------------------------------------------------
# Audit helpers — pure side-effect functions, no return value
# ---------------------------------------------------------------------------


def _emit_cap_hit_audit(
    db: Session,
    *,
    provider: str,
    tenant_id: str,
    decision: CapDecision,
) -> None:
    """Emit ``SMS_PROVIDER_COST_CAP_HIT`` for the first cap hit per day
    per (provider, tenant). Subsequent hits within the same UTC day
    are silent to avoid log spam."""
    try:
        audit_record(
            db,
            kind=audit_kinds.SMS_PROVIDER_COST_CAP_HIT,
            org_id=tenant_id,
            payload={
                "provider": provider,
                "cap_kind": decision.cap_kind,
                "tenant_id": tenant_id,
                "observed_count": decision.observed_count,
                "cap_limit": decision.cap_limit,
            },
            commit=True,
        )
    except Exception:  # noqa: BLE001 — audit must never break the send path
        log.exception("cost_guard: failed to emit SMS_PROVIDER_COST_CAP_HIT")


def _maybe_emit_prefix_flag(
    db: Session,
    *,
    provider: str,
    tenant_id: str,
    destination_prefix: str,
) -> None:
    """If the destination prefix is in the high-risk list, emit a
    logging-only flag. v1 does NOT block the send — auto-block is
    deferred to 5.G.fraud per design doc §11.
    """
    flagged = get_high_risk_prefixes()
    if not flagged:
        return
    reason = None
    # Match against progressively shorter prefixes so e.g. '88216' in
    # the list catches destinations starting with '882160...'.
    for cand_len in (len(destination_prefix), 4, 3, 2):
        cand = destination_prefix[:cand_len]
        if cand in flagged:
            reason = flagged[cand]
            break
    if reason is None:
        return
    try:
        audit_record(
            db,
            kind=audit_kinds.SMS_DESTINATION_PREFIX_FLAGGED,
            org_id=tenant_id,
            payload={
                "provider": provider,
                "tenant_id": tenant_id,
                "destination_prefix": destination_prefix,
                "flagged_reason": reason,
            },
            commit=True,
        )
    except Exception:  # noqa: BLE001
        log.exception("cost_guard: failed to emit SMS_DESTINATION_PREFIX_FLAGGED")


def _emit_velocity_anomaly(
    db: Session,
    *,
    tenant_id: str,
    destination_prefix: str,
    count_in_window: int,
    window_seconds: int,
) -> None:
    """Emit ``SMS_DESTINATION_VELOCITY_ANOMALY`` — logging-only signal.
    Auto-block deferred to 5.G.fraud per design doc §11."""
    try:
        audit_record(
            db,
            kind=audit_kinds.SMS_DESTINATION_VELOCITY_ANOMALY,
            org_id=tenant_id,
            payload={
                "tenant_id": tenant_id,
                "destination_prefix": destination_prefix,
                "count_in_window": count_in_window,
                "window_seconds": window_seconds,
            },
            commit=True,
        )
    except Exception:  # noqa: BLE001
        log.exception("cost_guard: failed to emit SMS_DESTINATION_VELOCITY_ANOMALY")


# ---------------------------------------------------------------------------
# Test / introspection hooks
# ---------------------------------------------------------------------------


def _reset_for_tests() -> None:
    """Empty all counters. Test-only — never call from production code."""
    with _lock:
        _provider_daily.clear()
        _tenant_daily.clear()
        _velocity_log.clear()
        _provider_cap_audited.clear()
        _tenant_cap_audited.clear()


def get_observed_count(provider: str, tenant_id: str) -> dict[str, int]:
    """Return the current UTC-day observation snapshot. For diagnostic
    endpoints and tests."""
    today = _utc_date_str()
    with _lock:
        return {
            "provider": int(_provider_daily.get((today, provider), 0)),
            "tenant": int(_tenant_daily.get((today, tenant_id), 0)),
        }


__all__ = [
    "CapDecision",
    "check_and_increment",
    "get_provider_daily_cap",
    "get_tenant_daily_cap",
    "get_velocity_threshold",
    "get_velocity_window_seconds",
    "get_high_risk_prefixes",
    "get_observed_count",
    "DEFAULT_PROVIDER_DAILY_CAP",
    "DEFAULT_TENANT_DAILY_CAP",
    "DEFAULT_VELOCITY_THRESHOLD",
    "DEFAULT_VELOCITY_WINDOW_SECONDS",
    "TENANT_DAILY_CAP_ENV",
    "VELOCITY_THRESHOLD_ENV",
    "VELOCITY_WINDOW_ENV",
    "HIGH_RISK_PREFIXES_ENV",
]
