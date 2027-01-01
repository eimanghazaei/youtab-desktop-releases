"""Phase 5.C — Intelligent regional routing engine.

Given ``(country_code, recipient_kind, org_id)``, returns an ordered
list of ``(channel, provider)`` pairs to attempt for verification.
The verify service tries them in order; on failure it records a
health event and falls through to the next candidate.

Decision algorithm:

1. **Tenant override**: if a ``TenantChannelPreference`` row exists,
   ``channel_chain`` (if set) is honored verbatim — bypasses scoring.
   ``forbidden_channels`` / ``forbidden_providers`` filter the
   candidate set regardless.

2. **Country lookup**: query ``country_channel_capabilities`` for the
   country. If empty, fall back to the ``__DEFAULT__`` rows.

3. **Filter** unavailable candidates:
   - ``enabled = false``  → skip
   - Channel not registered in the in-process 5.A registry → skip
     (means the gateway wasn't built with that provider).
   - Channel's ``recipient_kind`` doesn't match the request kind → skip.
   - In provider cooldown (≥3 failures in the last 5 min) → skip.
   - Forbidden by tenant prefs → skip.

4. **Score** the survivors:

       score = 0.50 * provider_health_score
             + 0.30 * delivery_reliability
             + 0.15 * (1 / max(avg_latency_seconds, 0.5))
             + 0.05 * (1 / max(cost_micros_usd, 1))
             — 0.40 * carrier_filtering          (penalty)

   Ties broken by ``is_self_managed=True`` first (lock-in avoidance),
   then by lower ``cost_micros_usd``, then by ``provider`` name.

5. **Return** the sorted list.

Health feedback: callers invoke :func:`record_outcome` after each
attempt. The router writes a ``provider_health_events`` row and
applies an exponentially-weighted moving average to the matching
``country_channel_capabilities.provider_health_score``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

from sqlalchemy.orm import Session

from app.db.routing_models import (
    CountryChannelCapability,
    ProviderHealthEvent,
    TenantChannelPreference,
)
from app.voice.verification import (
    VerifyChannel,
    list_channels,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tuning knobs — env override later if needed.
# ---------------------------------------------------------------------------

COOLDOWN_FAILURE_THRESHOLD = 3       # failures within window → cooldown
COOLDOWN_WINDOW_MINUTES = 5
COOLDOWN_DURATION_MINUTES = 10
HEALTH_EMA_ALPHA = 0.20              # weight of newest signal in moving avg
DEFAULT_COUNTRY_TOKEN = "__DEFAULT__"

# Phase 5.F.1 item 5 — SMS-class channel names that strict tenants
# must avoid (SIM-swap risk in many markets). When the tenant is
# strict, the router filters these out of the candidate list before
# returning. Extensible via this constant — when new SMS providers
# ship (5.G), append their channel name here.
STRICT_SMS_DENY_LIST: frozenset[str] = frozenset({
    # Phase 5.A baseline (Twilio).
    "sms",
    "sms_twilio",
    # Phase 5.G.1 — Africa's Talking. Strict-mode deny applies to
    # ALL SMS providers per operator decision 2026-05-14 (D3).
    # 5.G.2/3/4 widen this further when their channels ship.
    "sms_at",
})


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Candidate:
    """One row in the router's recommendation list."""

    channel: VerifyChannel
    provider: str             # the concrete provider id in the matrix row
    country_code: str
    score: float
    capability_id: int        # CountryChannelCapability.id (for the loop)
    is_self_managed: bool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _recipient_kind_for(channel_name: str) -> str | None:
    """Look up the recipient kind via the in-process registry. None if
    the channel isn't registered (i.e. unavailable in this build)."""
    for ch in list_channels():
        if ch.name == channel_name:
            return getattr(ch, "recipient_kind", None)
    return None


def _live_channel(channel_name: str) -> VerifyChannel | None:
    for ch in list_channels():
        if ch.name == channel_name:
            return ch
    return None


def _in_cooldown(db: Session, *, provider: str, channel: str) -> bool:
    """3+ failures within COOLDOWN_WINDOW_MINUTES → cooldown."""
    cutoff = _now() - timedelta(minutes=COOLDOWN_WINDOW_MINUTES)
    failures = (
        db.query(ProviderHealthEvent)
        .filter(
            ProviderHealthEvent.provider == provider,
            ProviderHealthEvent.channel == channel,
            ProviderHealthEvent.kind.in_(
                ("failure", "timeout", "auth_error", "rate_limited")
            ),
            ProviderHealthEvent.occurred_at >= cutoff,
        )
        .count()
    )
    if failures < COOLDOWN_FAILURE_THRESHOLD:
        return False
    # Skip if we're still inside the cooldown window from the latest fail.
    latest = (
        db.query(ProviderHealthEvent.occurred_at)
        .filter(
            ProviderHealthEvent.provider == provider,
            ProviderHealthEvent.channel == channel,
            ProviderHealthEvent.kind.in_(
                ("failure", "timeout", "auth_error", "rate_limited")
            ),
        )
        .order_by(ProviderHealthEvent.occurred_at.desc())
        .first()
    )
    if latest is None:
        return False
    age = _now() - latest[0]
    return age < timedelta(minutes=COOLDOWN_DURATION_MINUTES)


def _score(cap: CountryChannelCapability) -> float:
    health = cap.provider_health_score or 0.0
    reliability = cap.delivery_reliability or 0.0
    latency = cap.avg_latency_seconds if cap.avg_latency_seconds and cap.avg_latency_seconds > 0 else 0.5
    cost = cap.cost_micros_usd if cap.cost_micros_usd and cap.cost_micros_usd > 0 else 1
    filtering = cap.carrier_filtering or 0.0
    return (
        0.50 * health
        + 0.30 * reliability
        + 0.15 * (1.0 / latency)
        + 0.05 * (1.0 / cost)
        - 0.40 * filtering
    )


def _tenant_pref(
    db: Session, *, org_id: str | None, country_code: str, recipient_kind: str
) -> TenantChannelPreference | None:
    if not org_id:
        return None
    return (
        db.query(TenantChannelPreference)
        .filter(
            TenantChannelPreference.org_id == org_id,
            TenantChannelPreference.country_code == country_code,
            TenantChannelPreference.recipient_kind == recipient_kind,
        )
        .first()
    )


# ---------------------------------------------------------------------------
# Phase 5.F.1 item 5 — strict-mode SMS filter (applied at the end of pick_chain)
# ---------------------------------------------------------------------------


def _filter_for_strict_mode(
    db: Session,
    *,
    org_id: str | None,
    candidates: list[Candidate],
) -> list[Candidate]:
    """If the tenant is strict, drop SMS-class candidates and emit an
    audit row recording the filtered set.

    Returns the (possibly empty) filtered list. Non-strict tenants
    receive the input list unchanged — no DB writes, no extra
    overhead beyond the single ``is_org_strict`` check.
    """
    if not org_id or not candidates:
        return candidates

    # Local import to avoid circular dependency at module load time.
    from app.admin.safety_controls.strict import is_org_strict
    if not is_org_strict(db, org_id):
        return candidates

    kept: list[Candidate] = []
    filtered_names: list[str] = []
    for cand in candidates:
        if cand.channel.name in STRICT_SMS_DENY_LIST:
            filtered_names.append(cand.channel.name)
            continue
        kept.append(cand)

    if filtered_names:
        from app.admin.safety_controls.audit_kinds import (
            SAFETY_STRICT_ENFORCEMENT_BLOCK,
        )
        from app.auth.audit import record as audit_record
        audit_record(
            db,
            org_id=org_id,
            kind=SAFETY_STRICT_ENFORCEMENT_BLOCK,
            payload={
                "site": "voice.verification.router.sms_filtered",
                "filtered_channels": filtered_names,
                "remaining_count": len(kept),
            },
            commit=True,
        )

    return kept


# ---------------------------------------------------------------------------
# Phase 5.G.1 — NL-only SMS filter (operator-locked 2026-05-14)
#
# SMS through ANY regional provider is restricted to NL (+31) recipients
# by default. Non-NL recipients route through WhatsApp (Phase 5.H, when
# shipped) or email (Phase 5.B) — never silently through SMS. This is a
# product/business decision, not a technical limitation; future
# reviewers must not 'helpfully' extend SMS routing to other regions
# without a new ROADMAP row.
#
# This filter operates BELOW the strict-mode filter (which has already
# deny-listed SMS for strict tenants), so we only see candidates that
# the strict filter let through.
#
# OWASP A05 — Security Misconfiguration: env-misconfigured channel
# cannot silently widen the routing posture; the filter enforces it.
# OWASP A09 — Logging/Monitoring: SMS_NO_ELIGIBLE_CHANNEL emits when
# the filter drops every SMS candidate.
# ---------------------------------------------------------------------------

_SMS_CHANNEL_NAMES: frozenset[str] = frozenset({
    # 5.A baseline + 5.G regional providers. Update in lockstep with
    # any new SMS channel registration.
    "sms", "sms_twilio", "sms_at",
})

NL_E164_PREFIX: str = "+31"


def _filter_for_nl_only_sms(
    db: 'Session',
    *,
    org_id: str | None,
    candidates: list['Candidate'],
    to_number: str | None = None,
) -> list['Candidate']:
    """Drop SMS-class candidates when ``to_number`` is non-NL.

    No-op when ``to_number`` is None (callers that pass None are
    address-kind-agnostic — e.g. email recipients — and shouldn't
    have SMS in the candidate set anyway). No-op when the destination
    starts with ``+31`` (NL traffic continues through SMS as normal).

    Per design doc §5 #7 fail-closed invariant: when all SMS
    candidates are dropped AND no other channel is available, the
    audit kind SMS_NO_ELIGIBLE_CHANNEL is emitted upstream by the
    route layer so dashboards can alert on volume.
    """
    if not candidates or not to_number:
        return candidates
    if to_number.startswith(NL_E164_PREFIX):
        return candidates  # NL traffic — SMS allowed.

    kept: list['Candidate'] = []
    filtered_names: list[str] = []
    for cand in candidates:
        if cand.channel.name in _SMS_CHANNEL_NAMES:
            filtered_names.append(cand.channel.name)
            continue
        kept.append(cand)

    if filtered_names and org_id:
        from app.admin.safety_controls.audit_kinds import (
            SMS_NO_ELIGIBLE_CHANNEL,
        )
        from app.auth.audit import record as audit_record
        try:
            audit_record(
                db,
                org_id=org_id,
                kind=SMS_NO_ELIGIBLE_CHANNEL,
                payload={
                    "tenant_id": org_id,
                    "destination_country": to_number[:3] if to_number else None,
                    "filter_reasons": ["nl_only_routing"],
                    "filtered_channels": filtered_names,
                    "fallback_chosen": (
                        kept[0].channel.name if kept else "none"
                    ),
                },
                commit=True,
            )
        except Exception:  # noqa: BLE001 — audit failure must not break routing
            pass

    return kept


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def pick_chain(
    db: Session,
    *,
    country_code: str,
    recipient_kind: str,
    org_id: str | None = None,
) -> list[Candidate]:
    """Return an ordered list of candidates to attempt, best first.

    Empty list means no usable channel — caller should surface a clear
    "no_channel_available" error to the user.
    """
    cc = (country_code or "").upper().strip() or DEFAULT_COUNTRY_TOKEN

    pref = _tenant_pref(db, org_id=org_id, country_code=cc, recipient_kind=recipient_kind)
    if pref is None and cc != DEFAULT_COUNTRY_TOKEN:
        # Also consult the wildcard preference row if present.
        pref = _tenant_pref(
            db, org_id=org_id, country_code=DEFAULT_COUNTRY_TOKEN,
            recipient_kind=recipient_kind,
        )
    forbidden_channels = set((pref.forbidden_channels or []) if pref else [])
    forbidden_providers = set((pref.forbidden_providers or []) if pref else [])

    # ------------------------------------------------------------------
    # 1. Honor an explicit tenant chain if present — short-circuit.
    # ------------------------------------------------------------------
    if pref and pref.channel_chain:
        out: list[Candidate] = []
        for ch_name in pref.channel_chain:
            if ch_name in forbidden_channels:
                continue
            live = _live_channel(ch_name)
            if live is None:
                continue
            if getattr(live, "recipient_kind", None) != recipient_kind:
                continue
            cap = (
                db.query(CountryChannelCapability)
                .filter(
                    CountryChannelCapability.country_code.in_((cc, DEFAULT_COUNTRY_TOKEN)),
                    CountryChannelCapability.channel == ch_name,
                    CountryChannelCapability.enabled.is_(True),
                )
                .order_by(CountryChannelCapability.country_code.desc())
                .first()
            )
            if cap is None or cap.provider in forbidden_providers:
                continue
            if _in_cooldown(db, provider=cap.provider, channel=ch_name):
                continue
            out.append(
                Candidate(
                    channel=live,
                    provider=cap.provider,
                    country_code=cap.country_code,
                    score=_score(cap),
                    capability_id=cap.id,
                    is_self_managed=bool(cap.is_self_managed),
                )
            )
        return _filter_for_strict_mode(db, org_id=org_id, candidates=out)

    # ------------------------------------------------------------------
    # 2. Country lookup + default fallback.
    # ------------------------------------------------------------------
    caps: Iterable[CountryChannelCapability] = (
        db.query(CountryChannelCapability)
        .filter(
            CountryChannelCapability.country_code.in_((cc, DEFAULT_COUNTRY_TOKEN)),
            CountryChannelCapability.enabled.is_(True),
        )
        .all()
    )
    # Prefer country-specific rows over __DEFAULT__ when both exist for
    # the same channel+provider.
    by_channel_provider: dict[tuple[str, str], CountryChannelCapability] = {}
    for cap in caps:
        key = (cap.channel, cap.provider)
        existing = by_channel_provider.get(key)
        if existing is None or (
            existing.country_code == DEFAULT_COUNTRY_TOKEN
            and cap.country_code != DEFAULT_COUNTRY_TOKEN
        ):
            by_channel_provider[key] = cap

    # ------------------------------------------------------------------
    # 3. Filter unavailable / forbidden / cooldown / kind-mismatched.
    # ------------------------------------------------------------------
    candidates: list[Candidate] = []
    for (chan_name, provider), cap in by_channel_provider.items():
        if chan_name in forbidden_channels:
            continue
        if provider in forbidden_providers:
            continue
        live = _live_channel(chan_name)
        if live is None:
            continue
        if getattr(live, "recipient_kind", None) != recipient_kind:
            continue
        if _in_cooldown(db, provider=provider, channel=chan_name):
            continue
        candidates.append(
            Candidate(
                channel=live,
                provider=provider,
                country_code=cap.country_code,
                score=_score(cap),
                capability_id=cap.id,
                is_self_managed=bool(cap.is_self_managed),
            )
        )

    # ------------------------------------------------------------------
    # 4. Sort: score desc; self-managed first at equal score; cheaper
    #    cost as last tiebreak.
    # ------------------------------------------------------------------
    candidates.sort(
        key=lambda c: (
            -c.score,
            0 if c.is_self_managed else 1,
            c.channel.name,
        )
    )
    # Phase 5.F.1 item 5 — drop SMS-class for strict tenants.
    return _filter_for_strict_mode(db, org_id=org_id, candidates=candidates)


# ---------------------------------------------------------------------------
# Health feedback — called by services after each attempt.
# ---------------------------------------------------------------------------


def record_outcome(
    db: Session,
    *,
    provider: str,
    channel: str,
    country_code: str | None,
    kind: str,
    latency_ms: int | None = None,
    error_code: str | None = None,
    org_id: str | None = None,
) -> None:
    """Append a ``provider_health_events`` row and EMA-update health.

    Best-effort; never raises. Safe to call from inside the verify
    service's exception handlers without poisoning the user response.
    """
    try:
        db.add(
            ProviderHealthEvent(
                provider=provider,
                channel=channel,
                country_code=(country_code or None),
                kind=kind,
                latency_ms=latency_ms,
                error_code=error_code,
                org_id=org_id,
            )
        )
        db.flush()

        # EMA update on the matching capability row (country-specific first,
        # then default).
        cc = (country_code or DEFAULT_COUNTRY_TOKEN).upper().strip() or DEFAULT_COUNTRY_TOKEN
        cap = (
            db.query(CountryChannelCapability)
            .filter(
                CountryChannelCapability.country_code.in_((cc, DEFAULT_COUNTRY_TOKEN)),
                CountryChannelCapability.channel == channel,
                CountryChannelCapability.provider == provider,
            )
            .order_by(CountryChannelCapability.country_code.desc())
            .first()
        )
        if cap is not None:
            signal = 1.0 if kind == "success" else 0.0
            cap.provider_health_score = (
                (1.0 - HEALTH_EMA_ALPHA) * (cap.provider_health_score or 0.5)
                + HEALTH_EMA_ALPHA * signal
            )
        db.commit()
    except Exception as exc:  # noqa: BLE001 — feedback must not break ops
        log.warning(
            "routing.record_outcome failed provider=%s channel=%s kind=%s: %s",
            provider, channel, kind, exc,
        )
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass


__all__ = [
    "Candidate",
    "pick_chain",
    "record_outcome",
    "DEFAULT_COUNTRY_TOKEN",
    "COOLDOWN_FAILURE_THRESHOLD",
    "COOLDOWN_WINDOW_MINUTES",
    "COOLDOWN_DURATION_MINUTES",
    "HEALTH_EMA_ALPHA",
]
