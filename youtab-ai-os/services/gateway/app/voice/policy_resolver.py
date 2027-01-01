"""Production consent-policy resolver (Phase 4.7).

Sits between :mod:`app.voice.preferences` and :func:`app.voice.service.place_call`:
given a tenant's saved preference and the destination phone number,
it returns the *effective* policy that the call placement must enforce
— possibly overriding the tenant's request to comply with destination
law or with the tenant's own production-safety toggle.

The resolver is a pure function (no I/O, no DB writes). Callers persist
the returned record on the ``voice_calls`` row and emit an audit event.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.voice.jurisdictions import (
    country_from_e164,
    regime_for_country,
    requires_two_party_consent,
)

ConsentMode = Literal["prompt", "bypass", "disabled"]
OverrideReason = Literal["two_party_jurisdiction", "production_safety_strict"]

# Phase 5.F.1 — distinct reason for the record_calls override (different
# semantic axis from consent_mode override). Audit emission at the caller
# uses this to surface which lock fired.
RecordOverrideReason = Literal["production_safety_strict"]


@dataclass(frozen=True, slots=True)
class EffectivePolicy:
    """The resolved policy snapshot for a single call placement.

    Phase 5.F.1 widens this with ``effective_record_calls_enabled`` +
    ``record_override_reason`` so the resolver can force recording-on
    for strict tenants regardless of their tenant-level toggle.
    """

    effective_consent_mode: ConsentMode
    destination_country: str | None
    jurisdiction_regime: str
    override_reason: OverrideReason | None
    # Phase 5.F.1 item 2 — record-on enforcement under strict mode.
    # When ``production_safety_strict=True``, this is always True
    # regardless of ``tenant_record_calls_enabled``; the caller is
    # responsible for emitting the audit row when
    # ``record_override_reason is not None``.
    effective_record_calls_enabled: bool = True
    record_override_reason: RecordOverrideReason | None = None


def resolve_effective_policy(
    *,
    tenant_consent_mode: ConsentMode,
    production_safety_strict: bool,
    to_number: str,
    jurisdiction_override: str | None = None,
    tenant_record_calls_enabled: bool = True,
) -> EffectivePolicy:
    """Return the effective consent policy after applying all overrides.

    Resolution rules:

    1. ``production_safety_strict`` + ``bypass`` -> coerce to ``prompt``.
       The override_reason distinguishes WHY:

       * ``two_party_jurisdiction`` when the destination required it
         (legal necessity).
       * ``production_safety_strict`` when the lock fired for a
         one-party country (operator policy).

    2. **Phase 5.F.1 item 2:** ``production_safety_strict`` also
       forces ``effective_record_calls_enabled=True`` regardless of
       the tenant's ``record_calls_enabled`` value. When the resolver
       overrides the tenant's input, ``record_override_reason`` is
       set to ``"production_safety_strict"`` so the caller can
       emit an ``auth_audit_log`` row with
       ``kind='safety_strict_enforcement_block'``.

    3. ``production_safety_strict`` is off -> tenant preference passes
       through. Jurisdiction is resolved and logged but not enforced.

    Dev tenants on ``bypass`` keep bypassing for any destination.
    Production tenants (lock on) get strict protections automatically.
    """
    country = (jurisdiction_override or country_from_e164(to_number) or "").upper() or None
    regime = regime_for_country(country)

    # Resolve consent_mode override (Phase 4.7 behaviour + Phase 5.F.1
    # jurisdiction-override widening).
    #
    # Coercion fires when:
    #   (a) the prod-safety lock is on AND tenant is on bypass — the
    #       original Phase 4.7 case; OR
    #   (b) the tenant explicitly set ``jurisdiction_override`` to a
    #       two-party country AND is on bypass — explicit operator
    #       acknowledgement of the stricter regime, which must bind
    #       even on dev tenants ("a tenant routing through a US VoIP
    #       number to a Dutch callee can set jurisdiction_override='NL'
    #       to ensure the strict regime applies").
    explicit_two_party = (
        jurisdiction_override is not None
        and requires_two_party_consent(country)
    )
    if (production_safety_strict or explicit_two_party) and tenant_consent_mode == "bypass":
        override: OverrideReason | None
        if requires_two_party_consent(country):
            override = "two_party_jurisdiction"
        else:
            override = "production_safety_strict"
        effective_consent_mode: ConsentMode = "prompt"
    else:
        override = None
        effective_consent_mode = tenant_consent_mode

    # Phase 5.F.1 item 2 — resolve record_calls override.
    if production_safety_strict and not tenant_record_calls_enabled:
        effective_record = True
        record_override: RecordOverrideReason | None = "production_safety_strict"
    else:
        effective_record = tenant_record_calls_enabled
        record_override = None

    return EffectivePolicy(
        effective_consent_mode=effective_consent_mode,
        destination_country=country,
        jurisdiction_regime=regime,
        override_reason=override,
        effective_record_calls_enabled=effective_record,
        record_override_reason=record_override,
    )
