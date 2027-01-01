"""Jurisdiction → consent-regime lookup (Phase 4.7).

The two-party-consent legal landscape, condensed into a single
country-code → regime table. The platform consults this table at call
placement to decide whether the tenant's chosen ``consent_mode`` can
stand or must be coerced to ``prompt``.

Regimes
-------

``one_party``
    A single party (the caller) suffices to make the call lawful to
    record / transcribe. Bypass mode is legal here from a recording-
    consent standpoint. Examples: UK, India, most US federal contexts.

``two_party``
    All parties to the call must consent. Bypass mode is unsafe; the
    resolver forces ``prompt`` mode. Examples: all EU member states
    (incl. NL, DE, FR, IT, ES — GDPR + local wiretap statutes),
    California, Florida, Massachusetts, Maryland, etc.

``hybrid``
    A regime where law is split between civil (one-party fine) and
    criminal (two-party required), or where carve-outs apply to
    legitimate-interest business contexts under GDPR. For the MVP we
    treat hybrid identically to two-party — the resolver prompts.

Methodology
-----------
This list is hand-curated from the legal-research summary in
``docs/policies/CONSENT_REGIMES.md``. It is intentionally conservative:
where a jurisdiction is genuinely ambiguous, we default to the
stricter regime. The list is also explicitly NON-EXHAUSTIVE for US
states — US numbers cannot be cheaply mapped to state from area code
alone, so all ``+1`` numbers are flagged ``two_party`` until Phase
4.7.1 wires in an NPA-to-state map.

Operators in jurisdictions not on this list get ``UNKNOWN`` regime,
which the resolver also treats as ``two_party`` (safe default).

This is NOT legal advice. Operators MUST review with counsel before
relying on these defaults in production.
"""
from __future__ import annotations

from typing import Literal

Regime = Literal["one_party", "two_party", "hybrid", "unknown"]

# Hand-curated list. Keys are ISO 3166-1 alpha-2 country codes. Refer
# to docs/policies/CONSENT_REGIMES.md for the source citations.
_REGIME_BY_COUNTRY: dict[str, Regime] = {
    # ---- One-party-consent jurisdictions ----
    "GB": "one_party",  # UK
    "IE": "one_party",
    "CA": "one_party",  # Canada federal (per-province nuances → hybrid in practice)
    "AU": "one_party",
    "NZ": "one_party",
    "IN": "one_party",
    "ZA": "one_party",

    # ---- Two-party-consent jurisdictions ----
    # All EU member states. GDPR Article 6 + local wiretap statutes
    # require explicit consent from each party for recording / processing.
    "NL": "two_party",
    "DE": "two_party",
    "FR": "two_party",
    "IT": "two_party",
    "ES": "two_party",
    "BE": "two_party",
    "AT": "two_party",
    "PT": "two_party",
    "SE": "two_party",
    "DK": "two_party",
    "FI": "two_party",
    "NO": "two_party",
    "CH": "two_party",
    "PL": "two_party",
    "CZ": "two_party",
    "GR": "two_party",
    "HU": "two_party",
    "RO": "two_party",
    "BG": "two_party",
    "HR": "two_party",
    "SI": "two_party",
    "SK": "two_party",
    "EE": "two_party",
    "LV": "two_party",
    "LT": "two_party",
    "LU": "two_party",
    "MT": "two_party",
    "CY": "two_party",
    "IS": "two_party",
    # Other strict regimes
    "JP": "two_party",
    "KR": "two_party",
    "TW": "two_party",
    # The US is treated as two_party in the absence of state-level
    # lookup. California, Florida, Massachusetts, Maryland, Washington,
    # Illinois, Pennsylvania, Connecticut, New Hampshire, Montana, and
    # others all require two-party consent. Phase 4.7.1 will add NPA →
    # state resolution.
    "US": "two_party",
    # The Middle East and many of its neighbours apply two-party
    # consent under penal-code wiretap provisions.
    "AE": "two_party",
    "SA": "two_party",
    "IL": "two_party",
    "TR": "two_party",
    "EG": "two_party",
    "MA": "two_party",
    "IR": "two_party",
}


def regime_for_country(country_code: str | None) -> Regime:
    """Return the consent regime for a country code; ``unknown`` if not listed.

    The resolver treats ``unknown`` as ``two_party`` for safety.
    """
    if not country_code:
        return "unknown"
    return _REGIME_BY_COUNTRY.get(country_code.upper(), "unknown")


def requires_two_party_consent(country_code: str | None) -> bool:
    """Convenience: True when the regime is two_party / hybrid / unknown.

    Anything other than confirmed ``one_party`` is treated as
    requiring two-party consent. This is intentionally conservative —
    a false positive prompts a callee who legally didn't need to be
    asked; a false negative could violate wiretap law. We prefer the
    former.
    """
    return regime_for_country(country_code) != "one_party"


# --------------------------------------------------------------------------
# E.164 → country lookup
# --------------------------------------------------------------------------

# Country calling codes, longest-first so +1242 (Bahamas) matches before
# +1 (US/Canada NANP). Hand-curated for the countries we currently care
# about; the resolver returns ``None`` for unmapped prefixes, which the
# regime lookup then treats as ``unknown``.
_E164_PREFIX_TO_COUNTRY: list[tuple[str, str]] = [
    # 4-digit NANP exceptions (Caribbean) — must come before "+1"
    ("+1242", "BS"), ("+1246", "BB"), ("+1264", "AI"), ("+1268", "AG"),
    ("+1284", "VG"), ("+1340", "VI"), ("+1345", "KY"), ("+1441", "BM"),
    ("+1473", "GD"), ("+1649", "TC"), ("+1664", "MS"), ("+1670", "MP"),
    ("+1671", "GU"), ("+1684", "AS"), ("+1721", "SX"), ("+1758", "LC"),
    ("+1767", "DM"), ("+1784", "VC"), ("+1787", "PR"), ("+1809", "DO"),
    ("+1829", "DO"), ("+1849", "DO"), ("+1868", "TT"), ("+1869", "KN"),
    ("+1876", "JM"), ("+1939", "PR"),
    # Three-digit codes
    ("+998", "UZ"), ("+996", "KG"), ("+995", "GE"), ("+994", "AZ"),
    ("+993", "TM"), ("+992", "TJ"), ("+975", "BT"), ("+974", "QA"),
    ("+973", "BH"), ("+972", "IL"), ("+971", "AE"), ("+968", "OM"),
    ("+966", "SA"), ("+965", "KW"), ("+964", "IQ"), ("+963", "SY"),
    ("+962", "JO"), ("+961", "LB"), ("+960", "MV"), ("+886", "TW"),
    ("+880", "BD"), ("+856", "LA"), ("+855", "KH"), ("+853", "MO"),
    ("+852", "HK"), ("+850", "KP"), ("+685", "WS"), ("+682", "CK"),
    ("+679", "FJ"), ("+675", "PG"), ("+673", "BN"), ("+421", "SK"),
    ("+420", "CZ"), ("+386", "SI"), ("+385", "HR"), ("+382", "ME"),
    ("+381", "RS"), ("+380", "UA"), ("+377", "MC"), ("+375", "BY"),
    ("+374", "AM"), ("+373", "MD"), ("+372", "EE"), ("+371", "LV"),
    ("+370", "LT"), ("+359", "BG"), ("+358", "FI"), ("+357", "CY"),
    ("+356", "MT"), ("+354", "IS"), ("+353", "IE"), ("+352", "LU"),
    ("+351", "PT"), ("+350", "GI"), ("+299", "GL"), ("+298", "FO"),
    ("+297", "AW"), ("+291", "ER"), ("+290", "SH"), ("+268", "SZ"),
    ("+267", "BW"), ("+266", "LS"), ("+265", "MW"), ("+264", "NA"),
    ("+263", "ZW"), ("+262", "RE"), ("+261", "MG"), ("+260", "ZM"),
    ("+258", "MZ"), ("+257", "BI"), ("+256", "UG"), ("+255", "TZ"),
    ("+254", "KE"), ("+253", "DJ"), ("+252", "SO"), ("+251", "ET"),
    ("+250", "RW"), ("+249", "SD"), ("+248", "SC"), ("+247", "AC"),
    ("+246", "IO"), ("+245", "GW"), ("+244", "AO"), ("+243", "CD"),
    ("+242", "CG"), ("+241", "GA"), ("+240", "GQ"), ("+239", "ST"),
    ("+238", "CV"), ("+237", "CM"), ("+236", "CF"), ("+235", "TD"),
    ("+234", "NG"), ("+233", "GH"), ("+232", "SL"), ("+231", "LR"),
    ("+230", "MU"), ("+229", "BJ"), ("+228", "TG"), ("+227", "NE"),
    ("+226", "BF"), ("+225", "CI"), ("+224", "GN"), ("+223", "ML"),
    ("+222", "MR"), ("+221", "SN"), ("+220", "GM"), ("+218", "LY"),
    ("+216", "TN"), ("+213", "DZ"), ("+212", "MA"), ("+211", "SS"),
    # Two-digit codes
    ("+98", "IR"), ("+95", "MM"), ("+94", "LK"), ("+93", "AF"),
    ("+92", "PK"), ("+91", "IN"), ("+90", "TR"), ("+86", "CN"),
    ("+84", "VN"), ("+82", "KR"), ("+81", "JP"), ("+66", "TH"),
    ("+65", "SG"), ("+64", "NZ"), ("+63", "PH"), ("+62", "ID"),
    ("+61", "AU"), ("+60", "MY"), ("+58", "VE"), ("+57", "CO"),
    ("+56", "CL"), ("+55", "BR"), ("+54", "AR"), ("+53", "CU"),
    ("+52", "MX"), ("+51", "PE"), ("+49", "DE"), ("+48", "PL"),
    ("+47", "NO"), ("+46", "SE"), ("+45", "DK"), ("+44", "GB"),
    ("+43", "AT"), ("+41", "CH"), ("+40", "RO"), ("+39", "IT"),
    ("+36", "HU"), ("+34", "ES"), ("+33", "FR"), ("+32", "BE"),
    ("+31", "NL"), ("+30", "GR"), ("+27", "ZA"), ("+20", "EG"),
    # One-digit codes
    ("+7", "RU"),  # also KZ; NANP-region carriers don't use +7 itself
    ("+1", "US"),  # NANP — covers US + Canada; for the regime lookup both are listed above
]


def country_from_e164(to_number: str | None) -> str | None:
    """Parse an E.164 number and return the ISO 3166-1 alpha-2 country.

    Returns ``None`` for non-E.164 input (no leading ``+``) or for any
    prefix not in our table. Callers that need a regime should pass the
    result through :func:`regime_for_country` which handles ``None`` /
    unknown by returning the safe default.
    """
    if not to_number or not to_number.startswith("+"):
        return None
    # Sorted longest-prefix-first ensures +1242 wins over +1.
    for prefix, country in sorted(_E164_PREFIX_TO_COUNTRY, key=lambda p: -len(p[0])):
        if to_number.startswith(prefix):
            return country
    return None


# --------------------------------------------------------------------------
# Phase 5.F — admin safety controls
# --------------------------------------------------------------------------

def is_jurisdiction_override_allowed(country_code: str | None) -> bool:
    """Return True iff ``country_code`` is a key in :data:`_REGIME_BY_COUNTRY`.

    The Phase 5.F admin endpoint
    ``PATCH /v1/admin/tenants/{org_id}/safety-controls`` rejects any
    ``jurisdiction_override`` value that is not on this list. The intent
    is to prevent a confused-deputy attack where a super_admin sets
    ``jurisdiction_override='XX'`` (or a typo) and routes calls through
    a regime we have no carrier coverage for, causing silent failures.

    ``None`` is allowed (means "clear the override"). Empty string is not.
    """
    if country_code is None:
        return True
    if not isinstance(country_code, str) or not country_code.strip():
        return False
    return country_code.strip().upper() in _REGIME_BY_COUNTRY


def list_allowed_jurisdictions() -> list[dict[str, str]]:
    """Return the allow-list of valid jurisdiction-override values + regime.

    Used by ``GET /v1/admin/safety-controls/jurisdictions`` to drive the
    future admin-UI dropdown. Sorted by country code for determinism.
    """
    return [
        {"country_code": cc, "regime": _REGIME_BY_COUNTRY[cc]}
        for cc in sorted(_REGIME_BY_COUNTRY)
    ]
