"""Phase 5.F.1.4.b Step 0 — trusted-proxy / X-Forwarded-For parser.

This module determines the REAL client IP for a FastAPI request,
correctly walking the ``X-Forwarded-For`` chain only when the
immediate peer is in the trusted-proxies set.

**Critical security boundary** — this helper is the entry point of
the Phase 5.F.1.4.b IP allow-list check. A wrong parser is worse
than no parser:

* If we naively read ``X-Forwarded-For`` from any client, an external
  attacker can put ``X-Forwarded-For: <admin's allowed IP>`` in their
  request and bypass the allow-list completely.
* If we never read XFF, every request in production appears to come
  from nginx's container IP and the allow-list is meaningless.

Correctness rules (see Phase 5.F.1.4.b Appendix B):

1. Get ``request.client.host`` — the immediate peer.
2. If the immediate peer is NOT in ``TRUSTED_PROXIES_CIDR``, return
   ``request.client.host`` directly. We do not trust XFF from
   arbitrary external sources.
3. If the immediate peer IS trusted, parse ``X-Forwarded-For``:
   * Split by ``,``, strip whitespace, normalise IPv6 brackets/ports.
   * Walk RIGHT-TO-LEFT.
   * Return the FIRST entry that is NOT in ``TRUSTED_PROXIES_CIDR``
     (= the original external client, as recorded by the chain of
     trusted proxies).
   * If all entries are trusted (rare; chain is internal-only),
     return the leftmost entry as the original client's claim.
4. On any parse failure, fall back to ``request.client.host``.

Env config:
    TRUSTED_PROXIES_CIDR : str
        Comma-separated CIDR blocks treated as trusted proxies.
        Default: ``127.0.0.0/8,172.16.0.0/12,10.0.0.0/8,fd00::/8``
        (loopback + RFC1918 + IPv6 ULA — the typical container-network
        topology for a docker compose deployment behind nginx).

OWASP mapping:
    A07 (Identification & Authentication) — wrong client-IP attribution
        directly defeats the Phase 5.F.1.4.b IP allow-list, which is
        an A07 second-axis defence.
    A10 (SSRF) — this module READS request headers but never makes
        outbound calls; no SSRF surface introduced.
"""
from __future__ import annotations

import ipaddress
import logging
import os
from typing import Iterable

log = logging.getLogger(__name__)


TRUSTED_PROXIES_ENV: str = "TRUSTED_PROXIES_CIDR"
"""Env var name. Comma-separated CIDR blocks."""

_DEFAULT_TRUSTED_CIDRS: str = (
    "127.0.0.0/8,"  # IPv4 loopback
    "172.16.0.0/12,"  # RFC1918 private (typical docker bridge network)
    "10.0.0.0/8,"  # RFC1918 private (typical kubernetes / VPC)
    "fd00::/8"  # IPv6 unique-local
)

# Sentinel for "client IP could not be determined". Used by callers that
# enforce the IP allow-list — an unknown IP must be treated as "not in
# allow-list" rather than allowed.
UNKNOWN_CLIENT_IP: str = "unknown"


def _parse_trusted_cidrs(
    raw: str | None,
) -> tuple[list[ipaddress.IPv4Network], list[ipaddress.IPv6Network]]:
    """Parse ``TRUSTED_PROXIES_CIDR`` env into separated v4/v6 lists.

    Invalid entries are logged and skipped — fail-closed semantics:
    a malformed env results in an empty trusted set, which means we
    will refuse to read XFF from anyone. That is safer than crashing
    or accidentally trusting everyone.

    Returns ``([], [])`` for None / empty / all-invalid input.
    """
    value = (raw or "").strip()
    if not value:
        return ([], [])

    v4_nets: list[ipaddress.IPv4Network] = []
    v6_nets: list[ipaddress.IPv6Network] = []
    for raw_cidr in value.split(","):
        cidr = raw_cidr.strip()
        if not cidr:
            continue
        try:
            net = ipaddress.ip_network(cidr, strict=False)
        except (ValueError, TypeError) as exc:
            log.warning(
                "trusted_proxies: ignoring malformed CIDR %r in %s: %s",
                cidr, TRUSTED_PROXIES_ENV, exc,
            )
            continue
        if isinstance(net, ipaddress.IPv4Network):
            v4_nets.append(net)
        elif isinstance(net, ipaddress.IPv6Network):
            v6_nets.append(net)
    return (v4_nets, v6_nets)


def _load_trusted_cidrs_from_env() -> tuple[
    list[ipaddress.IPv4Network], list[ipaddress.IPv6Network]
]:
    """Read the env var (or fall back to the safe default)."""
    raw = os.environ.get(TRUSTED_PROXIES_ENV)
    if raw is None:
        raw = _DEFAULT_TRUSTED_CIDRS
    return _parse_trusted_cidrs(raw)


def _normalise_ip(candidate: str) -> str | None:
    """Normalise a single XFF entry to a plain IP address string.

    Handles:
    * surrounding whitespace
    * IPv6 with brackets, optionally with a port: ``[2001:db8::1]:8080``
    * IPv4 with a port: ``192.0.2.1:1234``
    * IPv4-mapped IPv6: ``::ffff:192.0.2.1`` (preserved; ``ipaddress``
      accepts this form)

    Returns the canonical IP string, or ``None`` if the entry cannot
    be parsed as an IP address.
    """
    s = (candidate or "").strip()
    if not s:
        return None

    # Bracketed IPv6 with optional port: [::1]:8080 → ::1
    if s.startswith("[") and "]" in s:
        s = s[1 : s.index("]")]

    # Plain IPv4 with port: 192.0.2.1:1234 → 192.0.2.1
    # Only strip a port if there's exactly ONE colon (not IPv6) and the
    # part after the colon is a numeric port.
    if s.count(":") == 1:
        host, _, port = s.partition(":")
        if port.isdigit() and 0 < int(port) < 65536:
            s = host

    try:
        ip = ipaddress.ip_address(s)
    except (ValueError, TypeError):
        return None
    # Preserve the dotted IPv4-mapped IPv6 shape ("::ffff:192.0.2.1")
    # rather than the hex form ("::ffff:c000:201") that ``str()`` emits.
    # The hex form is technically equivalent but logs and audit trails
    # compare string-equality against the dotted form everywhere else
    # (the XFF chain, the trusted-proxy CIDR registry, etc.).
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return f"::ffff:{ip.ipv4_mapped}"
    return str(ip)


def _ip_in_trusted(
    ip_str: str,
    v4_nets: Iterable[ipaddress.IPv4Network],
    v6_nets: Iterable[ipaddress.IPv6Network],
) -> bool:
    """Return True iff the IP is in any of the trusted CIDR ranges."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except (ValueError, TypeError):
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        return any(ip in net for net in v4_nets)
    if isinstance(ip, ipaddress.IPv6Address):
        return any(ip in net for net in v6_nets)
    return False


def parse_xff_chain(
    raw_xff: str | None,
    *,
    trusted_v4: Iterable[ipaddress.IPv4Network] | None = None,
    trusted_v6: Iterable[ipaddress.IPv6Network] | None = None,
) -> str | None:
    """Parse an ``X-Forwarded-For`` header value and return the
    leftmost untrusted IP (= the real external client).

    Algorithm (matches Phase 5.F.1.4.b Appendix B):

    1. Split by ``,``, strip whitespace, normalise each entry via
       ``_normalise_ip`` (handles brackets, ports).
    2. Walk RIGHT-TO-LEFT through the parsed chain.
    3. Return the first entry NOT in the trusted set — that is the
       original external client.
    4. If all entries are trusted, return the leftmost entry as the
       original client's claim.
    5. If the chain is empty or all entries fail to parse, return
       ``None``.

    The trusted sets default to the env-configured values when
    omitted. Callers that need test isolation pass explicit sets.
    """
    if raw_xff is None or not raw_xff.strip():
        return None

    if trusted_v4 is None or trusted_v6 is None:
        v4, v6 = _load_trusted_cidrs_from_env()
        trusted_v4 = v4 if trusted_v4 is None else trusted_v4
        trusted_v6 = v6 if trusted_v6 is None else trusted_v6

    parsed: list[str] = []
    for raw_entry in raw_xff.split(","):
        normalised = _normalise_ip(raw_entry)
        if normalised is not None:
            parsed.append(normalised)

    if not parsed:
        return None

    # Walk right-to-left. First non-trusted entry wins.
    for ip_str in reversed(parsed):
        if not _ip_in_trusted(ip_str, trusted_v4, trusted_v6):
            return ip_str

    # All entries trusted — return the leftmost as the client's claim.
    return parsed[0]


def get_client_ip(request) -> str:
    """Return the real external client IP for the given FastAPI request.

    See module docstring for the full algorithm. Returns the constant
    :data:`UNKNOWN_CLIENT_IP` when neither ``request.client`` nor
    ``X-Forwarded-For`` yield a parseable IP — callers MUST treat that
    sentinel as "not in any allow-list" rather than as a wildcard
    match.
    """
    if request is None or getattr(request, "client", None) is None:
        return UNKNOWN_CLIENT_IP

    immediate = getattr(request.client, "host", None)
    if not immediate:
        return UNKNOWN_CLIENT_IP

    trusted_v4, trusted_v6 = _load_trusted_cidrs_from_env()

    if not _ip_in_trusted(immediate, trusted_v4, trusted_v6):
        # Immediate peer is NOT trusted — refuse to read XFF.
        return immediate

    # Immediate peer is trusted. Look at XFF.
    headers = getattr(request, "headers", {}) or {}
    # FastAPI/Starlette headers are case-insensitive on .get().
    raw_xff = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")

    if not raw_xff:
        # Trusted peer but no XFF header — return the peer itself.
        # In practice this means the original client IS the trusted
        # proxy, which is unusual but legal.
        return immediate

    real = parse_xff_chain(
        raw_xff, trusted_v4=trusted_v4, trusted_v6=trusted_v6
    )
    if real is None:
        # XFF was malformed end-to-end — fall back to the immediate peer.
        return immediate
    return real


__all__ = [
    "TRUSTED_PROXIES_ENV",
    "UNKNOWN_CLIENT_IP",
    "get_client_ip",
    "parse_xff_chain",
]
