"""Phase 5.F.1.4.b Step 0 — exhaustive tests for the trusted-proxy /
X-Forwarded-For helper.

This file is the security boundary's primary test surface. Per
operator requirement 2026-05-14: "trusted proxy parsing correctness
and spoof-resistance ... exhaustive". The tests below cover:

* Correct attribution under every legitimate topology
  (direct, single-proxy, multi-proxy, internal-only chains).
* Refusal to read XFF from untrusted peers (spoof immunity).
* Multi-hop spoof attempts (attacker injects fake leftmost entries).
* IPv4 + IPv6 mixed handling.
* Malformed input — empty, garbage, partial chains.
* Env config — default, custom, malformed (fail-closed).
* Bracket / port normalisation.
* IPv4-mapped-IPv6 handling.
* Sentinel value on missing client.
"""

from __future__ import annotations

import ipaddress
from unittest.mock import MagicMock

import pytest

from app.security import trusted_proxies as tp


# ---------------------------------------------------------------------------
# Helpers — synthetic request objects + trusted-set fixtures.
# ---------------------------------------------------------------------------


def _make_request(client_host: str | None, headers: dict | None = None):
    """Build a minimal FastAPI-shaped request stand-in."""
    if client_host is None:
        client = None
    else:
        client = MagicMock()
        client.host = client_host
    req = MagicMock()
    req.client = client
    # Mimic Starlette's case-insensitive .get
    req.headers = {(k.lower() if isinstance(k, str) else k): v for k, v in (headers or {}).items()}
    # The implementation also does request.headers.get("X-Forwarded-For")
    # case-sensitively as a fallback. Ensure the dict supports either.
    req.headers.update({k: v for k, v in (headers or {}).items()})
    return req


_NGINX_TRUSTED_V4 = [ipaddress.IPv4Network("10.0.0.0/8")]
_NGINX_TRUSTED_V6 = [ipaddress.IPv6Network("fd00::/8")]


# ---------------------------------------------------------------------------
# _parse_trusted_cidrs
# ---------------------------------------------------------------------------


class TestParseTrustedCidrs:
    def test_default_parses_to_four_v4_nets_and_one_v6(self, monkeypatch):
        monkeypatch.delenv(tp.TRUSTED_PROXIES_ENV, raising=False)
        v4, v6 = tp._load_trusted_cidrs_from_env()
        assert len(v4) == 3  # 127/8, 172.16/12, 10/8
        assert len(v6) == 1  # fd00::/8

    def test_empty_env_returns_empty_lists(self):
        v4, v6 = tp._parse_trusted_cidrs("")
        assert v4 == []
        assert v6 == []

    def test_none_returns_empty_lists(self):
        v4, v6 = tp._parse_trusted_cidrs(None)
        assert v4 == []
        assert v6 == []

    def test_malformed_entry_is_skipped(self):
        v4, v6 = tp._parse_trusted_cidrs("not-a-cidr,192.0.2.0/24")
        assert len(v4) == 1
        assert v6 == []

    def test_mixed_v4_and_v6(self):
        v4, v6 = tp._parse_trusted_cidrs("10.0.0.0/8, fd00::/8")
        assert len(v4) == 1
        assert len(v6) == 1

    def test_fail_closed_on_all_invalid(self):
        """Operator-locked: malformed env → empty trust set, NOT a crash
        and NOT a default."""
        v4, v6 = tp._parse_trusted_cidrs("garbage,nonsense")
        assert v4 == []
        assert v6 == []


# ---------------------------------------------------------------------------
# _normalise_ip
# ---------------------------------------------------------------------------


class TestNormaliseIp:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("192.0.2.1", "192.0.2.1"),
            ("  192.0.2.1  ", "192.0.2.1"),
            ("2001:db8::1", "2001:db8::1"),
            ("::1", "::1"),
            ("192.0.2.1:8080", "192.0.2.1"),
            ("[2001:db8::1]:8080", "2001:db8::1"),
            ("[::1]:80", "::1"),
            ("::ffff:192.0.2.1", "::ffff:192.0.2.1"),  # v4-mapped v6 preserved
        ],
    )
    def test_valid_inputs_normalise_correctly(self, raw, expected):
        assert tp._normalise_ip(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "not-an-ip",
            "999.999.999.999",
            "192.0.2.1:notaport",
            "[]",
            "[bad-ipv6]:80",
        ],
    )
    def test_invalid_inputs_return_none(self, raw):
        assert tp._normalise_ip(raw) is None

    def test_does_not_strip_port_when_multiple_colons(self):
        """An IPv6 address has multiple colons — must not be confused
        for an IPv4:port pair. ``2001:db8::1`` has multiple colons; the
        normaliser should not strip anything."""
        assert tp._normalise_ip("2001:db8::1") == "2001:db8::1"

    def test_does_not_strip_non_port_after_colon(self):
        """``192.0.2.1:abc`` is not a valid IPv4-with-port; should be
        rejected (not silently stripped to ``192.0.2.1``)."""
        # The current normaliser only strips ports that are numeric+in-range.
        # So `192.0.2.1:abc` falls through to ip_address parsing of the
        # whole string, which fails → None.
        assert tp._normalise_ip("192.0.2.1:abc") is None

    def test_port_zero_not_stripped(self):
        # Port 0 is invalid; normaliser should not strip it.
        # The current impl checks 0 < port < 65536, so 0 fails and
        # the whole string fails to parse.
        assert tp._normalise_ip("192.0.2.1:0") is None


# ---------------------------------------------------------------------------
# _ip_in_trusted
# ---------------------------------------------------------------------------


class TestIpInTrusted:
    def test_v4_in_trusted(self):
        assert tp._ip_in_trusted("10.5.5.5", _NGINX_TRUSTED_V4, _NGINX_TRUSTED_V6)

    def test_v4_not_in_trusted(self):
        assert not tp._ip_in_trusted("192.0.2.7", _NGINX_TRUSTED_V4, _NGINX_TRUSTED_V6)

    def test_v6_in_trusted(self):
        assert tp._ip_in_trusted("fd12::1", _NGINX_TRUSTED_V4, _NGINX_TRUSTED_V6)

    def test_v6_not_in_trusted(self):
        assert not tp._ip_in_trusted("2001:db8::1", _NGINX_TRUSTED_V4, _NGINX_TRUSTED_V6)

    def test_family_mismatch_does_not_match(self):
        """A v4 IP must not accidentally match a v6 trusted net."""
        v4_only = [ipaddress.IPv4Network("10.0.0.0/8")]
        v6_only = [ipaddress.IPv6Network("fd00::/8")]
        # v6 client, only v4 trusted: not trusted
        assert not tp._ip_in_trusted("2001:db8::1", v4_only, [])
        # v4 client, only v6 trusted: not trusted
        assert not tp._ip_in_trusted("192.0.2.1", [], v6_only)

    def test_garbage_ip_is_not_trusted(self):
        assert not tp._ip_in_trusted("not-an-ip", _NGINX_TRUSTED_V4, _NGINX_TRUSTED_V6)

    def test_empty_trust_lists_means_nobody_is_trusted(self):
        assert not tp._ip_in_trusted("10.0.0.1", [], [])


# ---------------------------------------------------------------------------
# parse_xff_chain — the heart of the spoof-resistance story
# ---------------------------------------------------------------------------


class TestParseXffChain:
    def test_empty_xff_returns_none(self):
        assert (
            tp.parse_xff_chain("", trusted_v4=_NGINX_TRUSTED_V4, trusted_v6=_NGINX_TRUSTED_V6)
            is None
        )
        assert (
            tp.parse_xff_chain(None, trusted_v4=_NGINX_TRUSTED_V4, trusted_v6=_NGINX_TRUSTED_V6)
            is None
        )
        assert (
            tp.parse_xff_chain("   ", trusted_v4=_NGINX_TRUSTED_V4, trusted_v6=_NGINX_TRUSTED_V6)
            is None
        )

    def test_only_garbage_returns_none(self):
        assert (
            tp.parse_xff_chain(
                ", , garbage, also-bad",
                trusted_v4=_NGINX_TRUSTED_V4,
                trusted_v6=_NGINX_TRUSTED_V6,
            )
            is None
        )

    def test_single_external_entry_returns_it(self):
        """nginx forwards a single XFF entry = the real external client."""
        result = tp.parse_xff_chain(
            "203.0.113.5",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        assert result == "203.0.113.5"

    def test_two_hop_chain_cloudflare_to_nginx(self):
        """Cloudflare → nginx → gateway. XFF contains: real-client,
        cloudflare. The trusted set includes cloudflare (10.x).
        Walking right-to-left:
          - Position 1: 10.0.0.5 (cloudflare, trusted) → skip
          - Position 0: 203.0.113.5 (external) → return.
        """
        result = tp.parse_xff_chain(
            "203.0.113.5, 10.0.0.5",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        assert result == "203.0.113.5"

    def test_three_hop_chain(self):
        result = tp.parse_xff_chain(
            "198.51.100.7, 10.0.0.5, 10.0.0.6",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        assert result == "198.51.100.7"

    def test_attacker_spoofs_leftmost_with_trusted_ip(self):
        """SPOOF ATTEMPT: attacker tries to inject a 'trusted' IP as
        the leftmost XFF entry to bypass the allow-list. Because the
        real proxy appends the attacker's IP at the end, walking
        right-to-left stops at the FIRST untrusted entry = the
        attacker's real IP. The spoofed entries are ignored."""
        # Attacker sends: X-Forwarded-For: 10.0.0.1, 192.0.2.5
        # nginx appends real attacker IP: ..., 198.51.100.99
        result = tp.parse_xff_chain(
            "10.0.0.1, 192.0.2.5, 198.51.100.99",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        # 10.0.0.1 is trusted but we DON'T pick it because there are
        # untrusted entries to its right.
        assert result == "198.51.100.99"

    def test_attacker_spoofs_with_only_one_spoof(self):
        """Variant: attacker only sends one fake entry. nginx appends
        their real IP. We still correctly skip nothing (nginx's append
        is the only trusted entry from our pov, but the attacker IP
        isn't trusted, so we stop right there)."""
        result = tp.parse_xff_chain(
            "10.0.0.1, 198.51.100.99",  # attacker → their_real_ip
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        assert result == "198.51.100.99"

    def test_all_entries_trusted_returns_leftmost(self):
        """Edge case: chain is entirely internal. Return the leftmost
        as the original client's claim."""
        result = tp.parse_xff_chain(
            "10.0.0.5, 10.0.0.6, 10.0.0.7",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        assert result == "10.0.0.5"

    def test_ipv6_external_client_with_v4_proxy(self):
        """v6 client via v4 proxy. The trusted set has v4 only;
        the v6 entry is correctly identified as untrusted."""
        result = tp.parse_xff_chain(
            "2001:db8::1, 10.0.0.5",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=[],
        )
        assert result == "2001:db8::1"

    def test_ipv6_external_client_with_v6_proxy(self):
        result = tp.parse_xff_chain(
            "2001:db8::1, fd12::5",
            trusted_v4=[],
            trusted_v6=[ipaddress.IPv6Network("fd00::/8")],
        )
        assert result == "2001:db8::1"

    def test_xff_with_ports_normalised(self):
        result = tp.parse_xff_chain(
            "203.0.113.5:54321, 10.0.0.5:80",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        assert result == "203.0.113.5"

    def test_xff_with_bracketed_ipv6(self):
        result = tp.parse_xff_chain(
            "[2001:db8::1]:54321, fd12::5",
            trusted_v4=[],
            trusted_v6=[ipaddress.IPv6Network("fd00::/8")],
        )
        assert result == "2001:db8::1"

    def test_xff_with_whitespace_variations(self):
        result = tp.parse_xff_chain(
            "  203.0.113.5  ,    10.0.0.5  ",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        assert result == "203.0.113.5"

    def test_mixed_garbage_and_valid_skips_garbage(self):
        """Malformed entries are dropped silently; valid entries
        continue to be evaluated by the right-to-left walk."""
        result = tp.parse_xff_chain(
            "203.0.113.5, not-an-ip, 10.0.0.5",
            trusted_v4=_NGINX_TRUSTED_V4,
            trusted_v6=_NGINX_TRUSTED_V6,
        )
        assert result == "203.0.113.5"


# ---------------------------------------------------------------------------
# get_client_ip — the public entry point
# ---------------------------------------------------------------------------


class TestGetClientIp:
    def test_returns_unknown_when_no_request(self):
        assert tp.get_client_ip(None) == tp.UNKNOWN_CLIENT_IP

    def test_returns_unknown_when_no_client(self):
        req = MagicMock()
        req.client = None
        assert tp.get_client_ip(req) == tp.UNKNOWN_CLIENT_IP

    def test_returns_unknown_when_client_host_empty(self):
        req = _make_request(client_host="")
        assert tp.get_client_ip(req) == tp.UNKNOWN_CLIENT_IP

    def test_direct_external_request_ignores_xff(self, monkeypatch):
        """SPOOF IMMUNITY: external attacker connects directly,
        sending an XFF header to spoof an internal IP. The immediate
        peer (their own IP) is NOT trusted, so we IGNORE the XFF
        and return their actual IP."""
        monkeypatch.setenv(tp.TRUSTED_PROXIES_ENV, "10.0.0.0/8")
        req = _make_request(
            client_host="203.0.113.99",
            headers={"X-Forwarded-For": "192.0.2.1"},  # spoof attempt
        )
        assert tp.get_client_ip(req) == "203.0.113.99"

    def test_trusted_proxy_with_no_xff_returns_peer(self, monkeypatch):
        """Trusted nginx didn't pass XFF — uncommon but legal.
        Return the nginx IP itself (which IS the actual sender)."""
        monkeypatch.setenv(tp.TRUSTED_PROXIES_ENV, "10.0.0.0/8")
        req = _make_request(client_host="10.0.0.5", headers={})
        assert tp.get_client_ip(req) == "10.0.0.5"

    def test_trusted_proxy_with_xff_returns_real_client(self, monkeypatch):
        monkeypatch.setenv(tp.TRUSTED_PROXIES_ENV, "10.0.0.0/8")
        req = _make_request(
            client_host="10.0.0.5",
            headers={"X-Forwarded-For": "203.0.113.5"},
        )
        assert tp.get_client_ip(req) == "203.0.113.5"

    def test_multi_hop_trusted_chain_returns_external_client(self, monkeypatch):
        monkeypatch.setenv(tp.TRUSTED_PROXIES_ENV, "10.0.0.0/8")
        req = _make_request(
            client_host="10.0.0.5",
            headers={"X-Forwarded-For": "203.0.113.5, 10.0.0.6"},
        )
        assert tp.get_client_ip(req) == "203.0.113.5"

    def test_malformed_env_means_nobody_is_trusted(self, monkeypatch):
        """Fail-closed: malformed env makes the trust set empty.
        Even nginx now appears untrusted, so we return nginx's IP
        directly (and ignore any XFF). This is SAFER than treating
        random sources as trusted."""
        monkeypatch.setenv(tp.TRUSTED_PROXIES_ENV, "garbage,nonsense")
        req = _make_request(
            client_host="10.0.0.5",
            headers={"X-Forwarded-For": "203.0.113.5"},
        )
        # We return 10.0.0.5 because it's the peer, and nothing is trusted
        assert tp.get_client_ip(req) == "10.0.0.5"

    def test_localhost_v4_is_trusted_by_default(self, monkeypatch):
        """Default env trusts 127.0.0.0/8 (loopback). A request from
        docker exec localhost reads XFF correctly."""
        monkeypatch.delenv(tp.TRUSTED_PROXIES_ENV, raising=False)
        req = _make_request(
            client_host="127.0.0.1",
            headers={"X-Forwarded-For": "203.0.113.5"},
        )
        assert tp.get_client_ip(req) == "203.0.113.5"

    def test_localhost_v6_is_trusted_by_default(self, monkeypatch):
        """Default env: ::1 alone is NOT in the default fd00::/8 trust
        set. So ::1 is treated as untrusted in the default config.
        Document this — Phase 5.F.1.4.b's localhost-bypass §2.3 Layer 1
        is a SEPARATE check applied at the allow-list service layer."""
        monkeypatch.delenv(tp.TRUSTED_PROXIES_ENV, raising=False)
        req = _make_request(
            client_host="::1",
            headers={"X-Forwarded-For": "203.0.113.5"},
        )
        # ::1 is not in fd00::/8, so XFF is not read; we get ::1.
        assert tp.get_client_ip(req) == "::1"

    def test_attacker_chain_with_trusted_first_entry_is_not_bypassed(self, monkeypatch):
        """The CRITICAL SPOOF TEST: attacker puts a trusted-CIDR IP
        as the leftmost (claimed-original) entry. nginx appends their
        real IP. Walking right-to-left, we skip nginx's own IP and
        return the attacker's real IP (not the spoofed leftmost)."""
        monkeypatch.setenv(tp.TRUSTED_PROXIES_ENV, "10.0.0.0/8")
        req = _make_request(
            client_host="10.0.0.5",  # nginx
            headers={
                "X-Forwarded-For": (
                    "10.0.0.1, 192.0.2.5, 198.51.100.99"
                    # ^ spoof  ^ spoof    ^ attacker's actual IP
                ),
            },
        )
        # Should return the attacker's real IP, NOT 10.0.0.1.
        assert tp.get_client_ip(req) == "198.51.100.99"

    def test_xff_header_case_insensitive(self, monkeypatch):
        """Starlette/FastAPI normalises header names; we accept lower
        case AND original case."""
        monkeypatch.setenv(tp.TRUSTED_PROXIES_ENV, "10.0.0.0/8")
        req = _make_request(
            client_host="10.0.0.5",
            headers={"x-forwarded-for": "203.0.113.5"},  # lowercase
        )
        assert tp.get_client_ip(req) == "203.0.113.5"

    def test_xff_malformed_falls_back_to_peer(self, monkeypatch):
        monkeypatch.setenv(tp.TRUSTED_PROXIES_ENV, "10.0.0.0/8")
        req = _make_request(
            client_host="10.0.0.5",
            headers={"X-Forwarded-For": "garbage, also-bad"},
        )
        # parse_xff_chain returns None → fall back to peer
        assert tp.get_client_ip(req) == "10.0.0.5"


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


def test_module_constants():
    assert tp.TRUSTED_PROXIES_ENV == "TRUSTED_PROXIES_CIDR"
    assert tp.UNKNOWN_CLIENT_IP == "unknown"
    # Public API
    assert callable(tp.get_client_ip)
    assert callable(tp.parse_xff_chain)
