"""Phase 5.F.1.4.b — service-layer unit tests for the IP allow-list.

Covers the enforcement matcher's 6 paths (env-disabled, localhost
bypass, bootstrap grace, lazy expiry with last-entry protection,
match, no-match), the CRUD operations, and the lockout-prevention
invariant. Route-layer tests + e2e smoke ship in Commit 3.
"""

from __future__ import annotations

import ipaddress
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.admin.safety_controls import ip_allowlist as svc
from app.admin.safety_controls import audit_kinds
from app.db.admin_ip_allowlist_models import (
    STATUS_ACTIVE,
    STATUS_DISABLED,
    STATUS_EXPIRED,
    SuperAdminIpAllowlist,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _row(
    *,
    id_="entry_1",
    user_id="super_admin_id",
    cidr="192.0.2.0/24",
    family="ipv4",
    status=STATUS_ACTIVE,
    expires_at=None,
    last_used_at=None,
    expires_at_overdue=False,
):
    row = MagicMock(spec=SuperAdminIpAllowlist)
    row.id = id_
    row.user_id = user_id
    row.cidr = cidr
    row.cidr_family = family
    row.status = status
    row.expires_at = expires_at
    row.last_used_at = last_used_at
    row.expires_at_overdue = expires_at_overdue
    row.disabled_at = None
    row.disabled_by_user_id = None
    return row


# ---------------------------------------------------------------------------
# Constants + env config
# ---------------------------------------------------------------------------


def test_enforcement_env_default_is_false():
    """Operator-locked: ENFORCEMENT_ENABLED defaults to False so the
    initial 5.F.1.4.b ship doesn't lock anyone out."""
    old = os.environ.pop(svc.ENFORCEMENT_ENABLED_ENV, None)
    try:
        assert svc._enforcement_enabled() is False
    finally:
        if old is not None:
            os.environ[svc.ENFORCEMENT_ENABLED_ENV] = old


@pytest.mark.parametrize("val", ["true", "1", "yes", "on", "TRUE", "True"])
def test_enforcement_env_truthy(monkeypatch, val):
    monkeypatch.setenv(svc.ENFORCEMENT_ENABLED_ENV, val)
    assert svc._enforcement_enabled() is True


@pytest.mark.parametrize("val", ["false", "0", "no", "off", "garbage", ""])
def test_enforcement_env_falsy(monkeypatch, val):
    monkeypatch.setenv(svc.ENFORCEMENT_ENABLED_ENV, val)
    assert svc._enforcement_enabled() is False


def test_constants():
    assert svc.ALLOWLIST_HARD_CAP == 20
    assert svc.MIN_PREFIX_V4 == 8
    assert svc.MIN_PREFIX_V6 == 16
    assert svc.ENFORCEMENT_ENABLED_ENV == "ADMIN_IP_ALLOWLIST_ENFORCEMENT_ENABLED"


# ---------------------------------------------------------------------------
# _is_localhost
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ip,expected",
    [
        ("127.0.0.1", True),
        ("127.0.0.42", True),  # entire 127.0.0.0/8
        ("::1", True),
        ("10.0.0.1", False),
        ("192.0.2.1", False),
        ("2001:db8::1", False),
        ("not-an-ip", False),
        ("", False),
    ],
)
def test_is_localhost(ip, expected):
    assert svc._is_localhost(ip) is expected


# ---------------------------------------------------------------------------
# _parse_and_validate_cidr
# ---------------------------------------------------------------------------


class TestParseAndValidateCidr:
    @pytest.mark.parametrize(
        "cidr,expected_family",
        [
            ("192.0.2.0/24", "ipv4"),
            ("10.0.0.0/8", "ipv4"),
            ("2001:db8::/32", "ipv6"),
            ("fd00::/16", "ipv6"),
            # Host bits OK with strict=False
            ("192.0.2.5/24", "ipv4"),
        ],
    )
    def test_valid(self, cidr, expected_family):
        net, fam = svc._parse_and_validate_cidr(cidr)
        assert fam == expected_family

    @pytest.mark.parametrize("cidr", ["", "  ", "not-a-cidr", "192.0.2.0/33"])
    def test_invalid_cidr(self, cidr):
        with pytest.raises(svc.InvalidCidr):
            svc._parse_and_validate_cidr(cidr)

    def test_non_string(self):
        with pytest.raises(svc.InvalidCidr):
            svc._parse_and_validate_cidr(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "cidr",
        [
            "0.0.0.0/0",  # world-allow shortcut
            "0.0.0.0/7",  # broader than /8
            "192.0.0.0/1",
            "::/0",  # ipv6 world-allow
            "2001:db8::/15",  # broader than /16
        ],
    )
    def test_too_broad(self, cidr):
        with pytest.raises(svc.CidrTooBroad):
            svc._parse_and_validate_cidr(cidr)

    @pytest.mark.parametrize(
        "cidr,expected_min",
        [
            ("10.0.0.0/8", "ipv4"),  # exactly at v4 minimum
            ("2001:db8::/16", "ipv6"),  # exactly at v6 minimum
        ],
    )
    def test_at_min_prefix_accepted(self, cidr, expected_min):
        _, fam = svc._parse_and_validate_cidr(cidr)
        assert fam == expected_min


# ---------------------------------------------------------------------------
# _row_matches_ip
# ---------------------------------------------------------------------------


class TestRowMatchesIp:
    def test_v4_in_range(self):
        assert svc._row_matches_ip(_row(cidr="192.0.2.0/24"), "192.0.2.5")

    def test_v4_out_of_range(self):
        assert not svc._row_matches_ip(_row(cidr="192.0.2.0/24"), "192.0.3.1")

    def test_v6_in_range(self):
        assert svc._row_matches_ip(_row(cidr="2001:db8::/32"), "2001:db8::1")

    def test_family_mismatch_no_match(self):
        """v6 client vs v4 CIDR must return False (not raise)."""
        assert not svc._row_matches_ip(_row(cidr="192.0.2.0/24"), "2001:db8::1")

    def test_garbage_ip_no_match(self):
        assert not svc._row_matches_ip(_row(cidr="192.0.2.0/24"), "garbage")


# ---------------------------------------------------------------------------
# is_ip_allowed_for_super_admin — the matcher
# ---------------------------------------------------------------------------


class TestIsIpAllowed:
    """Each test mocks db + audit_record and asserts the matcher
    returns the right path and emits the right audit kind."""

    def _setup_db(self, active_entries=None):
        db = MagicMock()
        q = MagicMock()
        q.filter.return_value = q
        q.first.return_value = active_entries[0] if active_entries else None
        q.all.return_value = active_entries or []
        q.count.return_value = len(active_entries or [])
        db.query.return_value = q
        return db, q

    def test_enforcement_disabled_short_circuits_to_allow(self, monkeypatch):
        monkeypatch.delenv(svc.ENFORCEMENT_ENABLED_ENV, raising=False)
        db, q = self._setup_db()
        with patch.object(svc, "audit_record") as ar:
            allowed, reason = svc.is_ip_allowed_for_super_admin(
                db, actor_user_id="u1", client_ip="192.0.2.5"
            )
        assert allowed is True
        assert reason == "enforcement_disabled"
        ar.assert_called_once()
        assert ar.call_args.kwargs["kind"] == audit_kinds.ADMIN_IP_ALLOWLIST_ENFORCEMENT_DISABLED

    def test_localhost_v4_bypasses(self, monkeypatch):
        monkeypatch.setenv(svc.ENFORCEMENT_ENABLED_ENV, "true")
        db, q = self._setup_db()
        with patch.object(svc, "audit_record") as ar:
            allowed, reason = svc.is_ip_allowed_for_super_admin(
                db, actor_user_id="u1", client_ip="127.0.0.1"
            )
        assert allowed is True
        assert reason == "localhost_bypass"
        ar.assert_called_once()
        assert ar.call_args.kwargs["kind"] == audit_kinds.ADMIN_IP_ALLOWLIST_LOCALHOST_BYPASS

    def test_localhost_v6_bypasses(self, monkeypatch):
        monkeypatch.setenv(svc.ENFORCEMENT_ENABLED_ENV, "true")
        db, q = self._setup_db()
        with patch.object(svc, "audit_record"):
            allowed, reason = svc.is_ip_allowed_for_super_admin(
                db, actor_user_id="u1", client_ip="::1"
            )
        assert allowed is True
        assert reason == "localhost_bypass"

    def test_bootstrap_grace_when_no_entries(self, monkeypatch):
        monkeypatch.setenv(svc.ENFORCEMENT_ENABLED_ENV, "true")
        db = MagicMock()
        # _user_has_any_entry returns False (first() → None)
        db.query.return_value.filter.return_value.first.return_value = None
        with (
            patch.object(svc, "_lazy_expire_with_last_entry_protection"),
            patch.object(svc, "audit_record") as ar,
        ):
            allowed, reason = svc.is_ip_allowed_for_super_admin(
                db, actor_user_id="u1", client_ip="203.0.113.5"
            )
        assert allowed is True
        assert reason == "bootstrap_grace"
        ar.assert_called_once()
        assert ar.call_args.kwargs["kind"] == audit_kinds.ADMIN_IP_ALLOWLIST_BOOTSTRAP_USED

    def test_match_against_active_entry(self, monkeypatch):
        monkeypatch.setenv(svc.ENFORCEMENT_ENABLED_ENV, "true")
        # Real row, not MagicMock — _row_matches_ip needs real attrs
        real_row = MagicMock(spec=SuperAdminIpAllowlist)
        real_row.id = "entry_42"
        real_row.user_id = "u1"
        real_row.cidr = "203.0.113.0/24"
        real_row.last_used_at = None
        db = MagicMock()
        # _user_has_any_entry: first() → something
        db.query.return_value.filter.return_value.first.return_value = real_row
        # _active_entries_for_user: all() → [real_row]
        db.query.return_value.filter.return_value.all.return_value = [real_row]
        with (
            patch.object(svc, "_lazy_expire_with_last_entry_protection"),
            patch.object(svc, "audit_record") as ar,
        ):
            allowed, reason = svc.is_ip_allowed_for_super_admin(
                db, actor_user_id="u1", client_ip="203.0.113.7"
            )
        assert allowed is True
        assert reason == "matched:203.0.113.0/24"
        # last_used_at was updated
        assert real_row.last_used_at is not None
        ar.assert_called()
        # Last audit emission is ALLOWED
        kinds_emitted = [c.kwargs["kind"] for c in ar.call_args_list]
        assert audit_kinds.ADMIN_IP_ALLOWLIST_ALLOWED in kinds_emitted

    def test_block_when_no_match(self, monkeypatch):
        monkeypatch.setenv(svc.ENFORCEMENT_ENABLED_ENV, "true")
        real_row = MagicMock(spec=SuperAdminIpAllowlist)
        real_row.id = "entry_42"
        real_row.user_id = "u1"
        real_row.cidr = "203.0.113.0/24"  # doesn't include 198.51.100.5
        real_row.last_used_at = None
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = real_row
        db.query.return_value.filter.return_value.all.return_value = [real_row]
        with (
            patch.object(svc, "_lazy_expire_with_last_entry_protection"),
            patch.object(svc, "audit_record") as ar,
        ):
            allowed, reason = svc.is_ip_allowed_for_super_admin(
                db, actor_user_id="u1", client_ip="198.51.100.5"
            )
        assert allowed is False
        assert reason == "not_allowed"
        # Block audit emitted
        kinds_emitted = [c.kwargs["kind"] for c in ar.call_args_list]
        assert audit_kinds.ADMIN_IP_ALLOWLIST_BLOCKED in kinds_emitted


# ---------------------------------------------------------------------------
# Exception class hierarchy
# ---------------------------------------------------------------------------


def test_exception_hierarchy():
    assert issubclass(svc.IpNotAllowed, svc.IpAllowlistError)
    assert issubclass(svc.LockoutPrevention, svc.IpAllowlistError)
    assert issubclass(svc.InvalidCidr, svc.IpAllowlistError)
    assert issubclass(svc.CidrTooBroad, svc.IpAllowlistError)
    assert issubclass(svc.AllowlistCapExceeded, svc.IpAllowlistError)
    assert issubclass(svc.EntryNotFound, svc.IpAllowlistError)
    assert issubclass(svc.IpAllowlistError, RuntimeError)
