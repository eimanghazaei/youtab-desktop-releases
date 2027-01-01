"""Phase 5.G.1 — boundary tests for the Africa's Talking SMS channel.

Pure-unit tests against ``app.voice.verification.channels.sms_at`` and
``app.voice.verification.cost_guard``. The Africa's Talking SDK boundary
is patched in tests; we exercise OUR wrapping logic (config validation,
NL-only recipient support, exception classification, cost-cap layering,
velocity-anomaly emission, prefix-flag emission) without making any
real network calls.

Coverage:

  TestConfig          — env var defaults + parsing
  TestSupportsRecipient — NL E.164 only, non-NL rejected
  TestIsConfigured    — three-condition truth table
  TestCostGuard       — three-layer guardrail behaviour
  TestVelocityAnomaly — logging-only signal emits at threshold
  TestPrefixFlagging  — high-risk prefix audit fires
  TestChannelRegistration — registry knows about sms_at
  TestRouterIntegration — NL-only filter + STRICT_SMS_DENY_LIST widening

Pattern mirrors the rest of the suite — MagicMock for DB / SDK / audit;
no FastAPI TestClient.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from app.voice.verification import cost_guard
from app.voice.verification.channels import sms_at
from app.voice.verification.channels.sms_at import (
    API_KEY_ENV,
    AfricasTalkingSmsChannel,
    CHANNEL_NAME,
    ENABLED_ENV,
    NL_COUNTRY_PREFIX,
    PROVIDER_NAME,
    USERNAME_ENV,
)


# ===========================================================================
# Configuration helpers + defaults
# ===========================================================================


class TestConfig:
    def test_channel_constants_pinned(self):
        """Dashboards + smoke scripts rely on these strings —
        regression test."""
        assert CHANNEL_NAME == "sms_at"
        assert PROVIDER_NAME == "africastalking"
        assert NL_COUNTRY_PREFIX == "+31"

    def test_env_var_names_pinned(self):
        assert ENABLED_ENV == "AT_ENABLED"
        assert API_KEY_ENV == "AT_API_KEY"
        assert USERNAME_ENV == "AT_USERNAME"

    def test_cost_guard_defaults_conservative(self):
        """Operator-locked: an unconfigured deployment fails closed
        (low caps) rather than open."""
        assert cost_guard.DEFAULT_PROVIDER_DAILY_CAP == 1000
        assert cost_guard.DEFAULT_TENANT_DAILY_CAP == 100
        assert cost_guard.DEFAULT_VELOCITY_THRESHOLD == 10
        assert cost_guard.DEFAULT_VELOCITY_WINDOW_SECONDS == 60

    @pytest.mark.parametrize(
        "raw,expected_env_var",
        [
            ("sms_at", "AT_DAILY_SEND_CAP"),
            ("sms_vonage", "VONAGE_DAILY_SEND_CAP"),
            ("sms_aliyun", "ALIYUN_DAILY_SEND_CAP"),
            ("sms_infobip", "INFOBIP_DAILY_SEND_CAP"),
        ],
    )
    def test_provider_cap_env_var_mapping(self, raw, expected_env_var):
        """The env-var name is deterministic per design doc §7 contract."""
        assert cost_guard._provider_cap_env_var(raw) == expected_env_var

    def test_provider_cap_reads_env(self, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "500")
        assert cost_guard.get_provider_daily_cap("sms_at") == 500

    def test_provider_cap_non_integer_falls_back(self, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "garbage")
        assert cost_guard.get_provider_daily_cap("sms_at") == cost_guard.DEFAULT_PROVIDER_DAILY_CAP

    def test_provider_cap_negative_treated_as_zero(self, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "-10")
        assert cost_guard.get_provider_daily_cap("sms_at") == 0


# ===========================================================================
# AfricasTalkingSmsChannel.is_configured
# ===========================================================================


class TestIsConfigured:
    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch):
        """Strip env defaults so each test starts from a clean slate."""
        for k in (ENABLED_ENV, API_KEY_ENV, USERNAME_ENV):
            monkeypatch.delenv(k, raising=False)
        yield

    def test_all_unset_is_not_configured(self):
        assert AfricasTalkingSmsChannel().is_configured() is False

    def test_enabled_only_not_enough(self, monkeypatch):
        monkeypatch.setenv(ENABLED_ENV, "true")
        assert AfricasTalkingSmsChannel().is_configured() is False

    def test_keys_only_without_enabled_flag_not_enough(self, monkeypatch):
        monkeypatch.setenv(API_KEY_ENV, "k")
        monkeypatch.setenv(USERNAME_ENV, "u")
        # ENABLED_ENV remains unset → configured stays False.
        assert AfricasTalkingSmsChannel().is_configured() is False

    def test_all_three_set_is_configured(self, monkeypatch):
        monkeypatch.setenv(ENABLED_ENV, "true")
        monkeypatch.setenv(API_KEY_ENV, "k")
        monkeypatch.setenv(USERNAME_ENV, "u")
        assert AfricasTalkingSmsChannel().is_configured() is True

    @pytest.mark.parametrize("truthy", ["true", "True", "TRUE", "1", "yes", "on"])
    def test_enabled_truthy_variations(self, monkeypatch, truthy):
        monkeypatch.setenv(ENABLED_ENV, truthy)
        monkeypatch.setenv(API_KEY_ENV, "k")
        monkeypatch.setenv(USERNAME_ENV, "u")
        assert AfricasTalkingSmsChannel().is_configured() is True

    @pytest.mark.parametrize("falsy", ["false", "0", "no", "off", "", "garbage"])
    def test_enabled_falsy_variations(self, monkeypatch, falsy):
        monkeypatch.setenv(ENABLED_ENV, falsy)
        monkeypatch.setenv(API_KEY_ENV, "k")
        monkeypatch.setenv(USERNAME_ENV, "u")
        assert AfricasTalkingSmsChannel().is_configured() is False


# ===========================================================================
# AfricasTalkingSmsChannel.supports_recipient — NL-only enforcement
# ===========================================================================


class TestSupportsRecipient:
    @pytest.fixture
    def ch(self):
        return AfricasTalkingSmsChannel()

    def test_nl_e164_accepted(self, ch):
        assert ch.supports_recipient("+31612345678") is True

    def test_nl_e164_landline_accepted(self, ch):
        assert ch.supports_recipient("+31201234567") is True

    @pytest.mark.parametrize(
        "non_nl",
        [
            "+1234567890",  # US
            "+447700900123",  # UK
            "+861234567890",  # CN
            "+254712345678",  # KE
            "+27821234567",  # ZA
        ],
    )
    def test_non_nl_e164_rejected(self, ch, non_nl):
        """Per design doc §5 #1 — NL-only SMS routing. Non-NL
        recipients return False so the router skips this channel."""
        assert ch.supports_recipient(non_nl) is False

    @pytest.mark.parametrize(
        "bad",
        [
            "31612345678",  # missing +
            "+31",  # too short
            "+3106123456789012345",  # too long
            "phone",  # not a number
            "",  # empty
        ],
    )
    def test_invalid_e164_rejected(self, ch, bad):
        assert ch.supports_recipient(bad) is False

    def test_non_string_rejected(self, ch):
        assert ch.supports_recipient(None) is False  # type: ignore[arg-type]
        assert ch.supports_recipient(31612345678) is False  # type: ignore[arg-type]


# ===========================================================================
# Cost guardrail — three-layer behaviour
# ===========================================================================


@pytest.fixture
def db():
    return MagicMock()


@pytest.fixture
def reset_counters():
    cost_guard._reset_for_tests()
    yield
    cost_guard._reset_for_tests()


class TestCostGuard:
    def test_below_caps_allows_and_increments(self, db, reset_counters, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "10")
        monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "10")
        result = cost_guard.check_and_increment(
            db,
            provider="sms_at",
            tenant_id="t_alpha",
            destination="+31612345678",
        )
        assert result.allowed is True
        assert result.reason == "ok"
        snapshot = cost_guard.get_observed_count("sms_at", "t_alpha")
        assert snapshot["provider"] == 1
        assert snapshot["tenant"] == 1

    def test_provider_cap_blocks_at_threshold(self, db, reset_counters, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "2")
        monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "100")
        for _ in range(2):
            r = cost_guard.check_and_increment(
                db,
                provider="sms_at",
                tenant_id="t1",
                destination="+31612345678",
            )
            assert r.allowed is True
        # Third call hits the provider cap.
        r = cost_guard.check_and_increment(
            db, provider="sms_at", tenant_id="t1", destination="+31612345678"
        )
        assert r.allowed is False
        assert r.reason == "provider_daily"
        assert r.cap_kind == "provider_daily"
        assert r.observed_count == 2
        assert r.cap_limit == 2

    def test_tenant_cap_blocks_at_threshold(self, db, reset_counters, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "100")
        monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "2")
        for _ in range(2):
            r = cost_guard.check_and_increment(
                db,
                provider="sms_at",
                tenant_id="t1",
                destination="+31612345678",
            )
            assert r.allowed is True
        r = cost_guard.check_and_increment(
            db, provider="sms_at", tenant_id="t1", destination="+31612345678"
        )
        assert r.allowed is False
        assert r.reason == "tenant_daily"
        assert r.cap_kind == "tenant_daily"

    def test_cap_hit_audit_fires_once_per_day(self, db, reset_counters, monkeypatch):
        """First-hit-per-day-per-provider — subsequent hits within
        the same UTC day are silent to avoid log spam."""
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "1")
        monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "100")

        audit_calls = []
        with patch.object(
            cost_guard, "audit_record", side_effect=lambda db, **kw: audit_calls.append(kw)
        ):
            # Hit the cap (consume 1) + try once more (capped + audited).
            cost_guard.check_and_increment(
                db,
                provider="sms_at",
                tenant_id="t1",
                destination="+31612345678",
            )
            cost_guard.check_and_increment(
                db,
                provider="sms_at",
                tenant_id="t1",
                destination="+31612345678",
            )
            # Third call — also capped, but NO new audit row.
            cost_guard.check_and_increment(
                db,
                provider="sms_at",
                tenant_id="t1",
                destination="+31612345678",
            )

        cap_hit_audits = [c for c in audit_calls if c.get("kind") == "sms_provider_cost_cap_hit"]
        # First successful send → no audit. Second + third → capped.
        # Only the FIRST cap-hit audits.
        assert len(cap_hit_audits) == 1
        assert cap_hit_audits[0]["payload"]["cap_kind"] == "provider_daily"


class TestVelocityAnomaly:
    def test_velocity_audit_emits_at_threshold(self, db, reset_counters, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "100")
        monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "100")
        monkeypatch.setenv(cost_guard.VELOCITY_THRESHOLD_ENV, "3")
        monkeypatch.setenv(cost_guard.VELOCITY_WINDOW_ENV, "60")

        audit_calls = []
        with patch.object(
            cost_guard, "audit_record", side_effect=lambda db, **kw: audit_calls.append(kw)
        ):
            for _ in range(5):
                cost_guard.check_and_increment(
                    db,
                    provider="sms_at",
                    tenant_id="t1",
                    destination="+31612345678",
                )

        velocity_audits = [
            c for c in audit_calls if c.get("kind") == "sms_destination_velocity_anomaly"
        ]
        # First send doesn't fire (count_in_window=1 < threshold=3).
        # Third send onwards fires (count_in_window=3, 4, 5).
        assert len(velocity_audits) >= 3
        assert velocity_audits[0]["payload"]["count_in_window"] >= 3
        assert velocity_audits[0]["payload"]["window_seconds"] == 60


class TestPrefixFlagging:
    def test_prefix_flag_emits_when_in_high_risk_list(self, db, reset_counters, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "100")
        monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "100")
        monkeypatch.setenv(
            cost_guard.HIGH_RISK_PREFIXES_ENV,
            "88216:premium_irsf_test,3199:nl_premium_test",
        )

        audit_calls = []
        with patch.object(
            cost_guard, "audit_record", side_effect=lambda db, **kw: audit_calls.append(kw)
        ):
            cost_guard.check_and_increment(
                db,
                provider="sms_at",
                tenant_id="t1",
                destination="+88216123456",
            )

        prefix_audits = [
            c for c in audit_calls if c.get("kind") == "sms_destination_prefix_flagged"
        ]
        assert len(prefix_audits) == 1
        assert prefix_audits[0]["payload"]["flagged_reason"] == "premium_irsf_test"

    def test_prefix_flag_not_emitted_for_safe_prefix(self, db, reset_counters, monkeypatch):
        monkeypatch.setenv("AT_DAILY_SEND_CAP", "100")
        monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "100")
        monkeypatch.setenv(
            cost_guard.HIGH_RISK_PREFIXES_ENV,
            "88216:premium_irsf_test",
        )

        audit_calls = []
        with patch.object(
            cost_guard, "audit_record", side_effect=lambda db, **kw: audit_calls.append(kw)
        ):
            cost_guard.check_and_increment(
                db,
                provider="sms_at",
                tenant_id="t1",
                destination="+31612345678",  # NL number, not high-risk
            )

        prefix_audits = [
            c for c in audit_calls if c.get("kind") == "sms_destination_prefix_flagged"
        ]
        assert prefix_audits == []


# ===========================================================================
# Channel registration + router integration
# ===========================================================================


class TestChannelRegistration:
    def test_sms_at_registered_at_import_time(self):
        """The channel registers with the verification registry at
        module-import time. After ``import sms_at`` (which the package
        __init__ already did), ``get_channel`` resolves it."""
        from app.voice.verification.registry import get_channel

        ch = get_channel("sms_at")
        assert ch.name == "sms_at"
        assert ch.provider == "africastalking"
        assert ch.recipient_kind == "phone"

    def test_listed_in_list_channels(self):
        from app.voice.verification.registry import list_channels

        names = sorted(c.name for c in list_channels())
        assert "sms_at" in names


class TestRouterIntegration:
    def test_strict_deny_list_includes_sms_at(self):
        from app.voice.verification.router import STRICT_SMS_DENY_LIST

        assert "sms_at" in STRICT_SMS_DENY_LIST
        # 5.A baseline still present (regression guard).
        assert "sms" in STRICT_SMS_DENY_LIST
        assert "sms_twilio" in STRICT_SMS_DENY_LIST

    def test_nl_e164_prefix_constant(self):
        from app.voice.verification.router import NL_E164_PREFIX

        assert NL_E164_PREFIX == "+31"

    def test_nl_only_filter_passes_through_when_no_to_number(self, db):
        from app.voice.verification.router import _filter_for_nl_only_sms

        cands = [MagicMock(channel=MagicMock(name_attr="email"))]
        out = _filter_for_nl_only_sms(db, org_id="t1", candidates=cands, to_number=None)
        assert out == cands

    def test_nl_only_filter_passes_nl_through(self, db):
        from app.voice.verification.router import _filter_for_nl_only_sms

        cand = MagicMock()
        cand.channel = MagicMock()
        cand.channel.name = "sms_at"
        out = _filter_for_nl_only_sms(db, org_id="t1", candidates=[cand], to_number="+31612345678")
        assert out == [cand]

    def test_nl_only_filter_drops_non_nl_sms_candidates(self, db):
        from app.voice.verification.router import _filter_for_nl_only_sms

        sms_cand = MagicMock()
        sms_cand.channel = MagicMock()
        sms_cand.channel.name = "sms_at"
        email_cand = MagicMock()
        email_cand.channel = MagicMock()
        email_cand.channel.name = "email"

        out = _filter_for_nl_only_sms(
            db,
            org_id="t1",
            candidates=[sms_cand, email_cand],
            to_number="+1234567890",  # US, non-NL
        )
        # SMS dropped, email kept.
        assert out == [email_cand]
