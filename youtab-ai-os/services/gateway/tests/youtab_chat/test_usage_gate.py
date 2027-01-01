"""Unit tests for the chat usage-enforcement seam (usage_gate).

Pure functions are tested directly. The reserve/settle DB lifecycle is covered
by tests/usage/test_reservation_lifecycle.py; here we pin the two behaviours
that keep chat safe: a genuine ceiling fails closed (UsageRefused propagates)
and governance unavailability stops dispatch without reporting a user ceiling.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from app.usage.binding import AuthorityRefused
from app.usage.contracts import (
    UsageRefusalCode,
    UsageRefused,
    UsageSource,
)
from app.youtab_chat.usage_gate import (
    engine_id_for_identity,
    estimate_turn_usage,
    profile_id_for_engine,
    raise_usage_problem,
    reserve_turn,
    snapshot_to_provider_usage,
)
from sqlalchemy.exc import SQLAlchemyError


def test_snapshot_to_provider_usage_splits_cached_input_and_carries_source():
    pu = snapshot_to_provider_usage(
        prompt_tokens=100,
        completion_tokens=40,
        reasoning_tokens=5,
        cached_prompt_tokens=30,
        reported=True,
    )
    assert pu.cached_input_tokens == 30
    assert pu.uncached_input_tokens == 70
    assert pu.output_tokens == 40
    assert pu.reasoning_tokens == 5
    assert pu.source == UsageSource.PROVIDER_REPORTED


def test_snapshot_to_provider_usage_caps_cached_at_prompt_and_flags_estimate():
    # A corrupt cached>prompt value is clamped, never negative, and an
    # un-reported snapshot is marked ESTIMATED so the ledger never trusts it.
    pu = snapshot_to_provider_usage(
        prompt_tokens=10,
        completion_tokens=0,
        reasoning_tokens=0,
        cached_prompt_tokens=999,
        reported=False,
    )
    assert pu.cached_input_tokens == 10
    assert pu.uncached_input_tokens == 0
    assert pu.source == UsageSource.ESTIMATED


def test_estimate_turn_usage_is_input_only_and_estimated():
    pu = estimate_turn_usage(1234)
    assert pu.uncached_input_tokens == 1234
    assert pu.output_tokens == 0
    assert pu.cached_input_tokens == 0
    assert pu.source == UsageSource.ESTIMATED


def test_profile_id_for_engine_resolves_the_known_bindings():
    assert profile_id_for_engine("deepseek.v4_flash") == "amour.v03"
    assert profile_id_for_engine("deepseek.v4_pro") == "alpha.v06"
    assert profile_id_for_engine("ollama.qwen3_5_9b") == "eco.v01"
    assert profile_id_for_engine("openai.gpt_4o") == "homa"
    assert profile_id_for_engine("does.not.exist") is None


def test_engine_id_for_identity_resolves_provider_variant():
    assert engine_id_for_identity("deepseek", "deepseek-v4-flash") == "deepseek.v4_flash"
    assert engine_id_for_identity("deepseek", "deepseek-v4-pro") == "deepseek.v4_pro"
    assert engine_id_for_identity("nope", "nope") is None


def test_reserve_turn_propagates_a_genuine_ceiling():
    # A real ceiling must reach the caller (fail closed -> locked response).
    refused = UsageRefused(UsageRefusalCode.COST_HARD_CEILING, "ceiling reached")
    factory = MagicMock()
    with patch("app.youtab_chat.usage_gate.reserve", side_effect=refused):
        try:
            reserve_turn(
                factory,
                billing_account_id="org_x",
                principal_user_id="u1",
                profile_id="amour.v03",
                engine_id="deepseek.v4_flash",
                estimated_usage=estimate_turn_usage(10),
                idempotency_key="k1",
            )
        except UsageRefused as caught:
            assert caught is refused
        else:  # pragma: no cover - the refusal must propagate
            raise AssertionError("UsageRefused was swallowed")


@pytest.mark.parametrize("reason", ["entitlement_version_missing", "pricing_policy_missing",
                                    "pricing_document_tampered"])
def test_missing_or_invalid_policy_stops_dispatch_without_disclosing_reason(reason, caplog):
    refused = AuthorityRefused(reason, "operator detail")
    factory = MagicMock()
    with patch("app.youtab_chat.usage_gate.reserve", side_effect=refused), pytest.raises(UsageRefused) as err:
        reserve_turn(
            factory,
            billing_account_id="org_x",
            principal_user_id="u1",
            profile_id="amour.v03",
            engine_id="deepseek.v4_flash",
            estimated_usage=estimate_turn_usage(10),
            idempotency_key="k1",
        )
    assert err.value is refused
    factory().rollback.assert_called_once()
    factory().commit.assert_not_called()
    assert reason in caplog.text and "org_x" not in caplog.text
    with pytest.raises(HTTPException) as problem:
        raise_usage_problem(err.value)
    assert problem.value.status_code == 503
    assert reason not in str(problem.value.detail)
    assert "operator detail" not in str(problem.value.detail)


def test_reserve_turn_fails_closed_on_authorization_refusal():
    # A profile the package does not grant is NOT a transient outage: it must
    # re-raise (fail closed) so the turn is never served un-metered.
    refused = UsageRefused(UsageRefusalCode.PROFILE_NOT_ENTITLED, "profile not in package")
    factory = MagicMock()
    with patch("app.youtab_chat.usage_gate.reserve", side_effect=refused):
        try:
            reserve_turn(
                factory,
                billing_account_id="org_x",
                principal_user_id="u1",
                profile_id="amour.v03",
                engine_id="deepseek.v4_flash",
                estimated_usage=estimate_turn_usage(10),
                idempotency_key="k1",
            )
        except UsageRefused as caught:
            assert caught is refused
        else:  # pragma: no cover - authorization must not be swallowed
            raise AssertionError("authorization refusal was swallowed")


def test_database_commit_failure_stops_dispatch(caplog):
    factory = MagicMock()
    factory().commit.side_effect = SQLAlchemyError("sensitive connection detail")
    with patch("app.youtab_chat.usage_gate.reserve"), pytest.raises(UsageRefused) as err:
        reserve_turn(
            factory,
            billing_account_id="org_x",
            principal_user_id="u1",
            profile_id="amour.v03",
            engine_id="deepseek.v4_flash",
            estimated_usage=estimate_turn_usage(10),
            idempotency_key="k1",
        )
    assert err.value.code == UsageRefusalCode.GOVERNANCE_UNAVAILABLE
    factory().rollback.assert_called_once()
    assert "sensitive connection detail" not in caplog.text


def test_reserve_turn_propagates_a_programming_error():
    # A programming bug is NOT a metering outage: it must re-raise (fail
    # closed) so it surfaces instead of silently disabling enforcement.
    factory = MagicMock()
    with patch("app.youtab_chat.usage_gate.reserve", side_effect=AttributeError("boom")):
        try:
            reserve_turn(
                factory,
                billing_account_id="org_x",
                principal_user_id="u1",
                profile_id="amour.v03",
                engine_id="deepseek.v4_flash",
                estimated_usage=estimate_turn_usage(10),
                idempotency_key="k1",
            )
        except AttributeError:
            pass
        else:  # pragma: no cover - the bug must propagate
            raise AssertionError("programming error was swallowed")
