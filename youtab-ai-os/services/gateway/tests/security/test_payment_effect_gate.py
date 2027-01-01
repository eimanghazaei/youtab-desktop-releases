from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from app.security import payment_effect_gate
from app.security.effect_kill_switch import (
    EffectKillSwitchRefused,
    EffectKillSwitchSnapshot,
)


def test_permit_holds_session_and_shared_lock_during_provider_call(monkeypatch) -> None:
    gate_db = MagicMock()
    observed: list[str] = []

    def authorize(db, *, lock_mode):
        assert db is gate_db
        assert lock_mode == "shared"
        observed.append("authorized")
        return EffectKillSwitchSnapshot(version=9)

    monkeypatch.setattr(payment_effect_gate, "require_effect_execution_enabled", authorize)

    with payment_effect_gate.payment_effect_permit(gate_db) as authority:
        assert authority.snapshot.version == 9
        assert payment_effect_gate.require_payment_effect_authority(authority) is authority
        assert observed == ["authorized"]
        gate_db.rollback.assert_not_called()
        gate_db.close.assert_not_called()
        observed.append("provider_called")

    assert observed == ["authorized", "provider_called"]
    gate_db.commit.assert_called_once_with()
    gate_db.rollback.assert_not_called()
    gate_db.close.assert_not_called()

    with pytest.raises(EffectKillSwitchRefused, match="payment_effect_authority_inactive"):
        payment_effect_gate.require_payment_effect_authority(authority)


def test_forged_authority_is_refused() -> None:
    forged = payment_effect_gate.PaymentEffectAuthority(EffectKillSwitchSnapshot(version=1))
    with pytest.raises(EffectKillSwitchRefused, match="payment_effect_authority_inactive"):
        payment_effect_gate.require_payment_effect_authority(forged)


@pytest.mark.parametrize(
    "reason",
    ["kill_switch_active", "kill_switch_state_missing", "kill_switch_state_unavailable"],
)
def test_refused_permit_makes_zero_provider_calls(monkeypatch, reason) -> None:
    gate_db = MagicMock()
    provider_calls = 0

    def refuse(_db, *, lock_mode):
        assert lock_mode == "shared"
        raise EffectKillSwitchRefused(reason)

    monkeypatch.setattr(payment_effect_gate, "require_effect_execution_enabled", refuse)

    with (
        pytest.raises(EffectKillSwitchRefused, match=reason),
        payment_effect_gate.payment_effect_permit(gate_db),
    ):
        provider_calls += 1

    assert provider_calls == 0
    gate_db.rollback.assert_called_once_with()
    gate_db.commit.assert_not_called()
    gate_db.close.assert_not_called()


def test_commit_failure_after_provider_call_is_fail_closed(monkeypatch) -> None:
    gate_db = MagicMock()
    gate_db.commit.side_effect = RuntimeError("commit failed")
    monkeypatch.setattr(
        payment_effect_gate,
        "require_effect_execution_enabled",
        lambda _db, *, lock_mode: EffectKillSwitchSnapshot(version=3),
    )

    with (
        pytest.raises(EffectKillSwitchRefused, match="kill_switch_state_unavailable"),
        payment_effect_gate.payment_effect_permit(gate_db),
    ):
        pass

    gate_db.rollback.assert_called_once_with()


def test_rollback_failure_during_provider_error_is_fail_closed(monkeypatch) -> None:
    gate_db = MagicMock()
    gate_db.rollback.side_effect = RuntimeError("rollback failed")
    monkeypatch.setattr(
        payment_effect_gate,
        "require_effect_execution_enabled",
        lambda _db, *, lock_mode: EffectKillSwitchSnapshot(version=3),
    )

    with (
        pytest.raises(EffectKillSwitchRefused, match="kill_switch_state_unavailable"),
        payment_effect_gate.payment_effect_permit(gate_db),
    ):
        raise RuntimeError("provider failed")
