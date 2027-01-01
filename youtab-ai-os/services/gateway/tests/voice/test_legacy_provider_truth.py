from __future__ import annotations

import pytest
from app.voice.providers import SimulatedProvider, SipTrunkProvider, TwilioProvider
from app.voice.twilio_client import TwilioConfigurationError


def _call(provider):
    return provider.call(
        from_number="+12025550101",
        to_number="+12025550102",
        display_name="Youtab",
        message="hello",
        voice_id="voice-001",
    )


def test_simulation_never_claims_external_completion_or_delivery() -> None:
    result = _call(SimulatedProvider())
    assert result["provider"] == "simulated"
    assert result["status"] == "simulated_non_effect"
    assert result["report"]["simulation_completed"] is True
    assert result["report"]["message_delivered"] is False
    assert result["external_call_id"] is None
    assert result["recording_url"] is None
    assert result["transcript"] is None
    assert result["report"]["caller_id_active"] is False


def test_unimplemented_sip_provider_refuses_instead_of_fabricating_call() -> None:
    with pytest.raises(RuntimeError, match="sip_trunk_provider_not_implemented"):
        _call(SipTrunkProvider())


def test_missing_twilio_profile_refuses_instead_of_fabricating_simulation(monkeypatch) -> None:
    monkeypatch.setattr("app.voice.providers.twilio_profile_is_configured", lambda _profile: False)
    with pytest.raises(TwilioConfigurationError, match="twilio_calls_profile_not_configured"):
        _call(TwilioProvider())


def test_twilio_failure_is_not_converted_to_simulated_success(monkeypatch) -> None:
    monkeypatch.setattr("app.voice.providers.twilio_profile_is_configured", lambda _profile: True)
    monkeypatch.setattr("app.voice.service._public_base_url", lambda: "https://api.test")
    monkeypatch.setattr(
        "app.voice.twilio_client.place_outbound_call",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("provider unavailable")),
    )
    with pytest.raises(RuntimeError, match="provider unavailable"):
        _call(TwilioProvider())
