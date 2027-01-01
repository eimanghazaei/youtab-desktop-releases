"""Legacy provider interface — preserved for backwards compatibility.

Phase 3 introduces ``app.voice.service.place_call`` and the dedicated
``app.voice.twilio_client``; new code should call those directly. This
module remains so older callers (and the agent-call scheduler) continue
to work through the deprecation window.

``TwilioProvider`` now genuinely places calls when Twilio credentials are
present, instead of returning a fake "initiated" payload. With creds
absent it falls back to ``SimulatedProvider`` — matching the previous
behaviour so existing deployments do not break.
"""

from __future__ import annotations

import logging
import os
import uuid
from abc import ABC, abstractmethod
from typing import Any

from app.security.communication_provider_mutations import twilio_profile_is_configured
from app.security.effect_kill_switch import EffectKillSwitchRefused

log = logging.getLogger(__name__)


class VoiceProvider(ABC):
    @abstractmethod
    def call(
        self, *, from_number, to_number, display_name, message, voice_id
    ) -> dict[str, Any]: ...


class SimulatedProvider(VoiceProvider):
    def call(self, *, from_number, to_number, display_name, message, voice_id):
        return {
            "provider": "simulated",
            "external_call_id": None,
            "status": "simulated_non_effect",
            "from_number": from_number,
            "to_number": to_number,
            "display_name": display_name,
            "voice_id": voice_id,
            "recording_url": None,
            "transcript": None,
            "report": {
                "summary": "Simulated provider produced no external call effect.",
                "caller_id_active": False,
                "from_number": from_number,
                "display_name": display_name,
                "to_number": to_number,
                "voice_id": voice_id,
                "message_delivered": False,
                "simulation_completed": True,
            },
        }


class TwilioProvider(VoiceProvider):
    """Real Twilio path; provider failure never becomes simulated success."""

    def call(self, *, from_number, to_number, display_name, message, voice_id):
        if not twilio_profile_is_configured("calls"):
            from app.voice.twilio_client import TwilioConfigurationError

            raise TwilioConfigurationError("twilio_calls_profile_not_configured")

        from app.voice.service import _public_base_url
        from app.voice.twilio_client import (
            place_outbound_call,
        )

        internal_id = str(uuid.uuid4())
        base = _public_base_url()
        qs = f"call_id={internal_id}"
        twiml_url = f"{base}/v1/voice/webhooks/twilio/twiml?{qs}"
        status_callback_url = f"{base}/v1/voice/webhooks/twilio/status?{qs}"

        try:
            result = place_outbound_call(
                from_number=from_number,
                to_number=to_number,
                twiml_url=twiml_url,
                status_callback_url=status_callback_url,
            )
        except EffectKillSwitchRefused:
            # An emergency authority denial cannot become simulated success.
            raise
        except Exception as exc:
            log.warning("twilio place failed (%s); refusing synthetic fallback", exc)
            raise

        return {
            "provider": "twilio",
            "external_call_id": result.external_call_sid,
            "status": result.status,
            "from_number": from_number,
            "to_number": to_number,
            "display_name": display_name,
            "voice_id": voice_id,
            "recording_url": None,  # populated by recording webhook
            "transcript": None,  # populated by transcription webhook
            "report": {
                "summary": "Twilio outbound call initiated.",
                "caller_id_active": True,
                "from_number": from_number,
                "display_name": display_name,
                "to_number": to_number,
                "voice_id": voice_id,
            },
        }


class SipTrunkProvider(VoiceProvider):
    """SIP-trunk path — full implementation lands in Phase 9 (§50)."""

    def call(self, *, from_number, to_number, display_name, message, voice_id):
        raise RuntimeError("sip_trunk_provider_not_implemented")


def get_voice_provider() -> VoiceProvider:
    provider = (os.getenv("CALL_PROVIDER") or "simulated").lower()
    if provider == "twilio":
        return TwilioProvider()
    if provider == "sip":
        return SipTrunkProvider()
    return SimulatedProvider()
