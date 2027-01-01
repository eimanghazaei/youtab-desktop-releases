"""Verification channel abstraction (Phase 5.A).

This package is the substrate for every OTP / proof-of-ownership channel
the platform supports: SMS today, email + WhatsApp + voice-call OTP next
(Phase 5.B / 5.C), with regional providers (Africa's Talking, Aliyun,
Vonage, Infobip) plugging in at 5.E and an intelligent country-aware
router on top in 5.D.

Public surface — what callers import:

    from app.voice.verification import (
        VerifyChannel,
        StartResult,
        CheckResult,
        ChannelError,
        ChannelConfigError,
        get_channel,
        list_channels,
        list_configured_channels,
    )

A channel is any object implementing the :class:`VerifyChannel` protocol
defined in :mod:`app.voice.verification.protocol`. Channels self-register
on import in :mod:`app.voice.verification.channels` so callers only ever
need to ask the registry by name.
"""
from __future__ import annotations

from app.voice.verification.errors import ChannelConfigError, ChannelError
from app.voice.verification.protocol import (
    CheckResult,
    RecipientKind,
    StartResult,
    VerifyChannel,
)
from app.voice.verification.registry import (
    get_channel,
    list_channels,
    list_configured_channels,
    register_channel,
)

# Side-effect import: every concrete channel module registers itself with
# the registry at import time. Keep this last so the names above are
# available before channels start touching the registry.
from app.voice.verification import channels as _channels  # noqa: F401

__all__ = [
    "VerifyChannel",
    "StartResult",
    "CheckResult",
    "RecipientKind",
    "ChannelError",
    "ChannelConfigError",
    "get_channel",
    "list_channels",
    "list_configured_channels",
    "register_channel",
]
