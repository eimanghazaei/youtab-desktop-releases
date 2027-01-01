"""In-process channel registry (Phase 5.A).

Channels self-register at import time:

    from app.voice.verification.registry import register_channel
    register_channel(SmsTwilioChannel())

Callers look up channels by their canonical ``name``:

    channel = get_channel("sms")
    channel.start(recipient="+31...", locale="nl")

The registry intentionally lives in-process. A future remote registry
(e.g. capabilities-per-region matrix loaded from a DB table) sits on
top of this — see :mod:`app.voice.verification.router` in Phase 5.D.
"""
from __future__ import annotations

import logging
from typing import Iterable

from app.voice.verification.errors import ChannelConfigError
from app.voice.verification.protocol import VerifyChannel

log = logging.getLogger(__name__)


_REGISTRY: dict[str, VerifyChannel] = {}


def register_channel(channel: VerifyChannel) -> None:
    """Register ``channel`` under its canonical ``name``.

    Re-registration of the same name overrides the previous entry. This
    is intentional — tests pass fake channels in by re-registering the
    same name, and operators may swap implementations at runtime via a
    feature-flag hook (Phase 5.E).
    """
    if not channel.name:
        raise ValueError("channel.name must be set")
    if channel.name in _REGISTRY:
        log.info("verify: replacing channel %s in registry", channel.name)
    _REGISTRY[channel.name] = channel


def get_channel(name: str) -> VerifyChannel:
    """Look up a channel by name.

    Raises :class:`ChannelConfigError` with code ``"channel_not_registered"``
    if the name isn't known — typically because the operator pointed at
    a channel whose module didn't import successfully.
    """
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise ChannelConfigError(
            "channel_not_registered",
            f"Channel {name!r} is not registered. Known: {known}",
        ) from exc


def list_channels() -> Iterable[VerifyChannel]:
    """All registered channels, configured or not. Order is undefined."""
    return tuple(_REGISTRY.values())


def list_configured_channels() -> tuple[VerifyChannel, ...]:
    """Only channels whose :meth:`VerifyChannel.is_configured` is True."""
    return tuple(ch for ch in _REGISTRY.values() if ch.is_configured())


def _reset_for_tests() -> None:
    """Empty the registry. Test-only — never call from production code."""
    _REGISTRY.clear()


__all__ = [
    "register_channel",
    "get_channel",
    "list_channels",
    "list_configured_channels",
]
