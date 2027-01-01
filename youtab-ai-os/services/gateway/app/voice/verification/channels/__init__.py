"""Concrete verification channels.

Importing this package triggers each channel's self-registration with
the registry. The order matters only for tie-breaking inside a future
multi-provider channel (e.g. ``sms`` could be ``sms_twilio`` first,
``sms_africastalking`` second — both register as ``sms`` for a given
country).

Phase 5.A shipped the Twilio SMS channel. Phase 5.B adds the
self-managed SMTP email channel (direct@youtab.io).

When you add a new channel in a future phase:
1. Drop a ``my_channel.py`` next to this file that calls
   ``register_channel(MyChannel())`` at module scope.
2. Add the import here so it loads at app startup.
3. Update the README in this directory.
"""
from __future__ import annotations

from app.voice.verification.channels import sms_twilio  # noqa: F401
from app.voice.verification.channels import email_smtp  # noqa: F401
# Phase 5.G.1 — Regional SMS providers (first: Africa's Talking; dormant
# in production by default — gated by AT_ENABLED=true env flag at runtime).
from app.voice.verification.channels import sms_at  # noqa: F401

__all__: list[str] = []
