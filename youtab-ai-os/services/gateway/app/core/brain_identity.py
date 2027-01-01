"""Back-compatible shim over the canonical Brain identity (ADR-0038 §4).

Simorgh's identity now lives in :mod:`app.brain.identity`, where it is a typed
contract rather than a constant. This module stays because the admin engine
service and its tests import from here, and moving them in the same change
would mix a naming migration into a runtime change.

Behaviour is unchanged: ``brain_identity()`` still returns the dict payload
with ``bound_to_engine`` and ``bound_to_tier`` explicitly present and ``None``,
so an existing caller can keep asserting the non-binding invariant.

New code imports from :mod:`app.brain`.
"""

from typing import Final

from app.brain.identity import (
    SIMORGH,
    THINKING_SUFFIX,
    identity_payload,
    thinking_label,
)

# The Brain's own name. Independent of which engine does the work.
BRAIN_NAME: Final[str] = SIMORGH

__all__ = ["BRAIN_NAME", "THINKING_SUFFIX", "brain_identity", "thinking_label"]


def brain_identity() -> dict:
    """Identity payload for the admin panel / chat UI.

    Delegates to the canonical definition. ``bound_to_engine`` and
    ``bound_to_tier`` are always ``None``; the contract now rejects any
    attempt to set them rather than relying on nobody trying.
    """

    return identity_payload()
