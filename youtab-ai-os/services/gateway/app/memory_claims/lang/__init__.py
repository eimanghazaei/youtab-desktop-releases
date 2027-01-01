"""Extensible, provider-neutral language-processing registry for Memory Claims.

Public surface for the validation state machine and the evidence harness. Adding
a language touches :mod:`.registry` (a profile) and, for a new script, :mod:`.grounding`
(an engine) — never the validation state machine. Language processing is never
Memory authority; PostgreSQL and the governed claim state stay canonical.
"""

from __future__ import annotations

from .assertion_guard import ASSERTION_GUARD_VERSION, relation_is_asserted
from .base import (
    CapabilityStatus,
    GroundingEngine,
    GroundingOutcome,
    GroundingStrategy,
    LanguageProfile,
)
from .grounding import NEGATION_FLOOR
from .registry import (
    LANGUAGE_PROFILES,
    QUALIFIER_DIMENSIONS,
    QUALIFIER_VOCAB_VERSION,
    LanguageNotSupported,
    all_profiles,
    engine_for_quote,
    get_profile,
)

__all__ = [
    "ASSERTION_GUARD_VERSION",
    "CapabilityStatus",
    "GroundingEngine",
    "GroundingOutcome",
    "GroundingStrategy",
    "LanguageProfile",
    "LANGUAGE_PROFILES",
    "LanguageNotSupported",
    "NEGATION_FLOOR",
    "QUALIFIER_DIMENSIONS",
    "QUALIFIER_VOCAB_VERSION",
    "all_profiles",
    "engine_for_quote",
    "get_profile",
    "relation_is_asserted",
]
