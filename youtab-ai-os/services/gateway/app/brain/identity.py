"""Canonical Simorgh identity (ADR-0038 §4).

This module is the single definition. ``app/core/brain_identity.py`` remains
as a thin re-export so existing callers and the admin route keep working
without a second source of truth; new code imports from here.

The whole point of the module is what it does *not* accept: no function here
takes an engine, a provider, a tier or a model name. Identity that cannot see
the engine cannot drift when the engine is replaced, which is the property
:mod:`tests.brain.test_engine_replacement_invariants` asserts.
"""

from __future__ import annotations

from typing import Final

from app.brain.contracts import BRAIN_NAME, BrainIdentity, MemoryNamespace, Principal

#: The Brain's name. Re-exported from contracts so there is exactly one literal.
SIMORGH: Final[str] = BRAIN_NAME

#: Shown while the Brain reasons. Separate from the name so the label can be
#: localised without touching identity.
THINKING_SUFFIX: Final[str] = "is thinking…"

#: Bumped only when the identity contract itself changes, never per engine.
IDENTITY_REVISION: Final[int] = 1


def brain_identity() -> BrainIdentity:
    """The canonical identity object. Takes no arguments, by design."""

    return BrainIdentity(identity_revision=IDENTITY_REVISION)


def thinking_label() -> str:
    """The exact string a surface shows while Simorgh is reasoning."""

    return f"{SIMORGH} {THINKING_SUFFIX}"


def identity_payload() -> dict[str, object]:
    """Identity for admin/chat surfaces.

    ``bound_to_engine`` / ``bound_to_tier`` are emitted explicitly as ``None``
    so a consumer can assert the non-binding invariant rather than infer it
    from an absent key.
    """

    identity = brain_identity()
    return {
        "brain_name": identity.brain_name,
        "identity_revision": identity.identity_revision,
        "thinking_label": thinking_label(),
        "bound_to_engine": identity.bound_to_engine,
        "bound_to_tier": identity.bound_to_tier,
    }


def memory_namespace_for(principal: Principal) -> MemoryNamespace:
    """Where this principal's durable memory lives.

    Engine-independent: the namespace is a function of who is speaking and on
    which surface, never of who answered. Replacing an Engine mid-conversation
    therefore cannot move, split or orphan the memory.
    """

    return MemoryNamespace.for_principal(principal)


__all__ = [
    "IDENTITY_REVISION",
    "SIMORGH",
    "THINKING_SUFFIX",
    "brain_identity",
    "identity_payload",
    "memory_namespace_for",
    "thinking_label",
]
