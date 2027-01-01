"""The One-Brain surface layer (ADR-0044).

ADR-0038 makes Simorgh the single cognitive Brain; ADR-0044 is the *connection*
decision — Chat, Agents and Voice reach reasoning ONLY through the Brain
boundary, each via a surface adapter that carries a trusted ``WorkspaceScope``
and is admitted through an explicit record a development stub can never satisfy.

This subpackage owns the shared surface-admission contract
(:mod:`app.brain.surfaces.contracts`) and the per-surface adapters. The first
adapter is the Agent bridge (:mod:`app.brain.surfaces.agent_bridge`), which
mirrors :mod:`app.brain.chat_bridge` so an Agent run enters the *same* Brain
runtime, identity, memory link, journal and engine gateway that Chat uses —
never a second brain.
"""

from app.brain.surfaces.contracts import (
    SurfaceAdmission,
    SurfaceAdmissionRefused,
    SurfaceKind,
    SurfaceScope,
    admit_surface,
)

__all__ = [
    "SurfaceAdmission",
    "SurfaceAdmissionRefused",
    "SurfaceKind",
    "SurfaceScope",
    "admit_surface",
]
