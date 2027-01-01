"""ArchitectureIntent protocols + skeleton defaults.

Three protocols per Amendment §E:

* :class:`ArchitectureIntentReader` — query declared intent + boundaries.
* :class:`ArchitectureIntentWriter` — declare / revoke intent.
* :class:`IntentEnforcer` — the load-bearing enforcement surface.

The two enforcement methods (``proposed_change_violates_intent`` +
``proposed_plan_violates_intent``) are the anti-shrink load-bearing
surface. Autonomous coding workflows + cognitive-loop planning consult
these BEFORE executing irreversible actions.
"""
from __future__ import annotations

from typing import Protocol

from app.cognitive.architecture_intent.models import (
    ArchitectureBoundary,
    ArchitectureIntent,
    ArchitectureIntentRef,
    IntentConstraint,
    IntentViolation,
    PlanRef,
)
from app.cognitive.code.models import CodeArtifactRef
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.semantic_build_graph.models import SemanticChangeRef


# ===========================================================================
# Reader.
# ===========================================================================


class ArchitectureIntentReader(Protocol):
    def intent_for(
        self, artifact: CodeArtifactRef, scope: TenantScope
    ) -> ArchitectureIntent | None: ...

    def applicable_constraints(
        self, artifact: CodeArtifactRef, scope: TenantScope
    ) -> list[IntentConstraint]: ...

    def boundary_at(
        self, artifact: CodeArtifactRef, scope: TenantScope
    ) -> ArchitectureBoundary | None: ...

    def all_intents_for_project(
        self, project_id: str, scope: TenantScope
    ) -> list[ArchitectureIntent]: ...


# ===========================================================================
# Writer.
# ===========================================================================


class ArchitectureIntentWriter(Protocol):
    def declare_intent(
        self, intent: ArchitectureIntent, scope: TenantScope
    ) -> None: ...

    def declare_boundary(
        self, boundary: ArchitectureBoundary, scope: TenantScope
    ) -> None: ...

    def revoke_intent(
        self,
        intent_ref: ArchitectureIntentRef,
        reason: str,
        scope: TenantScope,
    ) -> None: ...


# ===========================================================================
# IntentEnforcer — the load-bearing surface (Amendment §E).
# ===========================================================================


class IntentEnforcer(Protocol):
    """Enforcement surface. Autonomous coding workflows + cognitive-loop
    planning consult these methods BEFORE executing irreversible
    actions.

    Anti-shrink: removing either method requires a ROADMAP scope-
    reduction row.
    """

    def proposed_change_violates_intent(
        self, change: SemanticChangeRef, scope: TenantScope
    ) -> list[IntentViolation]: ...

    def proposed_plan_violates_intent(
        self, plan: PlanRef, scope: TenantScope
    ) -> list[IntentViolation]: ...


# ===========================================================================
# Defaults — skeleton-only, every method raises NotImplementedYet.
# ===========================================================================


_PHASE = "7.6"


class DefaultArchitectureIntentReader:
    def intent_for(self, artifact, scope):
        raise NotImplementedYet(
            "ArchitectureIntentReader.intent_for", phase=_PHASE
        )

    def applicable_constraints(self, artifact, scope):
        raise NotImplementedYet(
            "ArchitectureIntentReader.applicable_constraints", phase=_PHASE
        )

    def boundary_at(self, artifact, scope):
        raise NotImplementedYet(
            "ArchitectureIntentReader.boundary_at", phase=_PHASE
        )

    def all_intents_for_project(self, project_id, scope):
        raise NotImplementedYet(
            "ArchitectureIntentReader.all_intents_for_project",
            phase=_PHASE,
        )


class DefaultArchitectureIntentWriter:
    def declare_intent(self, intent, scope):
        raise NotImplementedYet(
            "ArchitectureIntentWriter.declare_intent", phase=_PHASE
        )

    def declare_boundary(self, boundary, scope):
        raise NotImplementedYet(
            "ArchitectureIntentWriter.declare_boundary", phase=_PHASE
        )

    def revoke_intent(self, intent_ref, reason, scope):
        raise NotImplementedYet(
            "ArchitectureIntentWriter.revoke_intent", phase=_PHASE
        )


class DefaultIntentEnforcer:
    def proposed_change_violates_intent(self, change, scope):
        raise NotImplementedYet(
            "IntentEnforcer.proposed_change_violates_intent",
            phase="6.7",  # approval workflow wires the enforcer
        )

    def proposed_plan_violates_intent(self, plan, scope):
        raise NotImplementedYet(
            "IntentEnforcer.proposed_plan_violates_intent",
            phase="6.7",
        )


__all__ = [
    "ArchitectureIntentReader",
    "ArchitectureIntentWriter",
    "DefaultArchitectureIntentReader",
    "DefaultArchitectureIntentWriter",
    "DefaultIntentEnforcer",
    "IntentEnforcer",
]
