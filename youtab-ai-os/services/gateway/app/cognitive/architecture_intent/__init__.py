"""``cognitive/architecture_intent/`` — Amendment §E (addendum 6.0.0.2).

**Load-bearing.** Machine-readable architectural intent + non-functional
system philosophy. The platform must understand **why** structure
exists, not only **what** the structure is, to prevent technically-
correct-but-strategically-destructive autonomous modifications.

13 :data:`IntentKind` values registered day-one: sovereign-safe boundary,
air-gap compatible, deterministic-only path, compliance-critical
subsystem, latency-priority component, tenant-isolation-sensitive,
offline-first runtime, safety-critical, audit-required, no external
egress, immutable-after-release, requires-dual-control, financially-
consequential.

Three protocols (per Amendment §E):

* :class:`ArchitectureIntentReader` — query declared intent.
* :class:`ArchitectureIntentWriter` — declare / revoke intent.
* :class:`IntentEnforcer` — the load-bearing enforcement surface.
  Consulted by autonomous coding workflows + cognitive-loop planning
  BEFORE irreversible actions.

Three-tier :data:`IntentViolationSeverity` gradation: ``hard_block``
(approval-workflow hard gate) / ``error`` (operator override required)
/ ``warning`` (surfaces in diff context, no gating).

Anti-shrink invariant per Amendment §E: ``proposed_change_violates_intent``
+ ``proposed_plan_violates_intent`` + ``IntentViolation.violation_severity``
+ every field of :class:`ArchitectureBoundary` cannot be removed.

Imports types from :mod:`app.cognitive.code` (CodeArtifactRef) and
:mod:`app.cognitive.semantic_build_graph` (SemanticChangeRef) per the
capability-graph manifest entry shipped at Commit 6.0.1.
"""
from __future__ import annotations

from app.cognitive.architecture_intent.errors import (
    BoundaryConflict,
    CognitiveArchitectureIntentError,
    CrossTenantIntentAccess,
    IntentNotFound,
    IntentRegistryUnavailable,
    IntentRevocationRefused,
)
from app.cognitive.architecture_intent.models import (
    ArchitectureBoundary,
    ArchitectureIntent,
    ArchitectureIntentRef,
    IntentConstraint,
    IntentKind,
    IntentViolation,
    IntentViolationSeverity,
    PlanRef,
)
from app.cognitive.architecture_intent.protocols import (
    ArchitectureIntentReader,
    ArchitectureIntentWriter,
    DefaultArchitectureIntentReader,
    DefaultArchitectureIntentWriter,
    DefaultIntentEnforcer,
    IntentEnforcer,
)


__all__ = [
    "ArchitectureBoundary",
    "ArchitectureIntent",
    "ArchitectureIntentReader",
    "ArchitectureIntentRef",
    "ArchitectureIntentWriter",
    "BoundaryConflict",
    "CognitiveArchitectureIntentError",
    "CrossTenantIntentAccess",
    "DefaultArchitectureIntentReader",
    "DefaultArchitectureIntentWriter",
    "DefaultIntentEnforcer",
    "IntentConstraint",
    "IntentEnforcer",
    "IntentKind",
    "IntentNotFound",
    "IntentRegistryUnavailable",
    "IntentRevocationRefused",
    "IntentViolation",
    "IntentViolationSeverity",
    "PlanRef",
]
