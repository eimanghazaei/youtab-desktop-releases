"""ADR-0049 consolidation engine.

Owns durable consolidation (episodic → semantic and procedural learning),
provenance + confidence + learning-lifecycle recording, and hybrid retrieval.
The skeletal ``app.memory.consolidation`` module is *not* governed or replaced by
this package — this is the durable engine the ADR calls a CP-02 companion.

Public surface:

- Jobs: :func:`run_episodic_to_semantic`, :func:`run_procedural_learning` (and
  their ``*_in_session`` cores for callers that own the transaction).
- Provenance / lifecycle: :func:`record_provenance_edge`, :func:`provenance_for`,
  :func:`record_stage_transition`, :func:`current_stage`.
- Retrieval: :func:`hybrid_recall`.
"""

from __future__ import annotations

from app.memory.consolidation_engine.config import (
    ConsolidationConfig,
    get_consolidation_config,
    reset_consolidation_config,
)
from app.memory.consolidation_engine.jobs import (
    ConsolidationReport,
    consolidate_episodic_to_semantic_in_session,
    consolidate_procedural_in_session,
    run_episodic_to_semantic,
    run_procedural_learning,
)
from app.memory.consolidation_engine.provenance import (
    CrossTenantProvenanceError,
    UnsupportedContractVersionError,
    confidence_from_support,
    current_stage,
    provenance_for,
    record_provenance_edge,
    record_stage_transition,
    source_ids_for,
    stage_history,
)
from app.memory.consolidation_engine.retrieval import (
    ChannelUnavailable,
    RetrievalResult,
    hybrid_recall,
)

__all__ = [
    "ChannelUnavailable",
    "ConsolidationConfig",
    "ConsolidationReport",
    "CrossTenantProvenanceError",
    "RetrievalResult",
    "UnsupportedContractVersionError",
    "confidence_from_support",
    "consolidate_episodic_to_semantic_in_session",
    "consolidate_procedural_in_session",
    "current_stage",
    "get_consolidation_config",
    "hybrid_recall",
    "provenance_for",
    "record_provenance_edge",
    "record_stage_transition",
    "reset_consolidation_config",
    "run_episodic_to_semantic",
    "run_procedural_learning",
    "source_ids_for",
    "stage_history",
]
