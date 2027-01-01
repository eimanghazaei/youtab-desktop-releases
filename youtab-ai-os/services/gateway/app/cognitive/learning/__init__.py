"""``cognitive/learning/`` — Amendment §C 7-plane learning substrate.

This sibling is **load-bearing** per the operator-locked amendment at
addendum 6.0.0.2. The protocol surface here is the mechanism through
which Youtab progressively evolves toward sovereign-native intelligence
per ``LEARNING_AND_TRAINING_DIRECTION.md`` §0 (trajectory framing).

Phase 6.0.3 ships the full protocol surface as no-op defaults with
structural ``TenantLearningBoundary`` precondition on every sink call.
The seven planes:

1. **Memory learning** — :class:`MemoryLearningSink`.
2. **Reflection** — :class:`ReflectionSink` (consumes ``ReflectionRow``
   from :mod:`app.cognitive.reflection`, per Option A).
3. **Behavioural adaptation** — :class:`BehaviouralAdaptationSink`.
4. **Retrieval feedback** — :class:`RetrievalFeedbackSink`.
5. **Evaluation infrastructure hook** — :class:`EvaluationHarnessHook`.
6. **Dataset governance gate** — :class:`DatasetGovernanceGate`.
7. **Fine-tuning pipeline hook** — :class:`FineTuningPipelineHook`.

Every sink:

* Carries the :class:`TenantLearningBoundary` precondition.
* Refuses cross-tenant rows with :class:`CrossTenantLearningLeak`.
* Exposes a :meth:`forget` op for right-to-erasure carry-through.
* Defaults to a no-op implementation with ``sample_rate=0.0`` so
  Phase B / C activation is operator-controlled.
"""
from __future__ import annotations

from app.cognitive.learning.errors import (
    CognitiveLearningError,
    CrossTenantLearningLeak,
    EvaluationDriftRegression,
    FineTuningRefused,
    MissingConsentProvenance,
    PIIInLearningRow,
    SinkUnavailable,
    UngovernedDatasetAssembly,
)
from app.cognitive.learning.models import (
    AcceptanceSignal,
    BehaviouralTelemetryRow,
    BehaviouralTelemetryRowRef,
    ContinualLearningCheckpoint,
    DatasetManifest,
    DatasetRef,
    EvaluationRun,
    FineTuningJobRef,
    FineTuningJobStatus,
    FineTuningRequest,
    MemoryLearningRow,
    MemoryLearningRowRef,
    PLCEvaluationCase,
    ReflectionRowRef,
    RetrievalFeedbackRow,
    RetrievalFeedbackRowRef,
    TenantAdapter,
    TenantAdapterStatus,
    TenantLearningBoundary,
)
from app.cognitive.learning.protocols import (
    BehaviouralAdaptationSink,
    DatasetGovernanceGate,
    DefaultBehaviouralAdaptationSink,
    DefaultDatasetGovernanceGate,
    DefaultEvaluationHarnessHook,
    DefaultFineTuningPipelineHook,
    DefaultMemoryLearningSink,
    DefaultReflectionSink,
    DefaultRetrievalFeedbackSink,
    EvaluationHarnessHook,
    FineTuningPipelineHook,
    MemoryLearningSink,
    ReflectionSink,
    RetrievalFeedbackSink,
)


__all__ = [
    "AcceptanceSignal",
    "BehaviouralAdaptationSink",
    "BehaviouralTelemetryRow",
    "BehaviouralTelemetryRowRef",
    "CognitiveLearningError",
    "ContinualLearningCheckpoint",
    "CrossTenantLearningLeak",
    "DatasetGovernanceGate",
    "DatasetManifest",
    "DatasetRef",
    "DefaultBehaviouralAdaptationSink",
    "DefaultDatasetGovernanceGate",
    "DefaultEvaluationHarnessHook",
    "DefaultFineTuningPipelineHook",
    "DefaultMemoryLearningSink",
    "DefaultReflectionSink",
    "DefaultRetrievalFeedbackSink",
    "EvaluationDriftRegression",
    "EvaluationHarnessHook",
    "EvaluationRun",
    "FineTuningJobRef",
    "FineTuningJobStatus",
    "FineTuningPipelineHook",
    "FineTuningRefused",
    "FineTuningRequest",
    "MemoryLearningRow",
    "MemoryLearningRowRef",
    "MemoryLearningSink",
    "MissingConsentProvenance",
    "PIIInLearningRow",
    "PLCEvaluationCase",
    "ReflectionRowRef",
    "ReflectionSink",
    "RetrievalFeedbackRow",
    "RetrievalFeedbackRowRef",
    "RetrievalFeedbackSink",
    "SinkUnavailable",
    "TenantAdapter",
    "TenantAdapterStatus",
    "TenantLearningBoundary",
    "UngovernedDatasetAssembly",
]
