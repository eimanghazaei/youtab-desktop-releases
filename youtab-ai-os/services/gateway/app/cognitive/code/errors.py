"""Errors raised under ``app.cognitive.code``.

Per Amendment §A + addendum 6.0.0.1 (4 SE protocol families), 10 typed
errors covering the code-cognition surface. PLC-specific failures live
under :class:`PLCSemanticUnsupported` to reinforce the framing:
PLC is a specialized extension, not a parallel intelligence track.
"""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveCodeError(CognitiveError):
    """Base for every error raised under ``app.cognitive.code``."""

    error_code: str = "cognitive_code_error"


class CodeIndexingFailed(CognitiveCodeError):
    error_code: str = "cognitive_code_indexing_failed"
    http_status: int | None = 500


class CodeArtifactNotFound(CognitiveCodeError):
    error_code: str = "cognitive_code_artifact_not_found"
    http_status: int | None = 404


class CrossTenantCodeAccess(CognitiveCodeError):
    """Refusal when a caller tries to reach into another tenant's
    indexed code. Mirrors the learning-substrate tenant-boundary
    discipline at the code-retrieval layer."""

    error_code: str = "cognitive_cross_tenant_code_access"
    http_status: int | None = 403


class RepositoryReasoningFailed(CognitiveCodeError):
    """Raised by :class:`RepositoryReasoner` when blast-radius /
    refactor / drift analysis cannot be served."""

    error_code: str = "cognitive_repository_reasoning_failed"
    http_status: int | None = 503


class BuildSystemUnknown(CognitiveCodeError):
    """Raised by :meth:`BuildSystemReader.detect` when the project's
    build system cannot be identified (no recognised marker files /
    no lockfile / no manifest)."""

    error_code: str = "cognitive_build_system_unknown"
    http_status: int | None = 422


class LanguageServerUnavailable(CognitiveCodeError):
    """Raised when no LSP server is wired for the requested language
    or when the wired server is unreachable."""

    error_code: str = "cognitive_language_server_unavailable"
    http_status: int | None = 503


class TypeInferenceUnsupported(CognitiveCodeError):
    """Raised when type inference is requested for a language without
    a wired type-checker."""

    error_code: str = "cognitive_type_inference_unsupported"
    http_status: int | None = 422


class DependencyClosureExceededDepth(CognitiveCodeError):
    """Raised when :meth:`DependencyGraphReader.transitive_closure_of`
    would exceed the requested ``max_depth``. The partial closure is
    available on ``.partial`` for callers that want to continue."""

    error_code: str = "cognitive_dependency_closure_exceeded_depth"
    http_status: int | None = 413

    def __init__(self, max_depth: int, partial: object = None) -> None:
        super().__init__(
            f"dependency closure exceeded max_depth={max_depth}"
        )
        self.max_depth = max_depth
        self.partial = partial


class RuntimeDependencyResolutionFailed(CognitiveCodeError):
    """Raised when :meth:`DependencyGraphReader.runtime_dependencies`
    cannot resolve a service / endpoint dependency. Distinct from
    static (import) dependency resolution failures."""

    error_code: str = "cognitive_runtime_dependency_resolution_failed"
    http_status: int | None = 503


class PLCSemanticUnsupported(CognitiveCodeError):
    """Raised by :class:`PLCSemanticAnnotator` for PLC artefacts whose
    vendor dialect / language kind is not yet covered.

    Distinct exception type to reinforce the operator-locked framing:
    PLC is a specialized extension layer, not a parallel intelligence
    track. A vendor without a wired annotator returns this error;
    callers fall back to general-SE reasoning where possible.
    """

    error_code: str = "cognitive_plc_semantic_unsupported"
    http_status: int | None = 422


__all__ = [
    "BuildSystemUnknown",
    "CodeArtifactNotFound",
    "CodeIndexingFailed",
    "CognitiveCodeError",
    "CrossTenantCodeAccess",
    "DependencyClosureExceededDepth",
    "LanguageServerUnavailable",
    "PLCSemanticUnsupported",
    "RepositoryReasoningFailed",
    "RuntimeDependencyResolutionFailed",
    "TypeInferenceUnsupported",
]
