"""Code-cognition protocols + skeleton-only defaults.

Eight protocols total — the original Amendment §A trio plus the four
general-SE families from §4.1 plus the specialized PLC annotator.

Phase 6.0.5 defaults raise :class:`NotImplementedYet` with a
phase-pointer that names the wiring phase:

* Symbol indexing, code retrieval, repository reasoning,
  dependency-graph traversal, build-system detection, LSP seam, type
  inference → ``phase="7.6"`` (Project Edit Mode wires the production
  implementations).
* PLC annotation → ``phase="9"`` (industrial-customer onboarding).
"""
from __future__ import annotations

from typing import Protocol

from app.cognitive.code.models import (
    AssignabilityResult,
    BlastRadius,
    BuildSystemDescriptor,
    BuildTarget,
    CallGraphEdge,
    CodeAction,
    CodeArtifactRef,
    CodeChangeRef,
    CodeChunk,
    CodeHybridQuery,
    CodePosition,
    DependencyClosure,
    DependencyCycle,
    Diagnostic,
    DriftFinding,
    FunctionSignature,
    HoverResult,
    ImportEdge,
    InferredType,
    LanguageServerDescriptor,
    LintTarget,
    ModuleSummary,
    PLCAnnotation,
    PLCArtifact,
    PackageDependency,
    ReferenceLocation,
    RefactorProposal,
    RuntimeDependency,
    Symbol,
    TestTarget,
    TypeRef,
    WorkspaceLayout,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope


# ===========================================================================
# Amendment §A — original 3 protocols.
# ===========================================================================


class CodeRetriever(Protocol):
    """Hybrid retrieval: BM25 + dense + structural. Six methods covering
    symbol / caller / callee / type-usage / semantic / hybrid paths."""

    def retrieve_by_symbol(
        self, symbol_id: str, scope: TenantScope
    ) -> list[CodeChunk]: ...
    def retrieve_by_callers(
        self, symbol_id: str, scope: TenantScope
    ) -> list[CodeChunk]: ...
    def retrieve_by_callees(
        self, symbol_id: str, scope: TenantScope
    ) -> list[CodeChunk]: ...
    def retrieve_by_type_usage(
        self, type_id: str, scope: TenantScope
    ) -> list[CodeChunk]: ...
    def retrieve_by_semantic(
        self, query: str, scope: TenantScope, k: int = 20
    ) -> list[CodeChunk]: ...
    def retrieve_hybrid(
        self, query: CodeHybridQuery, scope: TenantScope
    ) -> list[CodeChunk]: ...


class CodeSymbolIndexer(Protocol):
    def index_artifact(
        self, artifact: CodeArtifactRef, scope: TenantScope
    ) -> dict: ...
    def invalidate(
        self, artifact: CodeArtifactRef, scope: TenantScope
    ) -> None: ...


class RepositoryReasoner(Protocol):
    def summarise_module(
        self, module: CodeArtifactRef, scope: TenantScope
    ) -> ModuleSummary: ...
    def propose_refactor(
        self,
        target: CodeArtifactRef,
        intent: str,
        scope: TenantScope,
    ) -> RefactorProposal: ...
    def identify_architectural_drift(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> list[DriftFinding]: ...
    def trace_blast_radius_of_change(
        self, change: CodeChangeRef, scope: TenantScope
    ) -> BlastRadius: ...


# ===========================================================================
# §4.1 — DependencyGraphReader (addendum 6.0.0.1).
# ===========================================================================


class DependencyGraphReader(Protocol):
    def imports_of(
        self, artifact: CodeArtifactRef, scope: TenantScope
    ) -> list[ImportEdge]: ...
    def imported_by(
        self, artifact: CodeArtifactRef, scope: TenantScope
    ) -> list[ImportEdge]: ...
    def transitive_closure_of(
        self,
        artifact: CodeArtifactRef,
        direction: str,
        max_depth: int,
        scope: TenantScope,
    ) -> DependencyClosure: ...
    def detect_cycles(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> list[DependencyCycle]: ...
    def package_dependencies(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> list[PackageDependency]: ...
    def runtime_dependencies(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> list[RuntimeDependency]: ...


# ===========================================================================
# §4.1 — BuildSystemReader (addendum 6.0.0.1).
# ===========================================================================


class BuildSystemReader(Protocol):
    def detect(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> BuildSystemDescriptor: ...
    def build_targets(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> list[BuildTarget]: ...
    def test_targets(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> list[TestTarget]: ...
    def lint_targets(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> list[LintTarget]: ...
    def workspace_layout(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> WorkspaceLayout: ...


# ===========================================================================
# §4.1 — LanguageServerSeam (addendum 6.0.0.1).
# ===========================================================================


class LanguageServerSeam(Protocol):
    def available_servers(
        self, project: CodeArtifactRef, scope: TenantScope
    ) -> list[LanguageServerDescriptor]: ...
    def goto_definition(
        self, position: CodePosition, scope: TenantScope
    ) -> CodeArtifactRef | None: ...
    def hover(
        self, position: CodePosition, scope: TenantScope
    ) -> HoverResult | None: ...
    def diagnostics(
        self, artifact: CodeArtifactRef, scope: TenantScope
    ) -> list[Diagnostic]: ...
    def code_actions(
        self,
        artifact: CodeArtifactRef,
        range: tuple[int, int],
        scope: TenantScope,
    ) -> list[CodeAction]: ...
    def find_references(
        self, symbol_id: str, scope: TenantScope
    ) -> list[ReferenceLocation]: ...


# ===========================================================================
# §4.1 — TypeInferenceReasoner (addendum 6.0.0.1).
# ===========================================================================


class TypeInferenceReasoner(Protocol):
    def infer_at_position(
        self, position: CodePosition, scope: TenantScope
    ) -> InferredType | None: ...
    def function_signature(
        self, symbol_id: str, scope: TenantScope
    ) -> FunctionSignature | None: ...
    def trait_or_protocol_implementors(
        self, type_id: str, scope: TenantScope
    ) -> list[Symbol]: ...
    def assignability(
        self, source: TypeRef, target: TypeRef, scope: TenantScope
    ) -> AssignabilityResult: ...
    def widening_chain(
        self, type_id: str, scope: TenantScope
    ) -> list[TypeRef]: ...


# ===========================================================================
# PLC specialized extension (§4.1.1 PLC framing).
# ===========================================================================


class PLCSemanticAnnotator(Protocol):
    """Specialized extension. Annotates a :class:`PLCArtifact` with
    rung semantics / scan-order dependencies / safety-constraint check
    outcomes. **Does NOT define its own retriever / indexer / reasoner**
    — those concerns live in the general-SE protocols above. PLC code
    is retrieved via :class:`CodeRetriever`, indexed via
    :class:`CodeSymbolIndexer`, and reasoned about via
    :class:`RepositoryReasoner` + this annotator on top.
    """

    def annotate(
        self, artifact: PLCArtifact, scope: TenantScope
    ) -> PLCAnnotation: ...


# ===========================================================================
# Skeleton defaults.
# ===========================================================================


_PHASE_PROJECT_EDIT_MODE = "7.6"
_PHASE_PLC = "9"


class DefaultCodeRetriever:
    def retrieve_by_symbol(self, symbol_id, scope):
        raise NotImplementedYet(
            "CodeRetriever.retrieve_by_symbol",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def retrieve_by_callers(self, symbol_id, scope):
        raise NotImplementedYet(
            "CodeRetriever.retrieve_by_callers",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def retrieve_by_callees(self, symbol_id, scope):
        raise NotImplementedYet(
            "CodeRetriever.retrieve_by_callees",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def retrieve_by_type_usage(self, type_id, scope):
        raise NotImplementedYet(
            "CodeRetriever.retrieve_by_type_usage",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def retrieve_by_semantic(self, query, scope, k=20):
        raise NotImplementedYet(
            "CodeRetriever.retrieve_by_semantic",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def retrieve_hybrid(self, query, scope):
        raise NotImplementedYet(
            "CodeRetriever.retrieve_hybrid",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )


class DefaultCodeSymbolIndexer:
    def index_artifact(self, artifact, scope):
        raise NotImplementedYet(
            "CodeSymbolIndexer.index_artifact",
            phase="6.1",
        )

    def invalidate(self, artifact, scope):
        raise NotImplementedYet(
            "CodeSymbolIndexer.invalidate",
            phase="6.1",
        )


class DefaultRepositoryReasoner:
    def summarise_module(self, module, scope):
        raise NotImplementedYet(
            "RepositoryReasoner.summarise_module",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def propose_refactor(self, target, intent, scope):
        raise NotImplementedYet(
            "RepositoryReasoner.propose_refactor",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def identify_architectural_drift(self, project, scope):
        raise NotImplementedYet(
            "RepositoryReasoner.identify_architectural_drift",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def trace_blast_radius_of_change(self, change, scope):
        raise NotImplementedYet(
            "RepositoryReasoner.trace_blast_radius_of_change",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )


class DefaultDependencyGraphReader:
    def imports_of(self, artifact, scope):
        raise NotImplementedYet(
            "DependencyGraphReader.imports_of",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def imported_by(self, artifact, scope):
        raise NotImplementedYet(
            "DependencyGraphReader.imported_by",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def transitive_closure_of(
        self, artifact, direction, max_depth, scope
    ):
        raise NotImplementedYet(
            "DependencyGraphReader.transitive_closure_of",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def detect_cycles(self, project, scope):
        raise NotImplementedYet(
            "DependencyGraphReader.detect_cycles",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def package_dependencies(self, project, scope):
        raise NotImplementedYet(
            "DependencyGraphReader.package_dependencies",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def runtime_dependencies(self, project, scope):
        raise NotImplementedYet(
            "DependencyGraphReader.runtime_dependencies",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )


class DefaultBuildSystemReader:
    def detect(self, project, scope):
        raise NotImplementedYet(
            "BuildSystemReader.detect", phase=_PHASE_PROJECT_EDIT_MODE
        )

    def build_targets(self, project, scope):
        raise NotImplementedYet(
            "BuildSystemReader.build_targets",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def test_targets(self, project, scope):
        raise NotImplementedYet(
            "BuildSystemReader.test_targets",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def lint_targets(self, project, scope):
        raise NotImplementedYet(
            "BuildSystemReader.lint_targets",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def workspace_layout(self, project, scope):
        raise NotImplementedYet(
            "BuildSystemReader.workspace_layout",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )


class DefaultLanguageServerSeam:
    def available_servers(self, project, scope):
        raise NotImplementedYet(
            "LanguageServerSeam.available_servers",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def goto_definition(self, position, scope):
        raise NotImplementedYet(
            "LanguageServerSeam.goto_definition",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def hover(self, position, scope):
        raise NotImplementedYet(
            "LanguageServerSeam.hover", phase=_PHASE_PROJECT_EDIT_MODE
        )

    def diagnostics(self, artifact, scope):
        raise NotImplementedYet(
            "LanguageServerSeam.diagnostics",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def code_actions(self, artifact, range, scope):
        raise NotImplementedYet(
            "LanguageServerSeam.code_actions",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def find_references(self, symbol_id, scope):
        raise NotImplementedYet(
            "LanguageServerSeam.find_references",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )


class DefaultTypeInferenceReasoner:
    def infer_at_position(self, position, scope):
        raise NotImplementedYet(
            "TypeInferenceReasoner.infer_at_position",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def function_signature(self, symbol_id, scope):
        raise NotImplementedYet(
            "TypeInferenceReasoner.function_signature",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def trait_or_protocol_implementors(self, type_id, scope):
        raise NotImplementedYet(
            "TypeInferenceReasoner.trait_or_protocol_implementors",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def assignability(self, source, target, scope):
        raise NotImplementedYet(
            "TypeInferenceReasoner.assignability",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )

    def widening_chain(self, type_id, scope):
        raise NotImplementedYet(
            "TypeInferenceReasoner.widening_chain",
            phase=_PHASE_PROJECT_EDIT_MODE,
        )


class DefaultPLCSemanticAnnotator:
    """Specialized extension default. Refuses every artifact with
    :class:`PLCSemanticUnsupported` because no vendor annotators are
    wired at Phase 6.0.5. First industrial-customer onboarding wires
    real annotators per the §4.1.1 framing — opens its own phase,
    not part of 6.0.x."""

    def annotate(self, artifact, scope):
        from app.cognitive.code.errors import PLCSemanticUnsupported
        raise PLCSemanticUnsupported(
            f"no annotator wired for vendor_dialect="
            f"{artifact.vendor_dialect!r} language_kind="
            f"{artifact.language_kind!r}"
        )


__all__ = [
    "BuildSystemReader",
    "CodeRetriever",
    "CodeSymbolIndexer",
    "DefaultBuildSystemReader",
    "DefaultCodeRetriever",
    "DefaultCodeSymbolIndexer",
    "DefaultDependencyGraphReader",
    "DefaultLanguageServerSeam",
    "DefaultPLCSemanticAnnotator",
    "DefaultRepositoryReasoner",
    "DefaultTypeInferenceReasoner",
    "DependencyGraphReader",
    "LanguageServerSeam",
    "PLCSemanticAnnotator",
    "RepositoryReasoner",
    "TypeInferenceReasoner",
]
