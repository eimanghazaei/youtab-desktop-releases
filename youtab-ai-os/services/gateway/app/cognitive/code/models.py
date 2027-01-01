"""Code-cognition shapes — Amendment §A + the 4 general-SE protocol
families from §4.1 + the PLC specialized-extension seam.

Per the operator-locked direction at commit ``216b8ae`` Clarification A
and the addendum 6.0.0.1 framing in §4.1.1:

* The **general-SE substrate** (CodeRetriever, CodeSymbolIndexer,
  RepositoryReasoner, DependencyGraphReader, BuildSystemReader,
  LanguageServerSeam, TypeInferenceReasoner) is the **central** code-
  cognition direction. Shapes for these protocols live in this file as
  first-class top-level shapes.

* The **PLC seam** (PLCSemanticAnnotator, PLCArtifact, PLCAnnotation) is
  a **specialized extension layer that sits on top of the general-SE
  substrate**. PLC shapes are grouped at the bottom of this file with
  an explicit section header — they consume the general-SE shapes
  above; they do not duplicate them.

This file is intentionally large. Adding a shape is a one-line append;
removing one needs a ROADMAP scope-reduction row per the §4.1
anti-shrink invariant.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ===========================================================================
# Granularity + core artifact reference (Amendment §A).
# ===========================================================================


CodeGranularity = Literal[
    "token",
    "symbol",
    "function",
    "file",
    "module",
    "project",
    "monorepo",
    "org",
]
"""Eight granularities at which code can be addressed. Adding a
granularity is a value, not a schema change."""


class CodeArtifactRef(BaseModel):
    """Reference to any addressable code artifact.

    The combination ``(granularity, project_id, path, symbol_id, range,
    revision)`` is the canonical address. Not every field applies at
    every granularity (e.g. ``symbol_id`` is meaningful only at the
    symbol granularity)."""

    model_config = ConfigDict(frozen=True)

    granularity: CodeGranularity
    project_id: str = Field(..., min_length=1, max_length=64)
    path: str | None = Field(default=None, max_length=512)
    symbol_id: str | None = Field(default=None, max_length=128)
    range: tuple[int, int] | None = Field(default=None)
    revision: str | None = Field(default=None, max_length=64)
    """Git SHA / version pointer. None = HEAD."""


# ===========================================================================
# Symbols + edges (Amendment §A).
# ===========================================================================


SymbolKind = Literal[
    "function",
    "class",
    "method",
    "constant",
    "module",
    "type_alias",
    "trait",
    "interface",
    "enum",
    "variant",
    "macro",
    "package",
]


class Symbol(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol_id: str = Field(..., min_length=1, max_length=128)
    kind: SymbolKind
    name: str = Field(..., min_length=1, max_length=256)
    namespace: str = Field(default="", max_length=512)
    declaration_ref: CodeArtifactRef
    signature: str | None = Field(default=None, max_length=2048)
    docstring_ref: CodeArtifactRef | None = None


EdgeKind = Literal[
    "direct",
    "virtual",
    "indirect",
    "dynamic",
    "plc_rung_link",
]
"""Open-ended edge taxonomy. ``plc_rung_link`` lives here as a value,
not a separate enum — per the §4.7 PLC framing, PLC extends the
general-SE substrate."""


class CallGraphEdge(BaseModel):
    model_config = ConfigDict(frozen=True)

    caller_symbol_id: str = Field(..., min_length=1, max_length=128)
    callee_symbol_id: str = Field(..., min_length=1, max_length=128)
    callsite_ref: CodeArtifactRef
    edge_kind: EdgeKind = "direct"


class TypeUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    type_id: str = Field(..., min_length=1, max_length=128)
    used_at_symbol_id: str = Field(..., min_length=1, max_length=128)
    callsite_ref: CodeArtifactRef
    usage_kind: str = Field(..., max_length=32)
    """e.g. ``parameter``, ``return``, ``local``, ``field``, ``generic_arg``."""


class ImportEdge(BaseModel):
    model_config = ConfigDict(frozen=True)

    importer_module_id: str = Field(..., min_length=1, max_length=128)
    imported_module_id: str = Field(..., min_length=1, max_length=128)
    import_kind: str = Field(..., max_length=32)
    """e.g. ``static``, ``dynamic``, ``conditional``, ``re_export``."""


# ===========================================================================
# Edit lineage + test-failure provenance + autonomous-coding checkpoints
# (Amendment §A).
# ===========================================================================


EditLineageStatus = Literal["accepted", "rejected", "reverted"]


class EditLineageRow(BaseModel):
    """One row in the edit-history chain. Phase 7.6 (Project Edit Mode)
    persists these per diff."""

    model_config = ConfigDict(frozen=True)

    diff_hash: str = Field(..., min_length=1, max_length=128)
    parent_diff_hash: str | None = Field(default=None, max_length=128)
    agent_id: str = Field(..., min_length=1, max_length=64)
    run_id: str = Field(..., min_length=1, max_length=64)
    status: EditLineageStatus
    reviewer_id: str | None = Field(default=None, max_length=64)
    test_outcome_ref: str | None = Field(default=None, max_length=128)


class TestFailureProvenance(BaseModel):
    """Traces a test failure to the change set + the eventual fix."""

    model_config = ConfigDict(frozen=True)

    test_id: str = Field(..., min_length=1, max_length=128)
    failing_assertion: str = Field(..., max_length=2048)
    stacktrace_hash: str = Field(..., max_length=128)
    suspected_change_set: tuple[str, ...] = Field(default=())
    """List of diff_hash values implicated."""
    fix_diff_ref: str | None = Field(default=None, max_length=128)


class AutonomousCodingCheckpoint(BaseModel):
    """Long-running autonomous-coding workflow checkpoint shape.

    Per Amendment §A, multi-day refactor / migration workflows have an
    audit-ready checkpoint shape from day one. Extends the
    :class:`PlanCheckpoint` concept from ``cognitive/planning/`` —
    those siblings land in 6.0.8.
    """

    model_config = ConfigDict(frozen=True)

    plan_id: str = Field(..., min_length=1, max_length=64)
    completed_steps: tuple[str, ...] = Field(default=())
    reversible_steps: tuple[str, ...] = Field(default=())
    irreversible_step_pending_approval: str | None = Field(
        default=None, max_length=128
    )
    rollback_strategy: str | None = Field(default=None, max_length=512)


# ===========================================================================
# Retrieval shapes (CodeChunk + CodeHybridQuery).
# ===========================================================================


class CodeChunk(BaseModel):
    """One retrieval hit."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(..., min_length=1, max_length=128)
    artifact_ref: CodeArtifactRef
    content: str = Field(..., max_length=16384)
    score: float = Field(default=0.0)
    """Retrieval composite score (BM25 + dense + structural)."""
    matched_kind: str = Field(default="hybrid", max_length=32)


class CodeHybridQuery(BaseModel):
    """Hybrid retrieval query — combines text + structural facets."""

    model_config = ConfigDict(frozen=True)

    text: str | None = Field(default=None, max_length=4096)
    symbol_id: str | None = Field(default=None, max_length=128)
    caller_symbol_ids: tuple[str, ...] = Field(default=())
    callee_symbol_ids: tuple[str, ...] = Field(default=())
    type_id: str | None = Field(default=None, max_length=128)
    project_id: str | None = Field(default=None, max_length=64)
    granularity: CodeGranularity | None = None
    limit: int = Field(default=20, ge=1, le=200)


# ===========================================================================
# Repository reasoning shapes (Amendment §A).
# ===========================================================================


class ModuleSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    module_ref: CodeArtifactRef
    summary: str = Field(..., max_length=8192)
    key_symbols: tuple[str, ...] = Field(default=())
    external_dependencies: tuple[str, ...] = Field(default=())
    test_coverage_hint: float | None = Field(default=None, ge=0.0, le=1.0)


class RefactorProposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_ref: CodeArtifactRef
    intent: str = Field(..., max_length=1024)
    proposed_diff_summary: str = Field(..., max_length=4096)
    affected_symbols: tuple[str, ...] = Field(default=())
    estimated_blast_radius: int = Field(default=0, ge=0)
    """Approximate count of dependent artifacts that might change."""
    risk_notes: tuple[str, ...] = Field(default=())


class DriftFinding(BaseModel):
    model_config = ConfigDict(frozen=True)

    finding_id: str = Field(..., min_length=1, max_length=128)
    project_ref: CodeArtifactRef
    drift_kind: str = Field(..., max_length=64)
    """e.g. ``abstraction_layer_violation``, ``circular_dependency``,
    ``inconsistent_naming``, ``test_coverage_decline``."""
    severity: str = Field(default="info", max_length=16)
    evidence_refs: tuple[CodeArtifactRef, ...] = Field(default=())
    suggested_remediation: str | None = Field(default=None, max_length=2048)


class CodeChangeRef(BaseModel):
    """Reference to a code change (a diff or set of diffs)."""

    model_config = ConfigDict(frozen=True)

    change_id: str = Field(..., min_length=1, max_length=64)
    diff_hashes: tuple[str, ...] = Field(default=())
    project_id: str = Field(..., min_length=1, max_length=64)
    introduced_at: datetime | None = None


class BlastRadius(BaseModel):
    """Approximate downstream impact of a change."""

    model_config = ConfigDict(frozen=True)

    change_ref: CodeChangeRef
    direct: tuple[str, ...] = Field(default=())
    """Symbol IDs directly affected."""
    transitive: tuple[str, ...] = Field(default=())
    test_targets: tuple[str, ...] = Field(default=())
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


# ===========================================================================
# §4.1 — DependencyGraphReader shapes (addendum 6.0.0.1).
# ===========================================================================


class DependencyClosure(BaseModel):
    model_config = ConfigDict(frozen=True)

    root: CodeArtifactRef
    edges: tuple[ImportEdge, ...] = Field(default=())
    depth_reached: int = Field(default=0, ge=0)
    cycle_detected: bool = False


class DependencyCycle(BaseModel):
    model_config = ConfigDict(frozen=True)

    participants: tuple[str, ...] = Field(default=())
    edge_path: tuple[str, ...] = Field(default=())


PackageDependencyKind = Literal[
    "runtime",
    "dev",
    "test",
    "build",
    "optional",
]


PackageDependencySource = Literal[
    "npm",
    "pip",
    "cargo",
    "maven",
    "gradle",
    "go_modules",
    "nuget",
    "composer",
    "gem",
    "mix",
    "opam",
    "swiftpm",
    "deno",
    "bun",
]


class PackageDependency(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=128)
    version_constraint: str = Field(default="*", max_length=64)
    kind: PackageDependencyKind = "runtime"
    source: PackageDependencySource


RuntimeDependencyKind = Literal[
    "http",
    "grpc",
    "database",
    "message_queue",
    "cache",
    "search_index",
    "object_storage",
    "websocket",
    "smtp",
]


class RuntimeDependency(BaseModel):
    model_config = ConfigDict(frozen=True)

    service_name: str = Field(..., min_length=1, max_length=128)
    endpoint: str = Field(..., min_length=1, max_length=512)
    protocol: str = Field(..., max_length=32)
    kind: RuntimeDependencyKind


# ===========================================================================
# §4.1 — BuildSystemReader shapes (addendum 6.0.0.1).
# ===========================================================================


BuildSystemName = Literal[
    "cargo",
    "npm",
    "yarn",
    "pnpm",
    "pip",
    "poetry",
    "uv",
    "hatch",
    "go_modules",
    "maven",
    "gradle",
    "bazel",
    "cmake",
    "make",
    "mix",
    "sbt",
    "dotnet",
    "swiftpm",
    "bun",
    "deno",
]


class BuildSystemDescriptor(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: BuildSystemName
    version_constraint: str | None = Field(default=None, max_length=64)
    lockfile_present: bool = False
    monorepo_detected: bool = False
    workspace_kind: str | None = Field(default=None, max_length=32)
    """e.g. ``cargo_workspace``, ``npm_workspaces``,
    ``pnpm_workspace``, ``bazel_root``, ``go_workspace``."""


BuildTargetKind = Literal[
    "library",
    "binary",
    "test",
    "benchmark",
    "integration_test",
    "fuzz",
    "example",
    "docker_image",
    "static_asset",
]


class BuildTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_id: str = Field(..., min_length=1, max_length=128)
    name: str = Field(..., min_length=1, max_length=128)
    kind: BuildTargetKind
    artifact_paths: tuple[str, ...] = Field(default=())


class TestTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_id: str = Field(..., min_length=1, max_length=128)
    framework: str = Field(..., max_length=32)
    """e.g. ``pytest``, ``jest``, ``vitest``, ``cargo_test``,
    ``go_test``, ``junit``."""
    runner_command: str = Field(..., max_length=512)
    expected_artifacts: tuple[str, ...] = Field(default=())


class LintTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    linter_name: str = Field(..., max_length=32)
    """e.g. ``ruff``, ``mypy``, ``eslint``, ``clippy``, ``revive``."""
    config_path: str | None = Field(default=None, max_length=256)
    runner_command: str = Field(..., max_length=512)


class WorkspaceLayout(BaseModel):
    model_config = ConfigDict(frozen=True)

    root: str = Field(..., max_length=512)
    packages: tuple[str, ...] = Field(default=())
    workspace_root_kind: str = Field(default="single", max_length=32)


# ===========================================================================
# §4.1 — LanguageServerSeam shapes (addendum 6.0.0.1).
# ===========================================================================


LanguageServerName = Literal[
    "pyright",
    "ruff_lsp",
    "rust_analyzer",
    "gopls",
    "typescript_language_server",
    "tsserver",
    "jdtls",
    "clangd",
    "lua_language_server",
    "kotlin_language_server",
    "solargraph",
    "elixir_ls",
    "ocaml_lsp",
    "swift_language_server",
]


class LanguageServerDescriptor(BaseModel):
    model_config = ConfigDict(frozen=True)

    server_name: LanguageServerName
    language: str = Field(..., max_length=32)
    capabilities: tuple[str, ...] = Field(default=())


class CodePosition(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact: CodeArtifactRef
    line: int = Field(..., ge=0)
    column: int = Field(..., ge=0)


class HoverResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    contents: str = Field(..., max_length=8192)
    range: tuple[int, int] | None = None


class Diagnostic(BaseModel):
    model_config = ConfigDict(frozen=True)

    severity: str = Field(..., max_length=16)
    """e.g. ``error``, ``warning``, ``information``, ``hint``."""
    range: tuple[int, int]
    message: str = Field(..., max_length=2048)
    code: str | None = Field(default=None, max_length=64)
    source: str | None = Field(default=None, max_length=64)


class CodeAction(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str = Field(..., max_length=256)
    kind: str = Field(..., max_length=32)
    """e.g. ``quickfix``, ``refactor.extract``, ``refactor.inline``,
    ``source.organizeImports``."""
    edit_proposal: dict[str, Any] | None = None


class ReferenceLocation(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact: CodeArtifactRef
    range: tuple[int, int]
    context_kind: str = Field(default="reference", max_length=32)


# ===========================================================================
# §4.1 — TypeInferenceReasoner shapes (addendum 6.0.0.1).
# ===========================================================================


TypeKind = Literal[
    "primitive",
    "struct",
    "enum",
    "trait",
    "interface",
    "union",
    "intersection",
    "generic",
    "alias",
    "opaque",
    "tuple",
    "callable",
    "literal",
]


class TypeRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    canonical_name: str = Field(..., min_length=1, max_length=512)
    kind: TypeKind
    generic_params: tuple[str, ...] = Field(default=())


class InferredType(BaseModel):
    """Inference at a position. ``evidence_refs`` points to the
    symbols / assignments / annotations the inference rests on."""

    model_config = ConfigDict(frozen=True)

    type_ref: TypeRef
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_refs: tuple[str, ...] = Field(default=())


class FunctionSignature(BaseModel):
    model_config = ConfigDict(frozen=True)

    parameters: tuple[tuple[str, TypeRef], ...] = Field(default=())
    return_type: TypeRef | None = None
    generic_constraints: tuple[str, ...] = Field(default=())
    is_async: bool = False
    raises: tuple[TypeRef, ...] = Field(default=())
    side_effects: tuple[str, ...] = Field(default=())
    """e.g. ``io``, ``net``, ``filesystem``, ``randomness``."""


class AssignabilityResult(BaseModel):
    """Structured assignability — not a free-text result."""

    model_config = ConfigDict(frozen=True)

    assignable: bool
    narrowing_required: bool = False
    why: str = Field(..., max_length=2048)
    """Structured rationale; downstream consumers parse it, callers do
    not surface raw to end users without rewording."""


# ===========================================================================
# PLC SPECIALIZED EXTENSION (§4.7 PLC framing).
# ===========================================================================
# Per the operator-locked framing at commit 216b8ae and addenda 6.0.0.1 +
# 6.0.0.2: PLC is a specialized extension layer that sits ON TOP of the
# general-SE substrate above. It does NOT define its own retriever /
# indexer / reasoner / dependency-graph / build-system / LSP / type-
# inference — those concerns live in the general-SE protocols. PLC
# extends them via additional enum values (e.g. ``edge_kind="plc_rung_link"``
# on CallGraphEdge above) and adds the artifact-shape + annotation
# shape below.
# ===========================================================================


PLCLanguageKind = Literal["LD", "FBD", "ST", "IL", "SFC"]
"""IEC 61131-3 language family. LD = Ladder Diagram. FBD = Function
Block Diagram. ST = Structured Text. IL = Instruction List. SFC =
Sequential Function Chart."""


PLCVendorDialect = Literal[
    "siemens_s7",
    "allen_bradley_rslogix",
    "schneider_unity",
    "beckhoff_twincat",
    "mitsubishi_gxworks",
    "omron_cxone",
    "plcopen_xml",
]


class PLCArtifact(BaseModel):
    """A PLC programming artifact — the input to
    :class:`PLCSemanticAnnotator`.

    Carries ``schema_version`` so future industrial-customer onboarding
    can bump the schema (with migration) without breaking prior
    consumers. Per Amendment §A: PLC shapes ship in 6.0 to keep the
    door open, not to be perfect.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: int = Field(default=1, ge=1)
    artifact_ref: CodeArtifactRef
    language_kind: PLCLanguageKind
    vendor_dialect: PLCVendorDialect
    scan_cycle_constraints: dict[str, Any] = Field(default_factory=dict)
    """Free-form per-vendor scan-cycle metadata (target cycle time,
    determinism bound, etc.)."""
    safety_integrity_level: str | None = Field(default=None, max_length=8)
    """e.g. ``SIL1`` / ``SIL2`` / ``SIL3`` / ``SIL4`` per IEC 61508."""
    physical_io_signature: tuple[str, ...] = Field(default=())
    """List of physical I/O addresses the artifact reads or writes."""


class PLCAnnotation(BaseModel):
    """Output of :class:`PLCSemanticAnnotator.annotate`."""

    model_config = ConfigDict(frozen=True)

    rung_semantics: dict[str, str] = Field(default_factory=dict)
    scan_order_dependencies: tuple[str, ...] = Field(default=())
    deterministic_timing_envelope: str | None = Field(
        default=None, max_length=128
    )
    safety_constraint_check_outcome: str | None = Field(
        default=None, max_length=128
    )


__all__ = [
    "AssignabilityResult",
    "AutonomousCodingCheckpoint",
    "BlastRadius",
    "BuildSystemDescriptor",
    "BuildSystemName",
    "BuildTarget",
    "BuildTargetKind",
    "CallGraphEdge",
    "CodeAction",
    "CodeArtifactRef",
    "CodeChangeRef",
    "CodeChunk",
    "CodeGranularity",
    "CodeHybridQuery",
    "CodePosition",
    "DependencyClosure",
    "DependencyCycle",
    "Diagnostic",
    "DriftFinding",
    "EdgeKind",
    "EditLineageRow",
    "EditLineageStatus",
    "FunctionSignature",
    "HoverResult",
    "ImportEdge",
    "InferredType",
    "LanguageServerDescriptor",
    "LanguageServerName",
    "LintTarget",
    "ModuleSummary",
    "PLCAnnotation",
    "PLCArtifact",
    "PLCLanguageKind",
    "PLCVendorDialect",
    "PackageDependency",
    "PackageDependencyKind",
    "PackageDependencySource",
    "ReferenceLocation",
    "RefactorProposal",
    "RuntimeDependency",
    "RuntimeDependencyKind",
    "Symbol",
    "SymbolKind",
    "TestFailureProvenance",
    "TestTarget",
    "TypeKind",
    "TypeRef",
    "TypeUsage",
    "WorkspaceLayout",
]
