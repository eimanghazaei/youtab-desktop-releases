# `cognitive/code/` — Amendment §A + 4 SE protocol families + PLC seam

**Status:** **load-bearing**. Full Amendment §A surface ships at Phase
6.0.5. All defaults raise `NotImplementedYet` with phase-pointers; the
protocol surface IS the stability guarantee.

## Framing lock (operator-locked at commit `216b8ae` + addenda 6.0.0.1 + 6.0.0.2)

The CENTRAL coding-intelligence direction is **general software
engineering across the full spectrum of modern programming
ecosystems**. PLC / IEC 61131-3 is a **specialized extension layer that
sits on top of the general-SE substrate** — not a parallel intelligence
track, not a new home for PLC-specific retrievers / indexers / reasoners.

Concretely:

* The seven general-SE protocols (`CodeRetriever`,
  `CodeSymbolIndexer`, `RepositoryReasoner`, `DependencyGraphReader`,
  `BuildSystemReader`, `LanguageServerSeam`, `TypeInferenceReasoner`)
  are complete without the PLC seam.
* The PLC seam (`PLCSemanticAnnotator`) **consumes** the general-SE
  substrate, not replaces it. PLC-specific values land as enum
  extensions on the general-SE shapes (e.g. `edge_kind="plc_rung_link"`
  on `CallGraphEdge`).
* `PLCSemanticUnsupported` is its own exception type to reinforce the
  framing: a vendor without a wired annotator returns this error;
  callers fall back to general-SE reasoning.

## Eight protocols (see `protocols.py`)

| Protocol | Methods | Wired by |
| --- | --- | --- |
| `CodeRetriever` | 6 retrieval methods | Phase 7.6 |
| `CodeSymbolIndexer` | `index_artifact`, `invalidate` | Phase 6.1 |
| `RepositoryReasoner` | 4 reasoning methods | Phase 7.6 |
| `DependencyGraphReader` | 6 graph methods | Phase 7.6 |
| `BuildSystemReader` | 5 build methods | Phase 7.6 |
| `LanguageServerSeam` | 6 LSP methods | Phase 7.6 |
| `TypeInferenceReasoner` | 5 type methods | Phase 7.6 |
| `PLCSemanticAnnotator` | `annotate` | Phase 9 (industrial onboarding) |

Total: **34 protocol methods** across **8 protocols**.

## Shape surface (~30 types)

Covers:

* **Addressing:** `CodeArtifactRef` (8 granularities), `CodePosition`.
* **Symbols + graph:** `Symbol`, `CallGraphEdge`, `TypeUsage`,
  `ImportEdge`, `CodeChunk`, `CodeHybridQuery`.
* **Edit lineage + test provenance:** `EditLineageRow`,
  `TestFailureProvenance`, `AutonomousCodingCheckpoint`.
* **Repository reasoning:** `ModuleSummary`, `RefactorProposal`,
  `DriftFinding`, `CodeChangeRef`, `BlastRadius`.
* **Dependency graph:** `DependencyClosure`, `DependencyCycle`,
  `PackageDependency` (14 sources), `RuntimeDependency` (9 kinds).
* **Build system:** `BuildSystemDescriptor` (20 build systems),
  `BuildTarget`, `TestTarget`, `LintTarget`, `WorkspaceLayout`.
* **LSP seam:** `LanguageServerDescriptor` (14 servers), `HoverResult`,
  `Diagnostic`, `CodeAction`, `ReferenceLocation`.
* **Type inference:** `TypeRef`, `InferredType`, `FunctionSignature`,
  `AssignabilityResult`.
* **PLC specialized:** `PLCArtifact` (5 IEC 61131-3 language kinds × 7
  vendor dialects), `PLCAnnotation`.

## Anti-shrink invariant

Removing any of: `retrieve_by_callers`, `retrieve_by_callees`,
`retrieve_by_type_usage`, `retrieve_hybrid`, `summarise_module`,
`propose_refactor`, `identify_architectural_drift`,
`trace_blast_radius_of_change`, `imports_of`, `imported_by`,
`transitive_closure_of`, `detect_cycles`, `package_dependencies`,
`runtime_dependencies`, `BuildSystemReader.detect`, `build_targets`,
`test_targets`, `lint_targets`, `workspace_layout`,
`LanguageServerSeam.available_servers`, `goto_definition`, `hover`,
`diagnostics`, `code_actions`, `find_references`,
`TypeInferenceReasoner.infer_at_position`, `function_signature`,
`trait_or_protocol_implementors`, `assignability`, `widening_chain`,
`EditLineageRow`, `TestFailureProvenance`, or any field of
`PLCArtifact` requires a ROADMAP scope-reduction row.

## Feature flag

`cognitive_code_indexing_enabled` — per-tenant flag, default `false`.

## What this sibling does NOT do

* Build a real symbol index (Phase 6.1).
* Run real retrieval (Phase 7.6 Project Edit Mode).
* Execute LSP servers (Phase 7.6).
* Annotate real PLC code (industrial-customer phase, not in 6.0.x).
* Elevate PLC into a parallel `cognitive/plc/` module — that requires
  an explicit ROADMAP scope-amendment row + operator sign-off per the
  §4.1.1 framing.
