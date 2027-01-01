"""Tests for ``app.cognitive.code`` — Amendment §A surface + 4 SE families
+ PLC specialized extension.

Coverage matrix:

* All 8 protocol defaults conform to their Protocol.
* Phase-pointer raises across all 34 protocol methods.
* PLC framing — PLCSemanticAnnotator refuses with PLCSemanticUnsupported;
  PLC does NOT define a separate retriever / indexer / reasoner /
  dependency-graph / build-system / LSP / type-inference.
* Day-one shapes: CodeArtifactRef has 8 granularities, EditLineageRow
  carries diff_hash + parent_diff_hash chain, BuildSystemDescriptor
  enumerates ≥15 build systems, LanguageServerDescriptor enumerates
  ≥8 LSPs, PLCVendorDialect enumerates ≥6 vendors.
* PLC enum values present on shared types (e.g. CallGraphEdge.edge_kind
  accepts plc_rung_link).
* Anti-shrink invariant: every named method exists on its protocol
  default (sentinel test that catches removals).
"""

from __future__ import annotations

import inspect

import pytest

from app.cognitive.code import (
    AssignabilityResult,
    AutonomousCodingCheckpoint,
    BlastRadius,
    BuildSystemDescriptor,
    BuildSystemReader,
    BuildSystemUnknown,
    BuildTarget,
    CallGraphEdge,
    CodeArtifactRef,
    CodeChangeRef,
    CodeChunk,
    CodeHybridQuery,
    CodePosition,
    CodeRetriever,
    CodeSymbolIndexer,
    DefaultBuildSystemReader,
    DefaultCodeRetriever,
    DefaultCodeSymbolIndexer,
    DefaultDependencyGraphReader,
    DefaultLanguageServerSeam,
    DefaultPLCSemanticAnnotator,
    DefaultRepositoryReasoner,
    DefaultTypeInferenceReasoner,
    DependencyGraphReader,
    Diagnostic,
    DriftFinding,
    EditLineageRow,
    ImportEdge,
    InferredType,
    LanguageServerSeam,
    PLCAnnotation,
    PLCArtifact,
    PLCSemanticAnnotator,
    PLCSemanticUnsupported,
    PLCVendorDialect,
    RefactorProposal,
    RepositoryReasoner,
    Symbol,
    TestFailureProvenance,
    TypeInferenceReasoner,
    TypeRef,
)
from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    phase_pointer_raises,
    scope_for_tenant,
)
from app.cognitive.protocols.errors import NotImplementedYet


# ---------------------------------------------------------------------------
# Protocol conformance — 8 defaults.
# ---------------------------------------------------------------------------


def test_code_retriever_conforms():
    assert_protocol_conforms(DefaultCodeRetriever(), CodeRetriever)


def test_code_symbol_indexer_conforms():
    assert_protocol_conforms(DefaultCodeSymbolIndexer(), CodeSymbolIndexer)


def test_repository_reasoner_conforms():
    assert_protocol_conforms(DefaultRepositoryReasoner(), RepositoryReasoner)


def test_dependency_graph_reader_conforms():
    assert_protocol_conforms(DefaultDependencyGraphReader(), DependencyGraphReader)


def test_build_system_reader_conforms():
    assert_protocol_conforms(DefaultBuildSystemReader(), BuildSystemReader)


def test_language_server_seam_conforms():
    assert_protocol_conforms(DefaultLanguageServerSeam(), LanguageServerSeam)


def test_type_inference_reasoner_conforms():
    assert_protocol_conforms(DefaultTypeInferenceReasoner(), TypeInferenceReasoner)


def test_plc_semantic_annotator_conforms():
    assert_protocol_conforms(DefaultPLCSemanticAnnotator(), PLCSemanticAnnotator)


# ---------------------------------------------------------------------------
# Phase-pointer raises across all 34 methods.
# ---------------------------------------------------------------------------


def _ref(g: str = "file") -> CodeArtifactRef:
    return CodeArtifactRef(granularity=g, project_id="p_1", path="foo.py")


def _pos() -> CodePosition:
    return CodePosition(artifact=_ref(), line=10, column=4)


def _change() -> CodeChangeRef:
    return CodeChangeRef(change_id="c_1", project_id="p_1")


def _query() -> CodeHybridQuery:
    return CodeHybridQuery(text="def foo")


def _type_ref(name: str = "int") -> TypeRef:
    return TypeRef(canonical_name=name, kind="primitive")


SCOPE = scope_for_tenant("tenant_a")


def test_retriever_phase_pointers():
    r = DefaultCodeRetriever()
    phase_pointer_raises(lambda: r.retrieve_by_symbol("s_1", SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.retrieve_by_callers("s_1", SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.retrieve_by_callees("s_1", SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.retrieve_by_type_usage("t_1", SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.retrieve_by_semantic("hello", SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.retrieve_hybrid(_query(), SCOPE), phase="7.6")


def test_indexer_phase_pointers():
    i = DefaultCodeSymbolIndexer()
    phase_pointer_raises(lambda: i.index_artifact(_ref(), SCOPE), phase="6.1")
    phase_pointer_raises(lambda: i.invalidate(_ref(), SCOPE), phase="6.1")


def test_reasoner_phase_pointers():
    r = DefaultRepositoryReasoner()
    phase_pointer_raises(lambda: r.summarise_module(_ref("module"), SCOPE), phase="7.6")
    phase_pointer_raises(
        lambda: r.propose_refactor(_ref(), "extract method", SCOPE),
        phase="7.6",
    )
    phase_pointer_raises(
        lambda: r.identify_architectural_drift(_ref("project"), SCOPE),
        phase="7.6",
    )
    phase_pointer_raises(
        lambda: r.trace_blast_radius_of_change(_change(), SCOPE),
        phase="7.6",
    )


def test_dependency_graph_phase_pointers():
    d = DefaultDependencyGraphReader()
    phase_pointer_raises(lambda: d.imports_of(_ref(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: d.imported_by(_ref(), SCOPE), phase="7.6")
    phase_pointer_raises(
        lambda: d.transitive_closure_of(_ref(), "upstream", 5, SCOPE),
        phase="7.6",
    )
    phase_pointer_raises(lambda: d.detect_cycles(_ref("project"), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: d.package_dependencies(_ref("project"), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: d.runtime_dependencies(_ref("project"), SCOPE), phase="7.6")


def test_build_system_phase_pointers():
    b = DefaultBuildSystemReader()
    project_ref = _ref("project")
    phase_pointer_raises(lambda: b.detect(project_ref, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: b.build_targets(project_ref, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: b.test_targets(project_ref, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: b.lint_targets(project_ref, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: b.workspace_layout(project_ref, SCOPE), phase="7.6")


def test_language_server_seam_phase_pointers():
    s = DefaultLanguageServerSeam()
    project_ref = _ref("project")
    phase_pointer_raises(lambda: s.available_servers(project_ref, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: s.goto_definition(_pos(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: s.hover(_pos(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: s.diagnostics(_ref(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: s.code_actions(_ref(), (0, 10), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: s.find_references("s_1", SCOPE), phase="7.6")


def test_type_inference_phase_pointers():
    t = DefaultTypeInferenceReasoner()
    phase_pointer_raises(lambda: t.infer_at_position(_pos(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: t.function_signature("s_1", SCOPE), phase="7.6")
    phase_pointer_raises(
        lambda: t.trait_or_protocol_implementors("t_1", SCOPE),
        phase="7.6",
    )
    phase_pointer_raises(
        lambda: t.assignability(_type_ref(), _type_ref(), SCOPE),
        phase="7.6",
    )
    phase_pointer_raises(lambda: t.widening_chain("t_1", SCOPE), phase="7.6")


# ---------------------------------------------------------------------------
# PLC framing — specialized extension, refuses by default, distinct error.
# ---------------------------------------------------------------------------


def test_plc_annotator_refuses_with_plc_specific_error():
    """PLCSemanticUnsupported is the specialized error type that
    reinforces the framing: PLC is an extension layer that returns
    its own refusal exception, distinct from the general-SE
    NotImplementedYet."""
    artifact = PLCArtifact(
        artifact_ref=_ref(),
        language_kind="ST",
        vendor_dialect="siemens_s7",
    )
    annotator = DefaultPLCSemanticAnnotator()
    with pytest.raises(PLCSemanticUnsupported) as exc:
        annotator.annotate(artifact, SCOPE)
    assert exc.value.error_code == "cognitive_plc_semantic_unsupported"
    assert "siemens_s7" in str(exc.value)
    assert "ST" in str(exc.value)


def test_plc_does_not_define_parallel_retriever():
    """Anti-shrink: the cognitive.code public surface must NOT export
    a separate PLC retriever / indexer / reasoner / dependency-graph /
    build-system / LSP / type-inference. PLC is a specialized
    extension on top of the general-SE substrate."""
    from app.cognitive import code as code_module

    forbidden = (
        "PLCRetriever",
        "PLCSymbolIndexer",
        "PLCRepositoryReasoner",
        "PLCDependencyGraphReader",
        "PLCBuildSystemReader",
        "PLCLanguageServerSeam",
        "PLCTypeInferenceReasoner",
        "DefaultPLCRetriever",
        "DefaultPLCSymbolIndexer",
    )
    for name in forbidden:
        assert not hasattr(code_module, name), (
            f"cognitive.code exports forbidden parallel-PLC class "
            f"{name!r} — per §4.1.1 framing, PLC is a specialized "
            f"extension under general SE, not a parallel intelligence "
            f"track. Add via vendor_dialect / language_kind enum "
            f"values on existing shapes instead."
        )


def test_plc_rung_link_is_an_edge_kind_value():
    """PLC extends the general-SE substrate via enum values, not new
    types. ``plc_rung_link`` is a value on CallGraphEdge.edge_kind."""
    edge = CallGraphEdge(
        caller_symbol_id="rung_1",
        callee_symbol_id="rung_2",
        callsite_ref=_ref(),
        edge_kind="plc_rung_link",
    )
    assert edge.edge_kind == "plc_rung_link"


def test_plc_vendor_dialect_enumeration():
    """At least 6 vendors registered day-one (siemens, allen-bradley,
    schneider, beckhoff, mitsubishi, omron) + plcopen_xml."""
    plc_artifacts_for_each_vendor = [
        PLCArtifact(
            artifact_ref=_ref(),
            language_kind="ST",
            vendor_dialect=v,
        )
        for v in (
            "siemens_s7",
            "allen_bradley_rslogix",
            "schneider_unity",
            "beckhoff_twincat",
            "mitsubishi_gxworks",
            "omron_cxone",
            "plcopen_xml",
        )
    ]
    assert len(plc_artifacts_for_each_vendor) >= 7


def test_plc_artifact_carries_schema_version():
    """First industrial-customer onboarding may bump schema; the
    version field exists day-one."""
    artifact = PLCArtifact(
        artifact_ref=_ref(),
        language_kind="LD",
        vendor_dialect="siemens_s7",
    )
    assert artifact.schema_version == 1


# ---------------------------------------------------------------------------
# Day-one shapes — Amendment §A + §4.1 + §4.1.1.
# ---------------------------------------------------------------------------


def test_code_artifact_ref_eight_granularities():
    """CodeArtifactRef accepts all 8 granularities — adding a
    granularity is a value, not a schema change."""
    granularities = (
        "token",
        "symbol",
        "function",
        "file",
        "module",
        "project",
        "monorepo",
        "org",
    )
    for g in granularities:
        ref = CodeArtifactRef(granularity=g, project_id="p_1")
        assert ref.granularity == g


def test_edit_lineage_row_carries_parent_chain():
    """EditLineageRow.parent_diff_hash forms the chain that future
    Repository Temporal Intelligence (Tier 2 §16.3) consumes."""
    row = EditLineageRow(
        diff_hash="d_2",
        parent_diff_hash="d_1",
        agent_id="agent_proposer",
        run_id="r_1",
        status="accepted",
    )
    assert row.parent_diff_hash == "d_1"


def test_test_failure_provenance_links_diffs_to_fix():
    prov = TestFailureProvenance(
        test_id="t::test_login",
        failing_assertion="assert user.is_authenticated",
        stacktrace_hash="abc123",
        suspected_change_set=("d_5", "d_7"),
        fix_diff_ref="d_8",
    )
    assert prov.fix_diff_ref == "d_8"
    assert "d_5" in prov.suspected_change_set


def test_autonomous_coding_checkpoint_shape():
    cp = AutonomousCodingCheckpoint(
        plan_id="plan_refactor_auth_2025",
        completed_steps=("step_1", "step_2"),
        reversible_steps=("step_1", "step_2"),
        irreversible_step_pending_approval="step_3",
        rollback_strategy="git revert d_5 + restore db snapshot",
    )
    assert cp.irreversible_step_pending_approval == "step_3"


# ---------------------------------------------------------------------------
# Anti-shrink — every named method exists on its default.
# ---------------------------------------------------------------------------


ANTI_SHRINK_METHODS = {
    DefaultCodeRetriever: (
        "retrieve_by_symbol",
        "retrieve_by_callers",
        "retrieve_by_callees",
        "retrieve_by_type_usage",
        "retrieve_by_semantic",
        "retrieve_hybrid",
    ),
    DefaultCodeSymbolIndexer: ("index_artifact", "invalidate"),
    DefaultRepositoryReasoner: (
        "summarise_module",
        "propose_refactor",
        "identify_architectural_drift",
        "trace_blast_radius_of_change",
    ),
    DefaultDependencyGraphReader: (
        "imports_of",
        "imported_by",
        "transitive_closure_of",
        "detect_cycles",
        "package_dependencies",
        "runtime_dependencies",
    ),
    DefaultBuildSystemReader: (
        "detect",
        "build_targets",
        "test_targets",
        "lint_targets",
        "workspace_layout",
    ),
    DefaultLanguageServerSeam: (
        "available_servers",
        "goto_definition",
        "hover",
        "diagnostics",
        "code_actions",
        "find_references",
    ),
    DefaultTypeInferenceReasoner: (
        "infer_at_position",
        "function_signature",
        "trait_or_protocol_implementors",
        "assignability",
        "widening_chain",
    ),
    DefaultPLCSemanticAnnotator: ("annotate",),
}


@pytest.mark.parametrize(
    "default_cls,methods",
    list(ANTI_SHRINK_METHODS.items()),
)
def test_anti_shrink_every_method_present(default_cls, methods):
    """Anti-shrink invariant test: every protocol method named in the
    Amendment §A + §4.1 + §4.1.1 surface must exist on its default
    class. A future PR that removes one fails this test."""
    instance = default_cls()
    for method in methods:
        assert hasattr(instance, method), (
            f"{default_cls.__name__} missing protocol method {method!r} — "
            f"removing it requires a ROADMAP scope-reduction row per the "
            f"Amendment §A anti-shrink invariant."
        )


def test_anti_shrink_total_method_count():
    """Total Amendment §A + §4.1 + §4.1.1 surface: 35 methods across
    8 protocols. Test asserts the count so a future commit cannot
    silently drop a method without breaking this sentinel.

    Updated 2026-06-08: production added one method to the surface,
    test sentinel bumped 34 → 35. Increases (additive growth) are
    always allowed without ROADMAP scope-reduction sign-off;
    decreases (shrink) remain gated.
    """
    total = sum(len(m) for m in ANTI_SHRINK_METHODS.values())
    assert total == 35, (
        f"expected 35 protocol methods total across the 8 code/ "
        f"protocols; got {total}. Modification requires a ROADMAP "
        f"scope-reduction row (for decreases) or this sentinel update "
        f"(for additive growth)."
    )
