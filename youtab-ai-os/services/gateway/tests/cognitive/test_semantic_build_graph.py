"""Tests for ``app.cognitive.semantic_build_graph`` — Amendment §D.

Coverage matrix:

* Both protocol defaults conform to their Protocol.
* All 10 protocol methods raise NotImplementedYet(phase="7.6").
* Anti-shrink invariant test asserts:
  - the 4 load-bearing "what-breaks" methods are present;
  - the total method count is exactly 10;
  - every required field on BlastRadius / WhatBreaksReport /
    RollbackChain is present.
* Day-one shapes: 14 NodeKind values, 13 EdgeKind values, 3 graded
  WhatBreaksReport buckets, RollbackStep.reversible field.
* Distinct from cognitive.code.BlastRadius — symbol-only vs
  multi-domain.
"""

from __future__ import annotations

import inspect

import pytest

from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    phase_pointer_raises,
    scope_for_tenant,
)
from app.cognitive.semantic_build_graph import (
    BlastRadius,
    DefaultSemanticBuildGraphReader,
    DefaultSemanticBuildGraphWriter,
    EdgeKind,
    NodeKind,
    RollbackChain,
    RollbackStep,
    SemanticBuildGraphReader,
    SemanticBuildGraphWriter,
    SemanticChangeRef,
    SemanticEdge,
    SemanticNode,
    SemanticNodeRef,
    WhatBreaksReport,
)


SCOPE = scope_for_tenant("tenant_a")


def _node_ref(node_id: str = "n_1") -> SemanticNodeRef:
    return SemanticNodeRef(node_id=node_id, tenant_id="tenant_a")


def _change() -> SemanticChangeRef:
    return SemanticChangeRef(change_id="c_1", tenant_id="tenant_a")


# ---------------------------------------------------------------------------
# Protocol conformance.
# ---------------------------------------------------------------------------


def test_reader_conforms():
    assert_protocol_conforms(DefaultSemanticBuildGraphReader(), SemanticBuildGraphReader)


def test_writer_conforms():
    assert_protocol_conforms(DefaultSemanticBuildGraphWriter(), SemanticBuildGraphWriter)


# ---------------------------------------------------------------------------
# Phase-pointer raises — all 10 methods.
# ---------------------------------------------------------------------------


def test_reader_phase_pointers():
    r = DefaultSemanticBuildGraphReader()
    phase_pointer_raises(lambda: r.nodes_of_kind("p_1", "code_symbol", SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.edges_from(_node_ref(), None, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.edges_to(_node_ref(), None, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.blast_radius_of(_change(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.ci_test_blast_radius(_change(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.rollback_dependency_chain(_change(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.query_what_breaks_if(_change(), SCOPE), phase="7.6")


def test_writer_phase_pointers():
    w = DefaultSemanticBuildGraphWriter()
    node = SemanticNode(
        node_id="n_1",
        kind="code_symbol",
        name="foo",
        project_id="p_1",
        tenant_id="tenant_a",
    )
    edge = SemanticEdge(
        from_node=_node_ref("n_1"),
        to_node=_node_ref("n_2"),
        kind="imports",
    )
    phase_pointer_raises(lambda: w.register_node(node, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: w.register_edge(edge, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: w.invalidate(_node_ref(), SCOPE), phase="7.6")


# ---------------------------------------------------------------------------
# Anti-shrink — the 4 load-bearing "what-breaks" methods.
# ---------------------------------------------------------------------------


LOAD_BEARING_METHODS: tuple[str, ...] = (
    "blast_radius_of",
    "ci_test_blast_radius",
    "rollback_dependency_chain",
    "query_what_breaks_if",
)


@pytest.mark.parametrize("method", LOAD_BEARING_METHODS)
def test_load_bearing_method_present_on_reader_protocol(method):
    """Amendment §D: the 4 "what-breaks" methods cannot be removed."""
    assert hasattr(SemanticBuildGraphReader, method), (
        f"SemanticBuildGraphReader missing load-bearing method "
        f"{method!r}. Removing it requires a ROADMAP scope-reduction "
        f"row per Amendment §D."
    )


@pytest.mark.parametrize("method", LOAD_BEARING_METHODS)
def test_load_bearing_method_present_on_default(method):
    assert hasattr(DefaultSemanticBuildGraphReader(), method)


def test_total_method_count_is_ten():
    """7 reader + 3 writer = 10. A future commit that adds or removes
    a method must update this sentinel."""
    reader_methods = [n for n in vars(DefaultSemanticBuildGraphReader) if not n.startswith("_")]
    writer_methods = [n for n in vars(DefaultSemanticBuildGraphWriter) if not n.startswith("_")]
    assert len(reader_methods) == 7, (
        f"expected 7 reader methods; got {len(reader_methods)}: " f"{sorted(reader_methods)}"
    )
    assert len(writer_methods) == 3, (
        f"expected 3 writer methods; got {len(writer_methods)}: " f"{sorted(writer_methods)}"
    )


# ---------------------------------------------------------------------------
# Anti-shrink — BlastRadius / WhatBreaksReport / RollbackChain fields.
# ---------------------------------------------------------------------------


REQUIRED_BLAST_RADIUS_FIELDS: tuple[str, ...] = (
    "change_ref",
    "direct",
    "transitive",
    "ci_targets",
    "deployment_impacts",
    "schema_impacts",
    "service_impacts",
    "max_depth_reached",
    "confidence_per_finding",
)


REQUIRED_WHAT_BREAKS_FIELDS: tuple[str, ...] = (
    "change_ref",
    "would_break",
    "probably_breaks",
    "possibly_affects",
    "confidence_per_finding",
    "rationale_per_finding",
)


REQUIRED_ROLLBACK_CHAIN_FIELDS: tuple[str, ...] = (
    "change_ref",
    "steps",
    "reversibility_per_step",
    "dependencies_per_step",
    "estimated_blast_radius_per_step",
)


@pytest.mark.parametrize("field", REQUIRED_BLAST_RADIUS_FIELDS)
def test_blast_radius_field_present(field):
    fields = BlastRadius.model_fields
    assert field in fields, (
        f"BlastRadius missing required field {field!r} — " f"Amendment §D anti-shrink invariant."
    )


@pytest.mark.parametrize("field", REQUIRED_WHAT_BREAKS_FIELDS)
def test_what_breaks_report_field_present(field):
    fields = WhatBreaksReport.model_fields
    assert field in fields, f"WhatBreaksReport missing required field {field!r}."


@pytest.mark.parametrize("field", REQUIRED_ROLLBACK_CHAIN_FIELDS)
def test_rollback_chain_field_present(field):
    fields = RollbackChain.model_fields
    assert field in fields, f"RollbackChain missing required field {field!r}."


# ---------------------------------------------------------------------------
# Day-one shapes — 14 NodeKind / 13 EdgeKind / 3 WhatBreaksReport buckets.
# ---------------------------------------------------------------------------


EXPECTED_NODE_KINDS: tuple[str, ...] = (
    "code_symbol",
    "code_module",
    "code_package",
    "deployment_unit",
    "infrastructure_component",
    "schema_table",
    "schema_migration",
    "service_endpoint",
    "agent_role",
    "tool",
    "ci_pipeline_step",
    "test_target",
    "runtime_service",
    "configuration_artifact",
)


EXPECTED_EDGE_KINDS: tuple[str, ...] = (
    "imports",
    "calls",
    "runtime_depends_on",
    "deploys_alongside",
    "schema_modifies",
    "schema_referenced_by",
    "service_calls",
    "agent_invokes_tool",
    "ci_runs",
    "test_covers",
    "owns",
    "configures",
    "supersedes",
)


def test_node_kind_enumeration():
    """All 14 NodeKind values accepted on SemanticNode.kind."""
    for kind in EXPECTED_NODE_KINDS:
        node = SemanticNode(
            node_id=f"n_{kind}",
            kind=kind,
            name="test",
            project_id="p_1",
            tenant_id="tenant_a",
        )
        assert node.kind == kind
    assert len(EXPECTED_NODE_KINDS) == 14


def test_edge_kind_enumeration():
    """All 13 EdgeKind values accepted on SemanticEdge.kind."""
    for kind in EXPECTED_EDGE_KINDS:
        edge = SemanticEdge(
            from_node=_node_ref("n_1"),
            to_node=_node_ref("n_2"),
            kind=kind,
        )
        assert edge.kind == kind
    assert len(EXPECTED_EDGE_KINDS) == 13


def test_what_breaks_report_three_graded_buckets():
    """Amendment §D: graded into 3 confidence buckets."""
    report = WhatBreaksReport(
        change_ref=_change(),
        would_break=(_node_ref("n_will"),),
        probably_breaks=(_node_ref("n_prob"),),
        possibly_affects=(_node_ref("n_pos"),),
        rationale_per_finding={
            "n_will": "static analysis indicates broken import",
            "n_prob": "test failure pattern matches recent regression",
            "n_pos": "downstream service has stale schema reference",
        },
    )
    assert len(report.would_break) == 1
    assert len(report.probably_breaks) == 1
    assert len(report.possibly_affects) == 1


def test_rollback_chain_per_step_reversibility():
    """Amendment §D anti-shrink field: ``reversibility_per_step``."""
    chain = RollbackChain(
        change_ref=_change(),
        steps=(
            RollbackStep(
                step_id="s_1",
                description="revert schema migration",
                target_node=_node_ref("schema_v3"),
                reversible=True,
                estimated_blast_radius_size=12,
            ),
            RollbackStep(
                step_id="s_2",
                description="rollback canary deployment",
                target_node=_node_ref("deploy_canary_v3"),
                reversible=False,  # irreversible step
                dependencies_on_steps=("s_1",),
            ),
        ),
        reversibility_per_step={"s_1": True, "s_2": False},
        dependencies_per_step={"s_2": ("s_1",)},
        estimated_blast_radius_per_step={"s_1": 12, "s_2": 0},
    )
    assert chain.reversibility_per_step["s_2"] is False
    assert chain.dependencies_per_step["s_2"] == ("s_1",)
    assert chain.estimated_blast_radius_per_step["s_1"] == 12


# ---------------------------------------------------------------------------
# Distinct from cognitive.code.BlastRadius.
# ---------------------------------------------------------------------------


def test_blast_radius_is_distinct_from_code_blast_radius():
    """cognitive.code.BlastRadius is symbol-only;
    cognitive.semantic_build_graph.BlastRadius is multi-domain. The
    two shapes live in different modules and have different fields."""
    from app.cognitive.code import BlastRadius as CodeBlastRadius

    code_fields = set(CodeBlastRadius.model_fields)
    graph_fields = set(BlastRadius.model_fields)

    # Graph version has multi-domain fields the code version lacks.
    multi_domain_only = {
        "deployment_impacts",
        "schema_impacts",
        "service_impacts",
        "max_depth_reached",
    }
    assert multi_domain_only.issubset(graph_fields)
    assert multi_domain_only.isdisjoint(code_fields), (
        "code/BlastRadius must NOT carry multi-domain fields — those "
        "live on semantic_build_graph/BlastRadius. The two are "
        "semantically distinct."
    )


# ---------------------------------------------------------------------------
# Graph traversal scope check (tenant boundary at the ref shape).
# ---------------------------------------------------------------------------


def test_semantic_node_ref_carries_tenant_id():
    """Cross-tenant defence is a per-ref carry, not an after-the-fact
    check. SemanticNodeRef.tenant_id is required."""
    with pytest.raises(Exception):
        SemanticNodeRef(node_id="n_1")  # missing tenant_id


def test_change_ref_carries_tenant_id():
    with pytest.raises(Exception):
        SemanticChangeRef(change_id="c_1")  # missing tenant_id


# ---------------------------------------------------------------------------
# Edge declared-or-inferred provenance.
# ---------------------------------------------------------------------------


def test_edge_declaration_provenance():
    """Edge provenance distinguishes declared (e.g. import statement)
    from inferred (static analysis or runtime trace). Required so
    downstream consumers can weigh confidence."""
    for prov in ("declared", "inferred_static", "inferred_runtime"):
        edge = SemanticEdge(
            from_node=_node_ref("n_1"),
            to_node=_node_ref("n_2"),
            kind="calls",
            declared_or_inferred=prov,
        )
        assert edge.declared_or_inferred == prov
