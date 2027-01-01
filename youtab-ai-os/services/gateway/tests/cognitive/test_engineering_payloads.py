"""Phase 6.1 Commit 6.1.3 ★ — property tests for the engineering-kind
overlay layer.

Tests cover (per design doc §5.3 + ADR 0008 anti-collapse):

* **Engineering-kind enum invariants:**
  - ``EngineeringMemoryKind`` has exactly 9 values.
  - Values match the canonical 9-string set verbatim.
  - 3-way lockstep: enum ↔ ORM ``ENGINEERING_KINDS`` ↔ migration
    ``_ENGINEERING_KINDS``.

* **Cognitive ↔ engineering namespace disjointness (ADR 0008):**
  - The 8 cognitive-category values and the 9 engineering-kind values
    do not overlap.

* **High-signal preservation:**
  - ``FORCE_PERSIST_KINDS`` is a subset of the engineering-kind value
    set (no orphans).
  - The set contains exactly the 3 continuity-critical kinds.

* **Per-payload validation (parametrised across 9):**
  - All 9 payloads instantiate with minimally valid data.
  - All 9 payloads reject unknown fields (``extra="forbid"`` discipline).
  - All 9 payloads are frozen (immutability lock).

* **Payload-specific constraints:**
  - ``OperationalMemoryPayload.event_kind`` rejects an out-of-list value.
  - ``OperationalMemoryPayload.severity`` accepts the 4-value Literal.
  - ``CausalEventMemoryPayload.relation`` accepts the 5-value Literal.
  - ``CausalEventMemoryPayload.confidence`` bounded to [0.0, 1.0].
  - ``DeploymentMemoryPayload.environment`` rejects an out-of-list value.
  - ``ConstraintHistoryPayload.source`` rejects an out-of-list value.

* **PAYLOAD_FOR_KIND registry:**
  - Every ``EngineeringMemoryKind`` value has a registered payload.
  - No extra entries in the registry.

* **Reserved-Tier-2 stub discipline:**
  - ``FailureMemoryPayload`` exists as a shape — sanity check.
  - Phase 6.1.7 ships the property test that asserts zero writes
    from 6.1 code paths to the stub tables; this commit just shows
    the shape is in place.
"""

from __future__ import annotations

import importlib.util
import pathlib
from datetime import datetime, timezone
from types import ModuleType
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from app.db import cognitive_memory_models as cm
from app.memory.engineering_payloads import (
    FORCE_PERSIST_KINDS,
    PAYLOAD_FOR_KIND,
    ArchitecturalDecisionPayload,
    CausalEventMemoryPayload,
    ConstraintHistoryPayload,
    DeploymentMemoryPayload,
    FailureMemoryPayload,
    HumanPreferenceMemoryPayload,
    OperationalMemoryPayload,
    ReasoningLineagePayload,
    RepositoryMemoryPayload,
)
from app.memory.types import EngineeringMemoryKind, MemoryCategory


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _load_migration_module() -> ModuleType:
    """Load the 0023 migration file as a standalone module."""
    here = pathlib.Path(__file__).resolve()
    gateway_root = here.parents[2]
    migration_path = gateway_root / "alembic" / "versions" / "0023_memory_engine_expansion.py"
    assert migration_path.is_file(), f"missing migration: {migration_path}"
    spec = importlib.util.spec_from_file_location(
        "migration_0023_memory_engine_expansion",
        str(migration_path),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1 — EngineeringMemoryKind enum invariants.
# ---------------------------------------------------------------------------


def test_engineering_kind_enum_has_exactly_9_values() -> None:
    """Anti-collapse: exactly 9 engineering kinds per ADR 0008 + design doc §5."""
    assert len(EngineeringMemoryKind) == 9


def test_engineering_kind_values_match_canonical_set() -> None:
    """The 9 string values match the ADR 0008 spec verbatim."""
    expected = {
        "repository",
        "operational",
        "failure",
        "reasoning_lineage",
        "architectural_decision",
        "deployment",
        "causal_event",
        "human_preference",
        "constraint_history",
    }
    actual = {m.value for m in EngineeringMemoryKind}
    assert actual == expected


def test_three_way_lockstep_enum_orm_migration() -> None:
    """The 9-value set is identical across the enum, the ORM module-level
    tuple, and the migration's underscore-prefixed tuple."""
    enum_values = {m.value for m in EngineeringMemoryKind}
    orm_values = set(cm.ENGINEERING_KINDS)
    migration = _load_migration_module()
    migration_values = set(migration._ENGINEERING_KINDS)
    assert enum_values == orm_values
    assert enum_values == migration_values


# ---------------------------------------------------------------------------
# 2 — Cognitive ↔ engineering namespace disjointness (ADR 0008).
# ---------------------------------------------------------------------------


def test_cognitive_and_engineering_namespaces_are_disjoint() -> None:
    """ADR 0008 anti-collapse: engineering kinds compose ON TOP of
    cognitive categories — they NEVER share string values. A typo
    that introduces an overlap is a doctrinal regression."""
    cognitive = {m.value for m in MemoryCategory}
    engineering = {m.value for m in EngineeringMemoryKind}
    overlap = cognitive & engineering
    assert overlap == set(), f"namespace overlap detected: {overlap}"


# ---------------------------------------------------------------------------
# 3 — High-signal preservation invariants.
# ---------------------------------------------------------------------------


def test_force_persist_kinds_is_subset_of_engineering_kinds() -> None:
    """Every member of FORCE_PERSIST_KINDS must be a valid
    EngineeringMemoryKind value (no orphans)."""
    valid_values = {m.value for m in EngineeringMemoryKind}
    orphans = FORCE_PERSIST_KINDS - valid_values
    assert orphans == set(), f"orphan force-persist kinds: {orphans}"


def test_force_persist_kinds_contains_three_continuity_critical_kinds() -> None:
    """Operator caution 2026-05-16: three engineering kinds are
    continuity-critical."""
    assert FORCE_PERSIST_KINDS == frozenset(
        {
            "architectural_decision",
            "constraint_history",
            "human_preference",
        }
    )


# ---------------------------------------------------------------------------
# 4 — Per-payload instantiation + frozen + extra=forbid (parametrised).
# ---------------------------------------------------------------------------


def _valid_payload_for(payload_cls: type[BaseModel]) -> dict[str, Any]:
    now = _now()
    if payload_cls is RepositoryMemoryPayload:
        return {"repo_id": "repo_x"}
    if payload_cls is OperationalMemoryPayload:
        return {"event_kind": "deploy_complete", "started_at": now}
    if payload_cls is FailureMemoryPayload:
        return {"failure_kind": "bug"}
    if payload_cls is ReasoningLineagePayload:
        return {
            "consumed_memory_ids": ("m_1", "m_2"),
            "produced_action_kind": "draft_summary",
        }
    if payload_cls is ArchitecturalDecisionPayload:
        return {"decision_summary": "Adopt three-axis composition model."}
    if payload_cls is DeploymentMemoryPayload:
        return {
            "deploy_id": "deploy_123",
            "environment": "staging",
            "deployed_at": now,
        }
    if payload_cls is CausalEventMemoryPayload:
        return {
            "cause_event_id": "ev_a",
            "effect_event_id": "ev_b",
            "relation": "caused",
            "confidence": 0.8,
        }
    if payload_cls is HumanPreferenceMemoryPayload:
        return {
            "user_id": "user_alice",
            "engineering_axis": "code_style",
            "value": "2-space indent",
            "confidence": 0.95,
            "observed_at": now,
        }
    if payload_cls is ConstraintHistoryPayload:
        return {
            "constraint_kind": "max_runtime_seconds",
            "new_value": "60",
            "changed_at": now,
            "source": "tenant_policy",
        }
    raise AssertionError(f"unknown payload: {payload_cls}")


_ALL_PAYLOADS: tuple[type[BaseModel], ...] = (
    RepositoryMemoryPayload,
    OperationalMemoryPayload,
    FailureMemoryPayload,
    ReasoningLineagePayload,
    ArchitecturalDecisionPayload,
    DeploymentMemoryPayload,
    CausalEventMemoryPayload,
    HumanPreferenceMemoryPayload,
    ConstraintHistoryPayload,
)


@pytest.mark.parametrize("payload_cls", _ALL_PAYLOADS)
def test_payload_instantiates_with_valid_data(
    payload_cls: type[BaseModel],
) -> None:
    """All 9 payloads MUST accept a minimally valid input."""
    instance = payload_cls(**_valid_payload_for(payload_cls))
    assert instance is not None


@pytest.mark.parametrize("payload_cls", _ALL_PAYLOADS)
def test_payload_rejects_unknown_fields(
    payload_cls: type[BaseModel],
) -> None:
    """``extra='forbid'`` discipline — unknown fields raise."""
    payload = _valid_payload_for(payload_cls)
    payload["definitely_not_a_real_field"] = "value"
    with pytest.raises(ValidationError):
        payload_cls(**payload)


@pytest.mark.parametrize("payload_cls", _ALL_PAYLOADS)
def test_payload_is_frozen(payload_cls: type[BaseModel]) -> None:
    """``frozen=True`` discipline — instances are immutable."""
    instance = payload_cls(**_valid_payload_for(payload_cls))
    with pytest.raises(ValidationError):
        # Pydantic v2 raises ValidationError on attempted attribute set
        # for frozen models.
        for field_name in instance.model_fields_set:
            setattr(instance, field_name, None)
            break


# ---------------------------------------------------------------------------
# 5 — Payload-specific Literal + range constraints.
# ---------------------------------------------------------------------------


def test_operational_event_kind_rejects_invalid_value() -> None:
    now = _now()
    with pytest.raises(ValidationError):
        OperationalMemoryPayload(
            event_kind="not_a_real_event",  # type: ignore[arg-type]
            started_at=now,
        )


@pytest.mark.parametrize("severity", ["info", "warning", "error", "critical"])
def test_operational_severity_accepts_4_value_literal(severity: str) -> None:
    now = _now()
    payload = OperationalMemoryPayload(
        event_kind="incident",
        started_at=now,
        severity=severity,  # type: ignore[arg-type]
    )
    assert payload.severity == severity


@pytest.mark.parametrize(
    "relation",
    ["caused", "enabled", "blocked", "triggered", "preceded"],
)
def test_causal_event_relation_accepts_5_value_literal(relation: str) -> None:
    payload = CausalEventMemoryPayload(
        cause_event_id="ev_a",
        effect_event_id="ev_b",
        relation=relation,  # type: ignore[arg-type]
        confidence=0.5,
    )
    assert payload.relation == relation


@pytest.mark.parametrize("bad_confidence", [-0.1, 1.1, 2.0, -1.0])
def test_causal_event_confidence_rejects_out_of_range(
    bad_confidence: float,
) -> None:
    with pytest.raises(ValidationError):
        CausalEventMemoryPayload(
            cause_event_id="ev_a",
            effect_event_id="ev_b",
            relation="caused",
            confidence=bad_confidence,
        )


def test_deployment_environment_rejects_invalid_value() -> None:
    now = _now()
    with pytest.raises(ValidationError):
        DeploymentMemoryPayload(
            deploy_id="deploy_x",
            environment="not_a_real_env",  # type: ignore[arg-type]
            deployed_at=now,
        )


def test_constraint_history_source_rejects_invalid_value() -> None:
    now = _now()
    with pytest.raises(ValidationError):
        ConstraintHistoryPayload(
            constraint_kind="x",
            new_value="y",
            changed_at=now,
            source="not_a_real_source",  # type: ignore[arg-type]
        )


def test_constraint_history_constraint_kind_stays_str_for_isolated_review() -> None:
    """Operator Q4 (2026-05-16): ``constraint_kind`` stays a plain str
    in this isolated-review commit. A future capability commit may
    tighten to the cognitive ConstraintKind enum."""
    now = _now()
    payload = ConstraintHistoryPayload(
        constraint_kind="arbitrary_string_value",
        new_value="x",
        changed_at=now,
        source="tenant_policy",
    )
    assert isinstance(payload.constraint_kind, str)
    assert payload.constraint_kind == "arbitrary_string_value"


# ---------------------------------------------------------------------------
# 6 — PAYLOAD_FOR_KIND registry completeness.
# ---------------------------------------------------------------------------


def test_payload_for_kind_covers_every_engineering_kind() -> None:
    """Every EngineeringMemoryKind value has a registered payload."""
    registered = set(PAYLOAD_FOR_KIND.keys())
    enum_members = set(EngineeringMemoryKind)
    missing = enum_members - registered
    assert missing == set(), f"engineering kinds missing payload: {missing}"


def test_payload_for_kind_no_extra_entries() -> None:
    """The registry has exactly 9 entries — no orphans."""
    assert len(PAYLOAD_FOR_KIND) == 9


# ---------------------------------------------------------------------------
# 7 — Reserved Tier-2 discipline (shape-only sanity).
# ---------------------------------------------------------------------------


def test_failure_payload_exists_as_shape_only() -> None:
    """FailureMemoryPayload ships as a shape; no production writes
    from Phase 6.1 code (asserted by Phase 6.1.7 property test)."""
    # Sanity: shape instantiates.
    payload = FailureMemoryPayload(failure_kind="bug")
    assert payload.failure_kind == "bug"
    # Sanity: the engineering kind is enumerated (so a future Tier-2
    # writer can dispatch through PAYLOAD_FOR_KIND).
    assert EngineeringMemoryKind.FAILURE in PAYLOAD_FOR_KIND
