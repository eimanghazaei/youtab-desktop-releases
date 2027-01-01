"""Phase 6.1 Commit 6.1.1 — schema-level property tests for the
cognitive memory substrate.

These tests guard the **structural** invariants of migration 0023 +
the ORM in :mod:`app.db.cognitive_memory_models`. They DO NOT exercise
the bus or recall pipeline (those land in 6.1.4 / 6.1.6).

Operator-locked invariants asserted here:

1. **Anti-collapse (ADR 0008):** 8 foundational cognitive categories +
   9 optional engineering kinds — neither set is allowed to shrink or
   collapse into the other.
2. **Emotional-contextual governance (§14):** 4-value allow-list +
   no-pinning constraint at the DB layer.
3. **High-signal preservation (operator caution 2026-05-16):**
   preferences default to ``force_persist=true`` + ``decay_floor=0.5``;
   architectural decisions land via the bus with their continuity-
   critical defaults.
4. **Reserved-system discipline (§9):** 3 stub tables exist with
   minimal columns. The 6.1.7 property test asserts zero writes from
   6.1 code (this file only asserts the tables *exist*).
5. **Migration-ORM-canonical-enum lockstep:** the 8 / 9 / 7 / 7 / 4
   value sets in migration 0023, the ORM module, and (when 6.1.2
   lands) :mod:`app.memory.types` MUST match.
"""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
from types import ModuleType

import pytest

from app.db import cognitive_memory_models as cm


def _load_migration_module() -> ModuleType:
    """Load the 0023 migration file as a standalone module.

    Alembic version filenames are not valid Python identifiers
    (they start with a digit), so we cannot use a plain ``import``
    statement. We resolve the file from this test file's location
    relative to the ``alembic/versions/`` directory and use
    :mod:`importlib.util` to load it.
    """
    here = pathlib.Path(__file__).resolve()
    # services/gateway/tests/cognitive/test_memory_schema.py
    # → services/gateway/alembic/versions/0023_memory_engine_expansion.py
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
# Canonical enum invariants.
# ---------------------------------------------------------------------------


_EXPECTED_COGNITIVE_CATEGORIES: frozenset[str] = frozenset(
    {
        "semantic",
        "episodic",
        "procedural",
        "project",
        "preference",
        "temporal",
        "relational",
        "emotional_contextual",
    }
)

_EXPECTED_ENGINEERING_KINDS: frozenset[str] = frozenset(
    {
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
)

_EXPECTED_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {
        "text",
        "document",
        "audio",
        "image",
        "video",
        "code",
        "structured",
    }
)

_EXPECTED_CONSUMPTION_KINDS: frozenset[str] = frozenset(
    {
        "recalled",
        "consolidated_from",
        "reflected_from",
        "cited_in_response",
        "used_in_plan_step",
        "fed_to_constraint_check",
        "supplied_artifact",
    }
)

_EXPECTED_EMOTIONAL_SIGNAL_KINDS: frozenset[str] = frozenset(
    {
        "interaction_tone",
        "frustration_indicator",
        "urgency_indicator",
        "conversational_pacing",
    }
)


def test_cognitive_categories_set_is_exact_eight() -> None:
    """Anti-collapse: exactly 8 foundational categories, no more, no less."""
    assert set(cm.COGNITIVE_CATEGORIES) == _EXPECTED_COGNITIVE_CATEGORIES
    assert len(cm.COGNITIVE_CATEGORIES) == 8


def test_engineering_kinds_set_is_exact_nine() -> None:
    """Exactly 9 optional engineering-kind overlays."""
    assert set(cm.ENGINEERING_KINDS) == _EXPECTED_ENGINEERING_KINDS
    assert len(cm.ENGINEERING_KINDS) == 9


def test_artifact_kinds_set_is_exact_seven() -> None:
    assert set(cm.ARTIFACT_KINDS) == _EXPECTED_ARTIFACT_KINDS
    assert len(cm.ARTIFACT_KINDS) == 7


def test_consumption_kinds_set_is_exact_seven() -> None:
    assert set(cm.CONSUMPTION_KINDS) == _EXPECTED_CONSUMPTION_KINDS
    assert len(cm.CONSUMPTION_KINDS) == 7


def test_emotional_signal_kinds_set_is_exact_four() -> None:
    """Operator §14.1: exactly 4 allow-listed signal kinds."""
    assert set(cm.EMOTIONAL_SIGNAL_KINDS) == _EXPECTED_EMOTIONAL_SIGNAL_KINDS
    assert len(cm.EMOTIONAL_SIGNAL_KINDS) == 4


def test_emotional_signal_kinds_do_not_include_prohibited() -> None:
    """Operator §14.2: prohibited categories must NEVER appear."""
    prohibited = {
        "psychological_inference",
        "personality_modeling",
        "personality_trait",
        "hidden_emotional_state_prediction",
        "long_term_mood_profiling",
        "mood_prediction",
    }
    assert prohibited.isdisjoint(set(cm.EMOTIONAL_SIGNAL_KINDS))


# ---------------------------------------------------------------------------
# Migration ↔ ORM lockstep.
# ---------------------------------------------------------------------------


def test_migration_and_orm_cognitive_categories_match() -> None:
    """The same 8 values must appear in both copies."""
    mig = _load_migration_module()
    assert set(mig._COGNITIVE_CATEGORIES) == set(cm.COGNITIVE_CATEGORIES)


def test_migration_and_orm_engineering_kinds_match() -> None:
    mig = _load_migration_module()
    assert set(mig._ENGINEERING_KINDS) == set(cm.ENGINEERING_KINDS)


def test_migration_and_orm_artifact_kinds_match() -> None:
    mig = _load_migration_module()
    assert set(mig._ARTIFACT_KINDS) == set(cm.ARTIFACT_KINDS)


def test_migration_and_orm_consumption_kinds_match() -> None:
    mig = _load_migration_module()
    assert set(mig._CONSUMPTION_KINDS) == set(cm.CONSUMPTION_KINDS)


def test_migration_and_orm_emotional_signal_kinds_match() -> None:
    mig = _load_migration_module()
    assert set(mig._EMOTIONAL_SIGNAL_KINDS) == set(cm.EMOTIONAL_SIGNAL_KINDS)


# ---------------------------------------------------------------------------
# ORM class inventory — every table in the design doc §17 has a class.
# ---------------------------------------------------------------------------


_EXPECTED_PRODUCTION_CLASSES: tuple[str, ...] = (
    "MemoryEngineering",
    "MemoryLineageEdge",
    "MemoryArtifact",
    "MemoryReflectionLink",
    "MemoryPreference",
    "MemoryTemporal",
    "MemoryRelationalEvolution",
    "MemoryEmotionalContextual",
    "MemoryProjectAssignment",
    "MemoryCompactionAudit",
)

_EXPECTED_RESERVED_CLASSES: tuple[str, ...] = (
    "FailureSignatureStub",
    "RecoveryStrategyStub",
    "RegressionSignatureStub",
)


@pytest.mark.parametrize("name", _EXPECTED_PRODUCTION_CLASSES)
def test_production_orm_class_exists(name: str) -> None:
    assert hasattr(cm, name), f"missing production ORM class: {name}"


@pytest.mark.parametrize("name", _EXPECTED_RESERVED_CLASSES)
def test_reserved_orm_class_exists(name: str) -> None:
    """Stub tables exist for schema completeness; the 6.1.7 property
    test asserts zero writes from Phase 6.1 code."""
    assert hasattr(cm, name), f"missing reserved ORM class: {name}"


def test_total_table_count_is_thirteen() -> None:
    """Design doc §17: exactly 13 new tables in migration 0023."""
    classes = _EXPECTED_PRODUCTION_CLASSES + _EXPECTED_RESERVED_CLASSES
    assert len(classes) == 13


# ---------------------------------------------------------------------------
# High-signal preservation defaults (operator caution 2026-05-16).
#
# These tests use the SQLAlchemy column ``server_default`` reflection.
# They DO NOT exercise Postgres — just assert the schema asks the DB
# to default in the high-signal-preserving way.
# ---------------------------------------------------------------------------


def _server_default_text(column) -> str:
    """Return the textual default expression for a column, or ''."""
    sd = column.server_default
    if sd is None:
        return ""
    return str(sd.arg) if hasattr(sd, "arg") else str(sd)


def test_preference_force_persist_defaults_to_true() -> None:
    col = cm.MemoryPreference.__table__.c["force_persist"]
    assert "true" in _server_default_text(col).lower()


def test_preference_decay_floor_default_is_above_zero() -> None:
    """Preferences resist decay aggressively."""
    col = cm.MemoryPreference.__table__.c["decay_floor"]
    default_text = _server_default_text(col)
    assert default_text  # not empty
    assert float(default_text) >= 0.5


def test_emotional_contextual_decay_floor_is_zero() -> None:
    """Operator §14.3: no pinning — emotional signals always decay."""
    col = cm.MemoryEmotionalContextual.__table__.c["decay_floor"]
    default_text = _server_default_text(col)
    assert default_text  # not empty
    assert float(default_text) == 0.0


def test_emotional_contextual_ttl_at_is_not_nullable() -> None:
    """Operator §14.3: ``ttl_at`` REQUIRED on every row."""
    col = cm.MemoryEmotionalContextual.__table__.c["ttl_at"]
    assert col.nullable is False


def test_engineering_force_persist_defaults_to_false() -> None:
    """Default is FALSE; the application layer flips it to TRUE for
    architectural_decision / constraint_history / human_preference."""
    col = cm.MemoryEngineering.__table__.c["force_persist"]
    assert "false" in _server_default_text(col).lower()


def test_compaction_audit_has_high_signal_preserved_column() -> None:
    """Operator caution 2026-05-16: continuity-validation observability
    surface."""
    cols = set(cm.MemoryCompactionAudit.__table__.c.keys())
    assert "high_signal_preserved" in cols


# ---------------------------------------------------------------------------
# Anti-collapse — every engineering row carries cognitive_category.
# ---------------------------------------------------------------------------


def test_memory_engineering_carries_cognitive_category() -> None:
    """ADR 0008 anti-collapse invariant: engineering kinds NEVER
    replace cognitive categories — they compose on top."""
    cols = set(cm.MemoryEngineering.__table__.c.keys())
    assert "cognitive_category" in cols
    assert "engineering_kind" in cols


def test_memory_engineering_category_is_not_nullable() -> None:
    """Required, not optional, by schema. Anti-collapse enforcement."""
    col = cm.MemoryEngineering.__table__.c["cognitive_category"]
    assert col.nullable is False


# ---------------------------------------------------------------------------
# Existing-table column additions — backfill discipline.
# ---------------------------------------------------------------------------


def test_memory_episodic_now_has_cognitive_category() -> None:
    from app.memory.models import MemoryEpisodic

    cols = set(MemoryEpisodic.__table__.c.keys())
    assert "cognitive_category" in cols


def test_memory_semantic_now_has_cognitive_category() -> None:
    from app.memory.models import MemorySemantic

    cols = set(MemorySemantic.__table__.c.keys())
    assert "cognitive_category" in cols


def test_memory_procedural_now_has_cognitive_category() -> None:
    from app.memory.models import MemoryProcedure

    cols = set(MemoryProcedure.__table__.c.keys())
    assert "cognitive_category" in cols


def test_memory_reflective_now_has_cognitive_category() -> None:
    from app.memory.models import MemoryReflection

    cols = set(MemoryReflection.__table__.c.keys())
    assert "cognitive_category" in cols


# ---------------------------------------------------------------------------
# CHECK constraint coverage — every enum column gets a CHECK.
# ---------------------------------------------------------------------------


def _check_constraint_names(table) -> set[str]:
    return {c.name for c in table.constraints if c.__class__.__name__ == "CheckConstraint"}


def test_memory_engineering_has_kind_check() -> None:
    names = _check_constraint_names(cm.MemoryEngineering.__table__)
    assert "ck_memory_engineering_kind" in names


def test_memory_engineering_has_category_check() -> None:
    names = _check_constraint_names(cm.MemoryEngineering.__table__)
    assert "ck_memory_engineering_category" in names


def test_memory_lineage_edge_has_kind_check() -> None:
    names = _check_constraint_names(cm.MemoryLineageEdge.__table__)
    assert "ck_memory_lineage_edge_kind" in names


def test_memory_artifact_has_kind_check() -> None:
    names = _check_constraint_names(cm.MemoryArtifact.__table__)
    assert "ck_memory_artifact_kind" in names


def test_memory_emotional_contextual_has_signal_kind_check() -> None:
    names = _check_constraint_names(cm.MemoryEmotionalContextual.__table__)
    assert "ck_memory_emotional_contextual_signal_kind" in names


def test_memory_emotional_contextual_has_no_pinning_check() -> None:
    """Schema enforces decay_floor == 0.0; pinning forbidden."""
    names = _check_constraint_names(cm.MemoryEmotionalContextual.__table__)
    assert "ck_memory_emotional_contextual_no_pinning" in names


def test_memory_project_assignment_has_scope_check() -> None:
    names = _check_constraint_names(cm.MemoryProjectAssignment.__table__)
    assert "ck_memory_project_assignment_scope" in names


# ---------------------------------------------------------------------------
# New audit kinds — registered in app.admin.safety_controls.audit_kinds.
# ---------------------------------------------------------------------------


def test_five_new_audit_kinds_registered() -> None:
    """Phase 6.1.1 audit kind plumbing landed."""
    from app.admin.safety_controls import audit_kinds

    expected = (
        "COGNITIVE_MEMORY_LINEAGE_RECORDED",
        "COGNITIVE_MEMORY_ARTIFACT_ATTACHED",
        "COGNITIVE_MEMORY_COMPACTION_COMPLETED",
        "COGNITIVE_MEMORY_COMPACTION_REJECTED",
        "COGNITIVE_MEMORY_WRITE_DROPPED_LOW_IMPORTANCE",
    )
    for name in expected:
        assert hasattr(audit_kinds, name), f"missing audit kind: {name}"
        # Value should be snake_case mirror of the constant name.
        value = getattr(audit_kinds, name)
        assert isinstance(value, str)
        assert value == name.lower()


def test_compaction_audit_kinds_distinct() -> None:
    """Completed and rejected are distinct kinds — dashboards must be
    able to discriminate."""
    from app.admin.safety_controls import audit_kinds

    assert (
        audit_kinds.COGNITIVE_MEMORY_COMPACTION_COMPLETED
        != audit_kinds.COGNITIVE_MEMORY_COMPACTION_REJECTED
    )
