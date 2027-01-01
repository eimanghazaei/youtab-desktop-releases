"""Phase 6.3.1 — schema property tests for Human Concept Understanding.

Asserts 3-way lockstep across migration 0026 + ORM + Pydantic enums.
"""

from __future__ import annotations

import importlib.util
import pathlib
from types import ModuleType

import pytest

from app.cognitive.concepts.models import GoalProvenance, GoalStatus
from app.db import cognitive_concept_models as ccm


def _load_migration() -> ModuleType:
    here = pathlib.Path(__file__).resolve()
    gateway_root = here.parents[2]
    migration_path = gateway_root / "alembic" / "versions" / "0026_human_concept_understanding.py"
    assert migration_path.is_file(), f"missing migration: {migration_path}"
    spec = importlib.util.spec_from_file_location(
        "migration_0026_human_concept_understanding",
        str(migration_path),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 3-way lockstep for enum sets.
# ---------------------------------------------------------------------------


def test_goal_status_set_matches_orm_and_enum() -> None:
    enum_values = {s.value for s in GoalStatus}
    orm_values = set(ccm.GOAL_STATUSES)
    migration = _load_migration()
    migration_values = set(migration._GOAL_STATUSES)
    assert enum_values == orm_values
    assert enum_values == migration_values
    assert len(enum_values) == 5


def test_goal_provenance_set_matches_orm_and_enum() -> None:
    enum_values = {p.value for p in GoalProvenance}
    orm_values = set(ccm.GOAL_PROVENANCES)
    migration = _load_migration()
    migration_values = set(migration._GOAL_PROVENANCES)
    assert enum_values == orm_values
    assert enum_values == migration_values
    assert len(enum_values) == 3


# ---------------------------------------------------------------------------
# ORM class inventory.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls_name, tablename",
    [
        ("ConceptGoalRow", "concept_goal"),
        ("ConceptTrustScoreRow", "concept_trust_score"),
        ("ConceptDecisionPatternRow", "concept_decision_pattern"),
    ],
)
def test_orm_class_exists_and_tablename(cls_name: str, tablename: str) -> None:
    assert hasattr(ccm, cls_name)
    cls = getattr(ccm, cls_name)
    assert cls.__tablename__ == tablename


# ---------------------------------------------------------------------------
# Migration revision metadata.
# ---------------------------------------------------------------------------


def test_migration_revision_metadata() -> None:
    migration = _load_migration()
    assert migration.revision == "0026_human_concept_understanding"
    assert migration.down_revision == "0025_cognitive_loop_substrate"
