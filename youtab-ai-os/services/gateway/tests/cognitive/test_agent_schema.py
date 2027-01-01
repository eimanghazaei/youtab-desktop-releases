"""Phase 6.5.1 — schema property tests for Multi-agent roles."""

from __future__ import annotations

import importlib.util
import pathlib
from types import ModuleType

import pytest

from app.cognitive.agents.models import AgentRoleKind
from app.db import cognitive_agent_models as cam


def _load_migration() -> ModuleType:
    here = pathlib.Path(__file__).resolve()
    gateway_root = here.parents[2]
    migration_path = gateway_root / "alembic" / "versions" / "0027_multi_agent_roles.py"
    assert migration_path.is_file(), f"missing migration: {migration_path}"
    spec = importlib.util.spec_from_file_location(
        "migration_0027_multi_agent_roles", str(migration_path)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 3-way lockstep — 11 AgentRoleKind values.
# ---------------------------------------------------------------------------


def test_agent_role_kinds_set_matches_orm_and_enum() -> None:
    enum_values = {k.value for k in AgentRoleKind}
    orm_values = set(cam.AGENT_ROLE_KINDS)
    migration = _load_migration()
    migration_values = set(migration._AGENT_ROLE_KINDS)
    assert enum_values == orm_values
    assert enum_values == migration_values
    assert len(enum_values) == 11


def test_tool_categories_set_matches_orm() -> None:
    migration = _load_migration()
    assert set(cam.TOOL_CATEGORIES) == set(migration._TOOL_CATEGORIES)
    assert len(cam.TOOL_CATEGORIES) == 7
    assert set(cam.TOOL_CATEGORIES) == {
        "file_op",
        "network",
        "shell",
        "model_call",
        "db_op",
        "memory_op",
        "timeline_op",
    }


def test_tool_risk_classes_set_matches_orm() -> None:
    migration = _load_migration()
    assert set(cam.TOOL_RISK_CLASSES) == set(migration._TOOL_RISK_CLASSES)
    assert len(cam.TOOL_RISK_CLASSES) == 3
    assert set(cam.TOOL_RISK_CLASSES) == {"low", "medium", "high"}


# ---------------------------------------------------------------------------
# ORM class inventory.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls_name, tablename",
    [
        ("AgentRoleDefinitionRow", "agent_role_definition"),
        ("AgentToolRegistryRow", "agent_tool_registry"),
    ],
)
def test_orm_class_exists_and_tablename(cls_name: str, tablename: str) -> None:
    assert hasattr(cam, cls_name)
    assert getattr(cam, cls_name).__tablename__ == tablename


def test_migration_revision_metadata() -> None:
    migration = _load_migration()
    assert migration.revision == "0027_multi_agent_roles"
    assert migration.down_revision == "0026_human_concept_understanding"
