"""Phase 6.4.1 — schema property tests for the Cognitive Loop substrate.

Asserts the 3-way lockstep across migration 0025 + ORM
(``cognitive_loop_models.py``) + Pydantic enum
(:class:`app.cognitive.loop.models.LoopStepName`).
"""

from __future__ import annotations

import importlib.util
import pathlib
from types import ModuleType

import pytest
from app.cognitive.loop.models import LoopStepName
from app.db import cognitive_loop_models as clm


def _load_migration() -> ModuleType:
    here = pathlib.Path(__file__).resolve()
    gateway_root = here.parents[2]
    migration_path = gateway_root / "alembic" / "versions" / "0025_cognitive_loop_substrate.py"
    assert migration_path.is_file(), f"missing migration: {migration_path}"
    spec = importlib.util.spec_from_file_location(
        "migration_0025_cognitive_loop_substrate",
        str(migration_path),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_verify_migration() -> ModuleType:
    here = pathlib.Path(__file__).resolve()
    gateway_root = here.parents[2]
    migration_path = gateway_root / "alembic" / "versions" / "0116_verify_loop_step.py"
    assert migration_path.is_file(), f"missing migration: {migration_path}"
    spec = importlib.util.spec_from_file_location(
        "migration_0116_verify_loop_step", str(migration_path)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1 — 3-way lockstep for the 10-value LoopStepName set (0025 base + 0116 verify).
# ---------------------------------------------------------------------------


def test_loop_step_names_set_matches_orm_and_enum() -> None:
    # Effective canonical set is the historical 9 (migration 0025) extended by
    # VERIFY (migration 0116_verify_loop_step). Enum == ORM == effective set.
    enum_values = {s.value for s in LoopStepName}
    orm_values = set(clm.LOOP_STEP_NAMES)
    base_0025 = set(_load_migration()._LOOP_STEP_NAMES)
    verify_migration = _load_verify_migration()
    effective = base_0025 | set(verify_migration._STEP_NAMES_10)
    assert enum_values == orm_values
    assert enum_values == effective
    assert base_0025 | {"verify"} == effective  # 0114 only ADDS verify, never shrinks
    assert len(enum_values) == 10


def test_loop_step_names_canonical_ordering() -> None:
    """The 10 canonical names are stable and in the design-doc order."""
    expected = (
        "prepare_context",
        "retrieve",
        "reason",
        "plan",
        "act",
        "observe",
        "verify",
        "update_memory",
        "reflect",
        "next_step",
    )
    assert expected == clm.LOOP_STEP_NAMES
    # Migration 0025 is frozen at the historical 9-order; VERIFY is appended by
    # 0114 between observe and update_memory, so 0025 equals the 9-subset in order.
    expected_0025 = tuple(n for n in expected if n != "verify")
    migration = _load_migration()
    assert expected_0025 == migration._LOOP_STEP_NAMES
    # 0114 carries the full canonical 10-order.
    assert expected == _load_verify_migration()._STEP_NAMES_10


# ---------------------------------------------------------------------------
# 2 — ORM class inventory.
# ---------------------------------------------------------------------------


def test_loop_checkpoint_row_class_exists() -> None:
    assert hasattr(clm, "LoopCheckpointRow")
    assert clm.LoopCheckpointRow.__tablename__ == "loop_checkpoint"


@pytest.mark.parametrize(
    "column_name",
    [
        "checkpoint_id",
        "tenant_id",
        "iteration_id",
        "current_step",
        "completed_steps",
        "awaiting_approval",
        "captured_at",
        "created_at",
    ],
)
def test_loop_checkpoint_row_has_column(column_name: str) -> None:
    assert hasattr(
        clm.LoopCheckpointRow, column_name
    ), f"LoopCheckpointRow missing column {column_name!r}"


# ---------------------------------------------------------------------------
# 3 — Migration revision metadata.
# ---------------------------------------------------------------------------


def test_migration_revision_metadata() -> None:
    migration = _load_migration()
    assert migration.revision == "0025_cognitive_loop_substrate"
    assert migration.down_revision == "0024_timeline_intelligence_engine"
