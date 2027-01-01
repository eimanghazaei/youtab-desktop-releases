"""Structural checks for additive linked-Memory enforcement."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "alembic/versions/0097_linked_memory_rls.py"
SPEC = importlib.util.spec_from_file_location("migration_0097", PATH)
assert SPEC and SPEC.loader
MIGRATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MIGRATION)


def test_revision_is_additive_after_principal_rls():
    assert MIGRATION.revision == "0097_linked_memory_rls"
    assert MIGRATION.down_revision == "0096_principal_memory_rls"


def test_parent_kind_map_is_closed_and_canonical():
    assert MIGRATION._CANONICAL_KINDS == {
        "episodic": "memory_episodic",
        "reflective": "memory_reflective",
        "short_term": "memory_short_term",
        "semantic": "memory_semantic",
        "procedural": "memory_procedural",
    }


def test_downgrade_has_a_live_data_refusal_contract():
    assert "0097 downgrade refused: protected linked Memory exists" in PATH.read_text()
