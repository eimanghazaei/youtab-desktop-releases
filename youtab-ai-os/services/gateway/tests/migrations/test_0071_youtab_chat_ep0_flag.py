from __future__ import annotations

import importlib.util
from pathlib import Path

from app.cognitive.flags_registry import KNOWN_FLAG_NAMES


def _migration():
    path = (
        Path(__file__).resolve().parents[2]
        / "alembic"
        / "versions"
        / "0071_youtab_chat_ep0_flag.py"
    )
    spec = importlib.util.spec_from_file_location("_migration_0071_ep0", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_0071_is_linear_successor_to_current_brain_head():
    migration = _migration()
    assert migration.revision == "0071_youtab_chat_ep0_flag"
    assert migration.down_revision == "0070_simorgh_brain_runtime"


def test_0071_adds_only_ep0_and_matches_registry():
    migration = _migration()
    old = set(migration._OLD_KNOWN_FLAG_NAMES)
    new = set(migration._NEW_KNOWN_FLAG_NAMES)
    assert new - old == {"youtab_chat_ep0_enabled"}
    assert old - new == set()
    assert new == set(KNOWN_FLAG_NAMES)


def test_0071_downgrade_refuses_to_discard_flag_rows():
    source = inspect_source = Path(_migration().__file__).read_text(encoding="utf-8")
    assert "SELECT COUNT(*) FROM cognitive_layer_flags" in source
    assert "remove youtab_chat_ep0_enabled rows" in inspect_source
