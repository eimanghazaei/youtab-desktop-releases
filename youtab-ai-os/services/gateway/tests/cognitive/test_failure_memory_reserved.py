"""Phase 6.1.7 — RESERVED Tier-2 discipline property tests.

Doctrine §16.5 + design doc §9 lock the invariant: the three reserved
stub tables (``failure_signature_stub`` / ``recovery_strategy_stub`` /
``regression_signature_stub``) ship as SCHEMA FOUNDATIONS ONLY. No
Phase 6.1 code path writes to them. Activation is held until
validated operational pressure in a future Tier-2 phase, governed by
a superseding ADR.

This file enforces the invariant via static analysis:

* **AST scans** detect ``db.add(SomeStub(...))`` callsites or
  ``FailureMemoryPayload(...)`` constructor calls in source files
  under the protected trees.
* **String scans** detect raw SQL statements like
  ``"INSERT INTO failure_signature_stub"`` in source files.
* **Import scans** detect imports of the reserved ORM classes from
  modules other than the ALLOW-LISTED definer + this test file.

ALLOW-LIST:

* ``app/db/cognitive_memory_models.py`` — defines the ORM classes.
* ``alembic/versions/0023_memory_engine_expansion.py`` — defines the
  tables in the migration.
* ``tests/cognitive/test_failure_memory_reserved.py`` (this file) —
  imports the reserved classes for assertion purposes.

When Tier-2 FailureMemory activates, this test gets superseded by a
new commit + ADR. Until then it must stay green on every PR.
"""

from __future__ import annotations

import ast
import pathlib
import re
from typing import Iterable

import pytest

from app.db.cognitive_memory_models import (
    _RESERVED_TIER_2_CLASSES,
    _RESERVED_TIER_2_TABLE_NAMES,
)


# ---------------------------------------------------------------------------
# Resolve repo + protected source trees + allow-list once.
# ---------------------------------------------------------------------------


_HERE = pathlib.Path(__file__).resolve()
# tests/cognitive/test_failure_memory_reserved.py
# → gateway root is .parents[2]
_GATEWAY_ROOT = _HERE.parents[2]
_APP_MEMORY = _GATEWAY_ROOT / "app" / "memory"
_COGNITIVE_MEMORY = _GATEWAY_ROOT / "app" / "cognitive" / "memory"
_ORM_DEFINER = _GATEWAY_ROOT / "app" / "db" / "cognitive_memory_models.py"
_MIGRATION = _GATEWAY_ROOT / "alembic" / "versions" / "0023_memory_engine_expansion.py"

_RESERVED_CLASS_NAMES: frozenset[str] = frozenset(cls.__name__ for cls in _RESERVED_TIER_2_CLASSES)

# Modules where importing / referencing the reserved classes IS allowed:
_ALLOW_LISTED_FILES: frozenset[pathlib.Path] = frozenset(
    {
        _ORM_DEFINER.resolve(),
        _MIGRATION.resolve(),
        _HERE,  # this property-test file
    }
)


def _protected_python_files() -> list[pathlib.Path]:
    """Return every .py file under app/memory/ + app/cognitive/memory/
    that is NOT in the allow-list."""
    out: list[pathlib.Path] = []
    for tree in (_APP_MEMORY, _COGNITIVE_MEMORY):
        if not tree.is_dir():
            continue
        for path in tree.rglob("*.py"):
            resolved = path.resolve()
            if resolved in _ALLOW_LISTED_FILES:
                continue
            if "__pycache__" in resolved.parts:
                continue
            out.append(path)
    return sorted(out)


# ---------------------------------------------------------------------------
# 1 — Constants sanity: exactly 3 reserved classes + 3 reserved table names.
# ---------------------------------------------------------------------------


def test_three_reserved_tier_2_classes_enumerated() -> None:
    """Anti-shrink: exactly 3 reserved Tier-2 stub classes per design doc §9."""
    assert len(_RESERVED_TIER_2_CLASSES) == 3


def test_three_reserved_tier_2_table_names_enumerated() -> None:
    """Anti-shrink: exactly 3 reserved table-name strings."""
    assert _RESERVED_TIER_2_TABLE_NAMES == frozenset(
        {
            "failure_signature_stub",
            "recovery_strategy_stub",
            "regression_signature_stub",
        }
    )


def test_reserved_class_names_match_table_names() -> None:
    """The 3 ORM class names map 1:1 to the 3 table-name strings via
    snake-case conversion."""
    expected = {
        "FailureSignatureStub": "failure_signature_stub",
        "RecoveryStrategyStub": "recovery_strategy_stub",
        "RegressionSignatureStub": "regression_signature_stub",
    }
    for cls in _RESERVED_TIER_2_CLASSES:
        assert cls.__name__ in expected
        assert cls.__tablename__ == expected[cls.__name__]


# ---------------------------------------------------------------------------
# 2 — AST scan: no db.add() of a reserved stub class anywhere in the
#     protected trees.
# ---------------------------------------------------------------------------


def _find_reserved_db_add_callsites(
    tree: ast.AST,
) -> list[tuple[int, str]]:
    """Walk an AST and return (lineno, class_name) tuples for any
    expression of the shape ``db.add(SomeReservedClass(...))``."""
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # db.add(...) — function is an Attribute named "add".
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        if func.attr != "add":
            continue
        # Argument is a Call whose func is a Name in the reserved set.
        if not node.args:
            continue
        first_arg = node.args[0]
        if not isinstance(first_arg, ast.Call):
            continue
        called = first_arg.func
        if isinstance(called, ast.Name) and called.id in _RESERVED_CLASS_NAMES:
            hits.append((node.lineno, called.id))
    return hits


def test_no_db_add_with_failure_signature_stub_in_protected_trees() -> None:
    """No source file under app/memory/ or app/cognitive/memory/ calls
    ``db.add(FailureSignatureStub(...))``."""
    violations: list[str] = []
    for path in _protected_python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for lineno, name in _find_reserved_db_add_callsites(tree):
            if name == "FailureSignatureStub":
                violations.append(f"{path}:{lineno} → db.add({name}(...))")
    assert violations == [], (
        "RESERVED Tier-2 write detected (doctrine §16.5 violation):\n  " + "\n  ".join(violations)
    )


def test_no_db_add_with_recovery_strategy_stub_in_protected_trees() -> None:
    """No source file under the protected trees calls
    ``db.add(RecoveryStrategyStub(...))``."""
    violations: list[str] = []
    for path in _protected_python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for lineno, name in _find_reserved_db_add_callsites(tree):
            if name == "RecoveryStrategyStub":
                violations.append(f"{path}:{lineno} → db.add({name}(...))")
    assert violations == [], (
        "RESERVED Tier-2 write detected (doctrine §16.5 violation):\n  " + "\n  ".join(violations)
    )


def test_no_db_add_with_regression_signature_stub_in_protected_trees() -> None:
    """No source file under the protected trees calls
    ``db.add(RegressionSignatureStub(...))``."""
    violations: list[str] = []
    for path in _protected_python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for lineno, name in _find_reserved_db_add_callsites(tree):
            if name == "RegressionSignatureStub":
                violations.append(f"{path}:{lineno} → db.add({name}(...))")
    assert violations == [], (
        "RESERVED Tier-2 write detected (doctrine §16.5 violation):\n  " + "\n  ".join(violations)
    )


# ---------------------------------------------------------------------------
# 3 — String scan: no raw SQL INSERT statements targeting reserved tables.
# ---------------------------------------------------------------------------


_INSERT_RE = re.compile(
    r"insert\s+into\s+(failure_signature_stub|recovery_strategy_stub|regression_signature_stub)\b",
    re.IGNORECASE,
)


def test_no_raw_sql_insert_to_reserved_stub_tables() -> None:
    """No source file under the protected trees contains a raw
    ``INSERT INTO failure_signature_stub`` (or recovery_/regression_)
    string literal.

    Catches the case where a contributor bypasses the ORM and writes
    raw SQL — doctrine §16.5 violation either way."""
    violations: list[str] = []
    for path in _protected_python_files():
        text = path.read_text(encoding="utf-8")
        for match in _INSERT_RE.finditer(text):
            # Locate the line number for the match start.
            lineno = text.count("\n", 0, match.start()) + 1
            violations.append(f"{path}:{lineno} → {match.group(0)!r}")
    assert violations == [], (
        "RESERVED Tier-2 raw-SQL write detected (doctrine §16.5 violation):\n  "
        + "\n  ".join(violations)
    )


# ---------------------------------------------------------------------------
# 4 — AST scan: no FailureMemoryPayload(...) constructor calls in the
#     protected trees. The Pydantic shape exists for future Tier-2 use
#     + tests only.
# ---------------------------------------------------------------------------


def test_failure_memory_payload_never_instantiated_in_protected_trees() -> None:
    """The :class:`FailureMemoryPayload` shape ships from 6.1.3 as a
    reserved schema (per its docstring). Property test asserts no
    runtime instantiation in app/memory/ or app/cognitive/memory/."""
    violations: list[str] = []
    for path in _protected_python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            called = node.func
            if isinstance(called, ast.Name) and called.id == "FailureMemoryPayload":
                violations.append(f"{path}:{node.lineno} → FailureMemoryPayload(...)")
    assert violations == [], (
        "RESERVED Tier-2 payload instantiated in production code "
        "(doctrine §16.5 violation):\n  " + "\n  ".join(violations)
    )


# ---------------------------------------------------------------------------
# 5 — Import scan: reserved ORM classes imported only by the definer
#     + this test file. Anywhere else is a doctrine violation in waiting
#     (even if no write has landed yet — the import signals intent).
# ---------------------------------------------------------------------------


def _find_reserved_imports(tree: ast.AST) -> list[tuple[int, str]]:
    """Return (lineno, imported_name) tuples for any
    ``from app.db.cognitive_memory_models import <ReservedClass>``."""
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module != "app.db.cognitive_memory_models":
            continue
        for alias in node.names:
            if alias.name in _RESERVED_CLASS_NAMES:
                hits.append((node.lineno, alias.name))
    return hits


def test_reserved_stub_classes_imported_only_by_allowlisted_files() -> None:
    """No file under the protected trees imports any of the 3 reserved
    ORM classes from cognitive_memory_models. Catches latent doctrine
    violations BEFORE a write callsite is added."""
    violations: list[str] = []
    for path in _protected_python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for lineno, imported in _find_reserved_imports(tree):
            violations.append(f"{path}:{lineno} → imports {imported}")
    assert violations == [], (
        "RESERVED Tier-2 ORM class imported into protected tree "
        "(doctrine §16.5 latent-violation signal):\n  " + "\n  ".join(violations)
    )


# ---------------------------------------------------------------------------
# 6 — Sanity: the property-test file itself can read the reserved
#     constants (proves the allow-list works for legitimate use).
# ---------------------------------------------------------------------------


def test_reserved_constants_importable_by_property_test() -> None:
    """Confirm the property test itself can introspect the reserved
    constants — proves the allow-list is functional + the constants
    are exposed via the ORM module's public surface."""
    assert isinstance(_RESERVED_TIER_2_CLASSES, frozenset)
    assert isinstance(_RESERVED_TIER_2_TABLE_NAMES, frozenset)
    assert len(_RESERVED_TIER_2_CLASSES) == 3
    assert len(_RESERVED_TIER_2_TABLE_NAMES) == 3
