"""The owner predicate is never applied conditionally.

PR #244 proposed this shape, at three sites in `store.py`:

    if user_id:
        stmt = stmt.where(Model.user_id == user_id)

A falsy owner — `None`, or the empty string its own docstring said the Brain
would pass — drops the predicate entirely and the query returns the
**tenant-wide** pool. Self-signup once put every account in a shared tenant, so
tenant-wide was platform-wide; that is the defect this codebase already paid
for once.

Merged `main` and this branch both apply the predicate unconditionally, and
`user_scope_predicate` treats `None` as the *unowned* scope (`user_id IS NULL`)
rather than as a wildcard. This file exists so #244's shape cannot come back
through a later merge without going red first — it reads the syntax tree, so a
`.where()` nested inside any `if` is caught wherever it sits.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from app.memory import store as store_module
from app.memory.models import MemoryEpisodic
from app.memory.store import user_scope_predicate

STORE = Path(store_module.__file__)

#: Every column whose predicate is an isolation boundary rather than a filter.
OWNER_COLUMNS = ("user_id", "tenant_id")


def _conditional_owner_filters() -> list[str]:
    """`.where(...)` mentioning an owner column, reached only under an `if`."""
    tree = ast.parse(STORE.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        for inner in ast.walk(node):
            if not isinstance(inner, ast.Call):
                continue
            func = inner.func
            if not (isinstance(func, ast.Attribute) and func.attr == "where"):
                continue
            rendered = ast.unparse(inner)
            if any(f".{col}" in rendered for col in OWNER_COLUMNS):
                offenders.append(f"line {inner.lineno}: {rendered[:90]}")
    return offenders


def test_no_owner_predicate_is_applied_conditionally() -> None:
    offenders = _conditional_owner_filters()
    assert not offenders, (
        "an owner predicate is inside a conditional, so a falsy or missing "
        "identity would widen the query to the whole tenant instead of failing "
        f"closed: {offenders}"
    )


def test_a_missing_owner_is_the_unowned_scope_not_a_wildcard() -> None:
    """`None` must compile to `IS NULL`, never to "any user"."""
    rendered = str(user_scope_predicate(MemoryEpisodic, None))
    assert "IS NULL" in rendered.upper(), rendered
    owned = str(user_scope_predicate(MemoryEpisodic, "u-1"))
    assert "IS NULL" not in owned.upper(), owned


def test_the_predicate_cannot_be_omitted_by_forgetting_the_argument() -> None:
    """Omission is a TypeError, not a silently unscoped read."""
    with pytest.raises(TypeError):
        user_scope_predicate(MemoryEpisodic)  # type: ignore[call-arg]
