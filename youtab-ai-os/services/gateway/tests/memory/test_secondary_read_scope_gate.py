"""ND-09 — the repo-wide fail-closed gate, and proof it is load-bearing.

The repair fixed sixteen reads. This gate is what stops the seventeenth.
A new memory read that filters on ``tenant_id`` alone fails here, in the
ordinary gateway test job, with the path and line number of the offending
``WHERE``.

The gate itself is tested three ways, because a gate that cannot fail is
worse than no gate — it reports green forever while the property rots:

1. :func:`test_gate_is_clean_on_this_tree` — the tree passes today.
2. :func:`test_gate_rejects_a_tenant_only_read` and friends — a synthetic
   violation is written to a temp file and the gate must flag it. This is
   the load-bearing proof, run on every CI round rather than once by hand.
3. :func:`test_gate_model_set_covers_the_orm` — the model list cannot
   silently fall behind the schema, which is the way an AST gate usually
   dies: a new table appears, the gate does not know its name, and reads
   against it are invisible.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from scripts.ops.memory_scope_gate import (
    MEMORY_MODELS,
    OWNERSHIP_CONSTRUCTS,
    PRINCIPAL_COLUMNS,
    WRITE_PATH_ALLOWLIST,
    scan_file,
    scan_tree,
)

GATEWAY_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1 — the tree is clean.
# ---------------------------------------------------------------------------


def test_gate_is_clean_on_this_tree() -> None:
    """Every memory read under ``app/`` carries canonical ownership."""
    violations = scan_tree(GATEWAY_ROOT)
    assert violations == [], "tenant-only memory reads found:\n" + "\n".join(
        v.render() for v in violations
    )


# ---------------------------------------------------------------------------
# 2 — the gate is load-bearing.
# ---------------------------------------------------------------------------


def _scan_source(tmp_path: Path, source: str, name: str = "violating_module.py"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return scan_file(path, repo_relative=f"app/{name}")


def test_gate_rejects_a_tenant_only_read(tmp_path: Path) -> None:
    """The exact shape of the ND-09 defect must be rejected."""
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select
from app.db.cognitive_memory_models import MemoryArtifact


def fetch_artifacts_the_wrong_way(db, *, tenant_id, memory_id):
    stmt = (
        select(MemoryArtifact)
        .where(MemoryArtifact.memory_id == memory_id)
        .where(MemoryArtifact.tenant_id == tenant_id)
    )
    return db.execute(stmt).scalars().all()
""",
    )
    assert len(violations) == 1
    assert violations[0].function == "fetch_artifacts_the_wrong_way"
    assert violations[0].line == 10
    assert "MemoryArtifact.tenant_id" in violations[0].message
    assert "not sufficient" in violations[0].message


@pytest.mark.parametrize(
    "model",
    ["MemoryGraphProjection", "MemoryLegacyOwnershipQuarantine"],
)
def test_gate_rejects_tenant_only_reads_from_governed_derived_models(
    tmp_path: Path, model: str
) -> None:
    """Projection and quarantine reads remain principal-scoped surfaces."""
    violations = _scan_source(
        tmp_path,
        f"""
from sqlalchemy import select
from app.memory.models import {model}

def leak(db, tenant_id):
    return db.execute(
        select({model}).where({model}.tenant_id == tenant_id)
    ).scalars().all()
""",
        name=f"tenant_only_{model}.py",
    )
    assert len(violations) == 1
    assert model in violations[0].message
    assert violations[0].function == "leak"
    assert "not sufficient" in violations[0].message


def test_gate_reports_every_violation_not_just_the_first(tmp_path: Path) -> None:
    """A function with two tenant-only reads yields two findings.

    A gate that surfaces one violation per function turns a multi-defect
    file into a sequence of one-per-round CI failures, and the later ones
    look like they were never there.
    """
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select
from app.db.cognitive_memory_models import MemoryCompactionAudit
from app.memory.models import MemoryAudit


def fetch_two_things(db, *, tenant_id):
    a = select(MemoryCompactionAudit).where(MemoryCompactionAudit.tenant_id == tenant_id)
    b = select(MemoryAudit).where(MemoryAudit.tenant_id == tenant_id)
    return db.execute(a), db.execute(b)
""",
    )
    assert len(violations) == 2
    assert [v.line for v in violations] == [8, 9]


def test_gate_sees_through_a_loop_bound_model_alias(tmp_path: Path) -> None:
    """``for table in (Model, ...): ... table.tenant_id`` is still a read.

    This is the spelling ``recall_filters.fetch_categories_for_memory_ids``
    used, and a literal-name scan called it clean while it read four
    tenant-wide tables.
    """
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select, union_all
from app.memory.models import MemoryEpisodic, MemorySemantic


def fetch_categories_the_wrong_way(db, *, tenant_id, ids):
    parts = []
    for table in (MemoryEpisodic, MemorySemantic):
        parts.append(select(table.id).where(table.tenant_id == tenant_id))
    return db.execute(union_all(*parts)).all()
""",
    )
    assert len(violations) == 1
    assert "alias of a memory model" in violations[0].message


def test_gate_accepts_a_read_that_applies_an_ownership_construct(tmp_path: Path) -> None:
    """The repaired shape must pass — otherwise the gate blocks the fix."""
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select
from app.db.cognitive_memory_models import MemoryArtifact
from app.memory.ownership import artifact_scope_clause, visible_memory_id_subquery


def fetch_artifacts_the_right_way(db, *, scope, memory_id):
    stmt = (
        select(MemoryArtifact)
        .where(MemoryArtifact.memory_id == memory_id)
        .where(MemoryArtifact.tenant_id == scope.tenant_id)
        .where(
            artifact_scope_clause(
                scope, visible_parent_ids=visible_memory_id_subquery(scope)
            )
        )
    )
    return db.execute(stmt).scalars().all()
""",
    )
    assert violations == []


def test_gate_accepts_a_direct_principal_constraint(tmp_path: Path) -> None:
    """``tenant_id AND user_id`` — the shape the primary reads already had."""
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select
from app.memory.models import MemoryEpisodic


def fetch_candidates(db, *, tenant_id, user_id):
    stmt = select(MemoryEpisodic).where(
        MemoryEpisodic.tenant_id == tenant_id,
        MemoryEpisodic.user_id == user_id,
    )
    return db.execute(stmt).scalars().all()
""",
    )
    assert violations == []


def test_gate_accepts_a_read_that_applies_an_owner_scope_predicate(tmp_path: Path) -> None:
    """A read that factors its ``user_id`` predicate into ``user_scope_predicate``
    must pass. The helper's whole body is ``Model.user_id == user_id`` (or the
    ``IS NULL`` unowned scope), so calling it is exactly as much proof as writing
    the comparison inline — but the comparison no longer appears as a literal, so
    a scan that only recognises ``Model.user_id == x`` would false-flag it.

    This is the shape the composed ``store.py``'s ``fetch_episodic_candidates`` /
    ``fetch_reflection_candidates`` use once #347's owner scope is applied through
    the predicate helper rather than as a bare column comparison.
    """
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select
from app.memory.models import MemoryEpisodic
from app.memory.store import user_scope_predicate


def fetch_candidates_via_predicate(db, *, tenant_id, user_id):
    stmt = select(MemoryEpisodic).where(
        MemoryEpisodic.tenant_id == tenant_id,
        user_scope_predicate(MemoryEpisodic, user_id),
    )
    return db.execute(stmt).scalars().all()
""",
    )
    assert violations == []


def test_gate_still_flags_a_tenant_only_read_that_only_mentions_the_predicate(
    tmp_path: Path,
) -> None:
    """Recognising ``user_scope_predicate`` must not become a text loophole.

    Importing or naming the helper in a comment is not calling it; a read that
    filters ``tenant_id`` alone is still a violation, so the owner-scope
    recognition cannot be used to launder a genuinely tenant-only query.
    """
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select
from app.memory.models import MemoryEpisodic
from app.memory.store import user_scope_predicate  # noqa: F401


def fetch_candidates_tenant_only(db, *, tenant_id):
    # user_scope_predicate(MemoryEpisodic, user_id) would go here.
    stmt = select(MemoryEpisodic).where(MemoryEpisodic.tenant_id == tenant_id)
    return db.execute(stmt).scalars().all()
""",
    )
    assert len(violations) == 1, "a tenant-only read passed by merely naming the predicate"


def test_gate_is_not_fooled_by_a_mention_in_a_comment(tmp_path: Path) -> None:
    """Naming an ownership construct is not applying one.

    An AST gate must reason about calls, not text. A grep-based check
    would pass this module.
    """
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select
from app.db.cognitive_memory_models import MemoryArtifact
from app.memory.ownership import visible_memory_id_subquery  # noqa: F401


def fetch_artifacts_pretending(db, *, scope, memory_id):
    # This read is scoped by visible_memory_id_subquery. Honest.
    # artifact_scope_clause(scope) would go here.
    stmt = select(MemoryArtifact).where(MemoryArtifact.tenant_id == scope.tenant_id)
    return db.execute(stmt).scalars().all()
""",
    )
    assert len(violations) == 1, "an unused import plus a comment passed as ownership"


def test_gate_is_not_fooled_by_a_principal_column_on_another_table(tmp_path: Path) -> None:
    """A ``user_id`` predicate must be on a memory model to count."""
    violations = _scan_source(
        tmp_path,
        """
from sqlalchemy import select
from app.db.cognitive_memory_models import MemoryArtifact
from app.db.user_models import User


def fetch_artifacts_with_an_unrelated_user_filter(db, *, scope):
    stmt = (
        select(MemoryArtifact)
        .where(MemoryArtifact.tenant_id == scope.tenant_id)
        .where(User.user_id == scope.principal_user_id)
    )
    return db.execute(stmt).scalars().all()
""",
    )
    assert len(violations) == 1


def test_gate_flags_an_unparseable_module(tmp_path: Path) -> None:
    """A module the gate cannot read is a violation, not a skip."""
    violations = _scan_source(tmp_path, "def broken(:\n    pass\n")
    assert len(violations) == 1
    assert "unparseable" in violations[0].message


# ---------------------------------------------------------------------------
# 3 — the gate's knowledge of the schema cannot fall behind.
# ---------------------------------------------------------------------------


def test_gate_model_set_covers_the_orm() -> None:
    """Every ORM class with a ``tenant_id`` column in the memory modules
    must be known to the gate.

    Without this, adding a memory table silently creates a blind spot:
    reads against it would filter on tenant only and the gate would not
    recognise the name.
    """
    from app.db import cognitive_memory_models, user_models  # noqa: F401
    from app.memory import models as memory_models

    discovered: set[str] = set()
    for module in (memory_models, cognitive_memory_models):
        for name in dir(module):
            obj = getattr(module, name)
            table = getattr(obj, "__table__", None)
            if table is None or not name.startswith("Memory"):
                continue
            if "tenant_id" in table.columns:
                discovered.add(name)

    missing = discovered - MEMORY_MODELS
    assert not missing, (
        "these memory tables carry tenant_id but the gate does not know their "
        f"names, so reads against them are invisible to it: {sorted(missing)}. "
        "Add them to MEMORY_MODELS in scripts/ops/memory_scope_gate.py."
    )


def test_ownership_constructs_all_exist() -> None:
    """Every sanctioned construct must be a real, importable symbol.

    A typo here would let a read pass by calling a function that does not
    exist — which fails at runtime, but only after the gate has approved
    it.
    """
    from app.memory import ownership

    for name in OWNERSHIP_CONSTRUCTS:
        if name == "require_read_authorization":
            assert hasattr(ownership.MemoryOwnershipScope, name)
            continue
        assert hasattr(ownership, name), f"{name} is not defined in app.memory.ownership"


def test_write_path_allowlist_entries_all_exist() -> None:
    """An allowlist entry naming a function that no longer exists is a
    stale exemption, and the next function to take that name inherits it.
    """
    for entry in WRITE_PATH_ALLOWLIST:
        rel, func_name = entry.split("::")
        path = GATEWAY_ROOT / rel
        assert path.is_file(), f"allowlisted module {rel} does not exist"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert func_name in names, f"allowlisted function {entry} does not exist"


def test_principal_columns_are_real_columns() -> None:
    """The principal columns the gate accepts must exist on some memory
    table, or the gate is accepting a predicate that cannot be written.
    """
    from app.db import cognitive_memory_models
    from app.memory import models as memory_models

    columns: set[str] = set()
    for module in (memory_models, cognitive_memory_models):
        for name in dir(module):
            table = getattr(getattr(module, name), "__table__", None)
            if table is not None:
                columns.update(table.columns.keys())
    # ``principal_user_id`` is the scope attribute, not a column; the other
    # two must be real.
    for name in PRINCIPAL_COLUMNS - {"principal_user_id"}:
        assert name in columns, f"{name} is not a column on any memory table"


@pytest.mark.parametrize("root", ["app"])
def test_gate_actually_scanned_files(root: str) -> None:
    """A scan that silently found no files would report clean.

    ``scan_tree`` returning ``[]`` must mean "clean", not "nothing was
    read". Assert the walk sees the memory package.
    """
    from scripts.ops.memory_scope_gate import SCAN_ROOTS

    assert root in SCAN_ROOTS
    scanned = list((GATEWAY_ROOT / root / "memory").rglob("*.py"))
    assert len(scanned) > 10, f"the gate's scan root looks empty: {GATEWAY_ROOT / root}"
