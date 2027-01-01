"""Migration-graph invariants, as assertions about shape rather than identity.

Alembic's failure mode is not a bad revision, it is a bad *graph*: two branches
each add a migration, both declare the same parent, and the result has two
heads. ``alembic upgrade head`` then refuses to run, and it refuses in CI, at
merge time, on a branch that touched nothing related.

The guard for that has to say "exactly one head", and it must not also say
"and the head is mine". A test pinning a literal revision id passes on the
branch that wrote it and fails for every later migration anybody else adds —
which converts a correctness control into a merge-order tax, and trains people
to edit the assertion rather than read it.

So the invariants here are all relational:

* the graph has exactly one head;
* a given revision is *reachable from* that head — it may be the head, or any
  ancestor of it;
* that revision chains from a parent rather than branching beside one.

All three keep holding when a legitimate ``0057`` lands on top.

This module is importable production code, not a test helper, so the fixtures
that prove the guard rejects a forked graph exercise the same implementation
the merge-gating suite runs. A test-only reimplementation would prove only
that the copy works.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import uuid

from alembic.config import Config
from alembic.script import ScriptDirectory

__all__ = [
    "MigrationGraphError",
    "load_revision_id",
    "migration_path_for_slug",
    "revision_id_for_slug",
    "script_directory",
    "unique_head",
    "verify_revision_is_reachable",
]


class MigrationGraphError(AssertionError):
    """A migration graph violated one of the invariants above.

    Derives from ``AssertionError`` so a failure reads as the assertion it is
    when raised inside a test, while still being catchable by name.
    """


def script_directory(gateway_root: pathlib.Path | str) -> ScriptDirectory:
    """Open the Alembic script directory rooted at a gateway checkout.

    ``script_location`` in ``alembic.ini`` is the relative string ``alembic``,
    which Alembic resolves against the *process* working directory. Passing the
    ini through untouched therefore made this module silently CWD-dependent: it
    worked from ``services/gateway`` and raised a raw ``CommandError`` from the
    repository root. It is overridden here with an absolute path derived from
    ``gateway_root``, so the answer depends on the checkout being inspected and
    not on where the interpreter happens to have been started —
    ``scripts/ops/check_migration_ancestry.py`` does the same thing for the
    same reason.
    """

    root = pathlib.Path(gateway_root).resolve()
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "alembic"))
    return ScriptDirectory.from_config(config)


def unique_head(script: ScriptDirectory) -> str:
    """Return the single head, or raise if the graph has forked.

    Zero heads means an unreadable or empty graph; more than one means two
    migrations claim the same parent and ``upgrade head`` is ambiguous.
    """

    try:
        heads = script.get_heads()
    except Exception as exc:
        # A dangling down_revision or a cycle — the classic bad-rebase
        # artifacts — surface from alembic as a bare KeyError or
        # CycleDetected. This module advertises MigrationGraphError as the
        # thing to catch, so it has to be the thing raised.
        raise MigrationGraphError(
            f"the migration graph could not be read: {type(exc).__name__}: {exc}"
        ) from exc

    if len(heads) != 1:
        raise MigrationGraphError(
            f"the migration graph has {len(heads)} heads ({sorted(heads)}); "
            "rebase this branch's migration onto the other head rather than "
            "branching beside it"
        )
    return heads[0]


def verify_revision_is_reachable(script: ScriptDirectory, revision_id: str) -> None:
    """Assert ``revision_id`` is the head or an ancestor of it, and is chained.

    Deliberately *not* "is the head". A migration is correctly integrated when
    the single head can reach it; requiring it to stay the newest migration
    forever would make every subsequent migration in the repository a failure
    of this check.
    """

    head = unique_head(script)

    try:
        revision = script.get_revision(revision_id)
    except Exception as exc:  # unknown revision id
        raise MigrationGraphError(
            f"revision {revision_id!r} is not present in the migration graph"
        ) from exc

    if revision.down_revision is None:
        raise MigrationGraphError(
            f"revision {revision_id!r} declares no down_revision; it branches "
            "from the root instead of chaining onto the existing graph"
        )

    try:
        reachable = {rev.revision for rev in script.iterate_revisions(head, "base")}
    except Exception as exc:
        raise MigrationGraphError(
            f"the migration graph could not be walked from head {head!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if revision_id not in reachable:
        raise MigrationGraphError(
            f"revision {revision_id!r} is not reachable from head {head!r}; "
            "it sits on an orphaned branch that `upgrade head` will never apply"
        )


def load_revision_id(migration_path: pathlib.Path | str) -> str:
    """Read the ``revision`` identifier out of a migration module.

    Loaded under a unique module name so importing several migrations in one
    process cannot collide in ``sys.modules``.
    """

    path = pathlib.Path(migration_path)
    spec = importlib.util.spec_from_file_location(f"_migration_probe_{uuid.uuid4().hex}", path)
    if spec is None or spec.loader is None:  # pragma: no cover - unreadable file
        raise MigrationGraphError(f"cannot load migration module at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    revision = getattr(module, "revision", None)
    if not isinstance(revision, str) or not revision:
        raise MigrationGraphError(f"{path} declares no usable `revision` identifier")
    return revision


def revision_id_for_slug(gateway_root: pathlib.Path | str, slug: str) -> str:
    """Find a migration by filename slug and return its revision id.

    Keyed on the slug (``simorgh_brain_runtime``) rather than the numeric
    prefix, so renumbering the migration during a rebase does not require
    editing any test. The revision id is then read from the module itself,
    which is the only authority for it — no literal is repeated anywhere.
    """

    return load_revision_id(migration_path_for_slug(gateway_root, slug))


#: ``0056_simorgh_brain_runtime.py`` — a numeric prefix and then the slug, and
#: nothing else. A bare ``*{slug}.py`` glob is a *suffix* match, so a perfectly
#: reasonable future migration such as ``0061_backfill_simorgh_brain_runtime.py``
#: would match too and make every lookup ambiguous.
_MIGRATION_FILENAME = re.compile(r"^\d+_(?P<slug>.+)\.py$")


def migration_path_for_slug(gateway_root: pathlib.Path | str, slug: str) -> pathlib.Path:
    """Locate a migration file by slug, refusing ambiguity.

    Shared so that every test resolving this file goes through the same
    ambiguity check. Four test modules previously each did an unguarded
    ``next(glob(...))``, which returns whichever name the filesystem happened
    to yield first — silently picking a file rather than reporting that two
    matched.
    """

    versions = pathlib.Path(gateway_root) / "alembic" / "versions"
    matches = sorted(
        path
        for path in versions.glob("*.py")
        if path.is_file()
        and (match := _MIGRATION_FILENAME.match(path.name))
        and match.group("slug") == slug
    )
    if len(matches) != 1:
        raise MigrationGraphError(
            f"expected exactly one migration named <prefix>_{slug}.py, "
            f"found {[p.name for p in matches]}"
        )
    return matches[0]
