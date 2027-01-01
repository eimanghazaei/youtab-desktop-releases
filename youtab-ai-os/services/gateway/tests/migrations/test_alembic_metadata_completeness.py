"""``alembic check`` is only honest if ``Base.metadata`` is complete.

A model module nobody imported contributes nothing to ``target_metadata``, so its
tables and indexes are invisible to drift detection — ``check`` reports "no
changes" about a schema it cannot see. That produced 86 undetected findings
(21 tables, 65 indexes) before this suite existed.

Why this was rewritten
----------------------
The previous version derived its subject by regex-scanning ``alembic/env.py`` for
``app.*`` import lines. Registration now goes through one manifest, so that scan
returns three modules — none of which declares a table — and every assertion
built on it becomes a tautology or fails for the wrong reason. Its "these tables
are present" checks also passed only because pytest's collection had already
imported the models and ``Base.metadata`` is a process global: order-dependent,
and true for a reason unrelated to what they claimed.

So the decisive checks run in a **fresh interpreter** that first proves
``Base.metadata`` is empty, then calls the public registration entry point, and
compares the result against an AST sweep that never consults the manifest.

Synthetic models live in ``tmp_path``
-------------------------------------
The negative controls used to write a module into ``services/gateway/app/db``
and delete it in a ``finally`` block. A crashed run left the repository dirty; a
concurrent run saw a table that does not exist; and the sweep under test was
reading the same tree the test was mutating. Every probe now builds a throwaway
package under ``tmp_path`` and is executed in a fresh interpreter, so nothing
this suite does can be observed by anything else.

The structural parsing — what declares a table, what ``env.py`` does with
``target_metadata`` — comes from ``scripts/ops/model_registration_audit.py``, the
same module the CI guards use. A test that re-implements the parser can only
prove that it agrees with itself.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

GATEWAY_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = GATEWAY_ROOT.parents[1]
APP = GATEWAY_ROOT / "app"
ENV_PY = GATEWAY_ROOT / "alembic" / "env.py"
AUDIT_PATH = REPO_ROOT / "scripts" / "ops" / "model_registration_audit.py"


def _load_audit():
    spec = importlib.util.spec_from_file_location("model_registration_audit", AUDIT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load_audit()

_PROBE_ENV = {
    "PATH": "/usr/bin:/bin:/usr/local/bin:/usr/local/sbin",
    "DATABASE_URL": "sqlite:///:memory:",
    "JWT_SECRET": "metadata-completeness-probe-secret-32ch",
    "APP_ENV": "local",
    "HOME": "/tmp",
}

_PROBE = """
import json, sys
sys.path.insert(0, {gateway!r})
from app.db.model_registry import register_all_models
from app.db.database import Base

before = sorted(Base.metadata.tables)
modules = register_all_models()
print("@@" + json.dumps({{
    "before": before,
    "tables": sorted(Base.metadata.tables),
    "modules": list(modules),
    "indexes": sorted(
        index.name for table in Base.metadata.tables.values() for index in table.indexes
    ),
    "unique": sorted(
        constraint.name
        for table in Base.metadata.tables.values()
        for constraint in table.constraints
        if constraint.name and type(constraint).__name__ == "UniqueConstraint"
    ),
}}))
"""


def _run_probe(source: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=GATEWAY_ROOT,
        env=_PROBE_ENV,
    )
    assert (
        result.returncode == 0
    ), f"the fresh-process probe failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    payload = [line for line in result.stdout.splitlines() if line.startswith("@@")]
    assert payload, f"probe produced no payload:\n{result.stdout[-2000:]}"
    return json.loads(payload[-1][2:])


@pytest.fixture(scope="module")
def fresh() -> dict:
    return _run_probe(_PROBE.format(gateway=str(GATEWAY_ROOT)))


def _ast_concrete_tables() -> dict[str, str]:
    """Concrete mapped tables from the tree. Never consults the manifest."""
    sweep = AUDIT.scan_mapped_classes(APP)
    assert not sweep.ambiguous, f"ambiguous __tablename__ declarations: {sweep.ambiguous}"
    return {table: modules[0] for table, modules in sweep.concrete.items()}


# ------------------------------------------------------- the process is clean


def test_the_probe_starts_from_an_empty_metadata(fresh):
    """Proves no earlier import contaminated the result."""
    assert (
        fresh["before"] == []
    ), f"Base.metadata was already populated before registration: {fresh['before'][:5]}"


def test_registration_populates_the_metadata(fresh):
    assert len(fresh["tables"]) > 80
    assert len(fresh["modules"]) > 30


# ---------------------------------------------- independent sources must agree


def test_every_table_declared_in_the_tree_reaches_target_metadata(fresh):
    missing = AUDIT.missing_tables(AUDIT.scan_mapped_classes(APP), fresh["tables"])
    assert not missing, (
        f"declared in the tree but absent from Base.metadata: {missing}. "
        "alembic check cannot see these tables."
    )


def test_target_metadata_has_no_tables_the_tree_does_not_declare(fresh):
    extra = sorted(set(fresh["tables"]) - set(_ast_concrete_tables()))
    assert not extra, f"in Base.metadata but declared nowhere the sweep can see: {extra}"


@pytest.mark.parametrize(
    "table",
    [
        "oauth_accounts",
        "user_recovery_codes",
        "loop_checkpoint",
        "agent_role_definition",
        "package_entitlement_versions",
        "step_up_pending",
        "oauth_flow_state",
        "agent_run_idempotency",
    ],
)
def test_specific_tables_the_old_lists_lost(table, fresh):
    assert table in fresh["tables"]


def test_the_two_tables_no_list_ever_carried_are_now_reachable(fresh):
    """``step_up_pending`` and ``oauth_flow_state`` were in none of the seven.

    In the running gateway they arrive transitively (routers import the services
    that import them), which is why the application looked healthy. Alembic
    imports the list and nothing else: importing the 39 modules the old
    ``env.py`` named yields 92 tables, the manifest yields 94, and the two extra
    are exactly these.
    """
    assert {"step_up_pending", "oauth_flow_state"} <= set(fresh["tables"])
    manifest = set(AUDIT.read_manifest())
    assert {"app.auth.step_up_models", "app.db.oauth_flow_state_models"} <= manifest


def test_indexes_and_unique_constraints_are_visible_too(fresh):
    """65 of the 86 original findings were indexes, not tables."""
    assert (
        len(fresh["indexes"]) > 40
    ), f"only {len(fresh['indexes'])} indexes reachable; alembic check is blind to the rest"
    assert fresh["unique"], "no named unique constraints reachable from Base.metadata"


# ------------------------------------------------ the negative: omission fails


def test_metadata_is_empty_without_the_registration_call():
    """Remove the call and the metadata is provably empty."""
    source = textwrap.dedent(
        f"""
        import json, sys
        sys.path.insert(0, {str(GATEWAY_ROOT)!r})
        from app.db.database import Base
        print("@@" + json.dumps({{"tables": sorted(Base.metadata.tables)}}))
        """
    )
    assert _run_probe(source)["tables"] == [], (
        "Base.metadata is populated without calling register_all_models(); "
        "something imports models as a side effect and this suite proves nothing"
    )


_SYNTHETIC_MODEL = """
from sqlalchemy import Column, String

from app.db.database import Base


class MetadataProbe(Base):
    __tablename__ = "zz_metadata_probe_table"
    id = Column(String, primary_key=True)
"""

_ABSTRACT_MODEL = '''
from sqlalchemy import Column, String

from app.db.database import Base


class AbstractProbeBase(Base):
    """Carries a __tablename__ it never contributes, which is the trap."""

    __abstract__ = True
    __tablename__ = "zz_abstract_never_contributed"
    id = Column(String, primary_key=True)


class ConcreteProbe(AbstractProbeBase):
    __tablename__ = "zz_concrete_probe_table"
'''

#: Import one synthetic module in a fresh interpreter and report what SQLAlchemy
#: actually put on the metadata. Ground truth: not a fixture, not a dictionary
#: the test built itself.
_GROUND_TRUTH = """
import json, sys
sys.path.insert(0, {gateway!r})
sys.path.insert(0, {probes!r})
from app.db.database import Base
import {module}  # noqa: F401
print("@@" + json.dumps({{"tables": sorted(Base.metadata.tables)}}))
"""


def _synthetic_package(tmp_path: Path, name: str, source: str) -> tuple[Path, Path, str]:
    """``(sweep_root, import_root, dotted_name)`` for a throwaway model module.

    Two shapes of the same source: one inside an ``app/db`` tree so the AST
    sweep names it the way it would name a real module, and one importable on
    its own so a fresh interpreter can hand it to SQLAlchemy. Neither is inside
    the repository.
    """
    sweep_root = tmp_path / "sweep" / "app"
    (sweep_root / "db").mkdir(parents=True, exist_ok=True)
    (sweep_root / "db" / f"{name}.py").write_text(source, encoding="utf-8")

    import_root = tmp_path / "importable"
    import_root.mkdir(parents=True, exist_ok=True)
    (import_root / f"{name}.py").write_text(source, encoding="utf-8")
    return sweep_root, import_root, f"app.db.{name}"


def test_a_synthetic_model_omitted_from_the_manifest_is_detected(tmp_path, fresh):
    """Add a model, do NOT register it: the completeness check must fail.

    The synthetic module lives in ``tmp_path`` and is never imported by the
    registration probe, so ``fresh["tables"]`` is the honest "what the manifest
    reaches" side of the comparison.
    """
    sweep_root, import_root, dotted = _synthetic_package(
        tmp_path, "zz_metadata_probe_models", _SYNTHETIC_MODEL
    )

    # SQLAlchemy's own answer: this class really does declare a table.
    ground_truth = _run_probe(
        _GROUND_TRUTH.format(
            gateway=str(GATEWAY_ROOT), probes=str(import_root), module="zz_metadata_probe_models"
        )
    )["tables"]
    assert "zz_metadata_probe_table" in ground_truth

    sweep = AUDIT.scan_mapped_classes(sweep_root)
    assert sweep.concrete["zz_metadata_probe_table"] == [dotted]
    assert (
        "zz_metadata_probe_table" not in fresh["tables"]
    ), "an unregistered model reached the metadata anyway"

    # The production comparison, invoked on the production function.
    missing = AUDIT.missing_tables(sweep, fresh["tables"])
    assert missing == ["zz_metadata_probe_table"], missing
    assert AUDIT.missing_tables.__module__ == "model_registration_audit"
    assert AUDIT.missing_tables.__code__.co_filename == str(
        AUDIT_PATH
    ), "the assertion above ran against some other copy of the audit module"


def test_an_abstract_base_contributes_no_table_and_cannot_hide_its_subclass(tmp_path, fresh):
    """The whole abstract question, proved end to end in a fresh interpreter.

    Four separate facts, because collapsing them lets a sweep that ignores
    ``__abstract__`` satisfy the test by putting everything in one bucket:

    1. SQLAlchemy itself contributes no table for the abstract base — ground
       truth, read from ``Base.metadata`` in a process that imported only this
       module;
    2. the AST sweep finds the concrete subclass;
    3. the AST sweep does **not** report the abstract-only name;
    4. the completeness check fails naming the concrete table and says nothing
       about the abstract-only name.

    The repository has zero abstract-only declarations, so without a synthetic
    one this control could only ever pass vacuously.
    """
    sweep_root, import_root, dotted = _synthetic_package(
        tmp_path, "zz_abstract_probe_models", _ABSTRACT_MODEL
    )

    # 1. Ground truth from SQLAlchemy, in a fresh process.
    tables = _run_probe(
        _GROUND_TRUTH.format(
            gateway=str(GATEWAY_ROOT), probes=str(import_root), module="zz_abstract_probe_models"
        )
    )["tables"]
    assert (
        "zz_concrete_probe_table" in tables
    ), "the concrete subclass did not reach Base.metadata; the probe module is wrong"
    assert "zz_abstract_never_contributed" not in tables, (
        "SQLAlchemy contributed a table for an __abstract__ class; the premise "
        "of this whole test is wrong"
    )

    # 2 + 3. The production verifier must agree with SQLAlchemy.
    sweep = AUDIT.scan_mapped_classes(sweep_root)
    assert sweep.concrete.get("zz_concrete_probe_table") == [
        dotted
    ], "the sweep missed a concrete subclass of an abstract base"
    assert "zz_abstract_never_contributed" not in sweep.concrete, (
        "the sweep reported an __abstract__ declaration as a real table; it "
        "would demand registration for a table that never exists"
    )
    assert "zz_abstract_never_contributed" in sweep.abstract

    # 4. The completeness check fires on the concrete table only.
    missing = AUDIT.missing_tables(sweep, fresh["tables"])
    assert missing == [
        "zz_concrete_probe_table"
    ], f"an unregistered concrete model did not fail completeness validation: {missing}"


# ------------------------------------------------------------------- env.py


def test_alembic_env_is_structurally_intact():
    """One assertion, backed by the AST analysis the CI guard runs.

    Replaces a string search for ``target_metadata = Base.metadata`` (which a
    later reassignment defeats) and a deleted ``"MetaData(" not in text``
    check (which a rename defeated). See
    ``tests/ops/test_alembic_env_integrity.py`` for the case-by-case proof.
    """
    violations = AUDIT.analyze_alembic_env(ENV_PY.read_text(encoding="utf-8"))
    assert not violations, "alembic/env.py integrity violations:\n" + "\n".join(violations)


def test_alembic_env_registers_through_the_canonical_entry_point():
    env = ENV_PY.read_text(encoding="utf-8")
    assert f"{AUDIT.REGISTRY_ENTRY_POINT}()" in env
    hand = [
        item.describe()
        for item in AUDIT.find_app_imports(env, filename=ENV_PY)
        if item.module not in AUDIT.AUTHORIZED_IMPORTS["services/gateway/alembic/env.py"]
    ]
    assert not hand, f"alembic/env.py hand-registers models again: {hand}"


def test_env_py_compiles():
    import py_compile

    py_compile.compile(str(ENV_PY), doraise=True)
