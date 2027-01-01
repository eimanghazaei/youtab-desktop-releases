"""Regression: the complete migration graph must load from the repository root
without ``services/gateway`` on ``sys.path`` (no ``PYTHONPATH=services/gateway``).

Building Alembic's revision map imports **every** migration module (to read its
``revision``/``down_revision``). If a single migration imports application code
at module level, the whole graph becomes unreadable in any context that does not
put ``services/gateway`` on the path — most importantly the Agent Call UI backend
job's *"Migration single-head and Voice-ancestry contract"* step, which runs
``scripts/ops/check_migration_ancestry.py`` from the repository root with no
``PYTHONPATH``.

That is exactly what happened: ``0117_memory_claims`` shipped a module-level
``from app.memory_claims.models import ...`` — the only migration in the tree to
import ``app`` — and the ancestry gate started failing with
``migration graph is unreadable: No module named 'app'``. A migration is a frozen
historical artifact and must not depend on live application code.

These tests re-run the failing context in a **subprocess with a sanitized path**
(the in-process interpreter always has ``app`` importable under pytest, so the
condition cannot be simulated by mutating ``sys.path``; the repo's
``test_alembic_metadata_completeness`` uses the same subprocess technique). They
are intentionally head-agnostic: they assert *exactly one head* and that every
revision imports cleanly, so they keep passing as new migrations land and only
fail if some migration reintroduces an application import.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

# <root>/services/gateway/tests/migrations/<this file>
REPO_ROOT = Path(__file__).resolve().parents[4]
ANCESTRY_SCRIPT = REPO_ROOT / "scripts" / "ops" / "check_migration_ancestry.py"
ALEMBIC_INI = REPO_ROOT / "services" / "gateway" / "alembic.ini"
GATEWAY = REPO_ROOT / "services" / "gateway"
VOICE_REVISION = "0045_voice_call_idempotency"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("alembic") is None,
    reason="alembic not installed in this job",
)


def _clean_env() -> dict[str, str]:
    """A child environment that guarantees ``services/gateway`` is not on the
    import path — reproducing the repo-root, no-``PYTHONPATH`` CI context."""
    import os

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_app_is_genuinely_not_importable_from_repo_root() -> None:
    """Precondition: without ``services/gateway`` on the path, ``import app``
    fails — otherwise the tests below would be vacuous."""
    probe = _run(["-c", "import app"])
    assert probe.returncode != 0, (
        "'app' is importable from the repo root, so this regression test cannot "
        f"prove migrations are self-contained. stdout={probe.stdout!r} stderr={probe.stderr!r}"
    )
    assert "No module named 'app'" in probe.stderr


def test_ancestry_gate_passes_without_gateway_on_path() -> None:
    """The exact Agent Call UI backend step must succeed from the repo root."""
    result = _run(
        [
            str(ANCESTRY_SCRIPT),
            "--alembic-ini",
            str(ALEMBIC_INI),
            "--require-ancestor",
            VOICE_REVISION,
        ]
    )
    combined = result.stdout + result.stderr
    assert "No module named 'app'" not in combined, combined
    assert result.returncode == 0, (
        "check_migration_ancestry.py failed from repo root without "
        "PYTHONPATH=services/gateway:\n" + combined
    )
    assert "single head:" in result.stdout, result.stdout


def test_every_migration_module_imports_without_application_code() -> None:
    """Walk the whole revision graph in a clean subprocess: every migration
    module must import with only Alembic/SQLAlchemy available, and the graph
    must have exactly one head. Head-agnostic, so new migrations don't break it —
    it only fails if a migration reintroduces a module-level ``app`` import."""
    ini = str(ALEMBIC_INI)
    location = str(GATEWAY / "alembic")
    program = (
        "import sys\n"
        "assert not any('services/gateway' in p for p in sys.path), sys.path\n"
        "from alembic.config import Config\n"
        "from alembic.script import ScriptDirectory\n"
        f"cfg = Config(r'{ini}')\n"
        f"cfg.set_main_option('script_location', r'{location}')\n"
        "script = ScriptDirectory.from_config(cfg)\n"
        "heads = script.get_heads()\n"
        "revs = list(script.walk_revisions('base', heads[0]))\n"
        "assert 'app' not in sys.modules and not any(k.startswith('app.') for k in sys.modules), "
        "sorted(k for k in sys.modules if k == 'app' or k.startswith('app.'))\n"
        "print('HEADS', len(heads), heads[0])\n"
        "print('REVS', len(revs))\n"
    )

    result = _run(["-c", program])
    combined = result.stdout + result.stderr
    assert "No module named 'app'" not in combined, combined
    assert result.returncode == 0, combined
    # Exactly one head; the revision map built successfully importing every module.
    heads_line = next(line for line in result.stdout.splitlines() if line.startswith("HEADS"))
    _, n_heads, _head = heads_line.split(maxsplit=2)
    assert n_heads == "1", "expected a single migration head, got: " + heads_line
    revs_line = next(line for line in result.stdout.splitlines() if line.startswith("REVS"))
    assert int(revs_line.split()[1]) > 100, revs_line
