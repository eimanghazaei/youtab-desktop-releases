"""The agent-subsystem lint gate (#551) must stay blocking and full-ruleset.

Two independent proofs:

1. *Policy*: the ``ci.yml`` step exists, runs the FULL ruff ruleset (no
   ``--select`` narrowing) plus ``ruff format --check``, is not
   ``continue-on-error``, and does not swallow failure with ``|| true``.
2. *Behaviour*: planting a known ruff violation into an owned agent file makes
   ``ruff check`` (under the gateway config) exit non-zero — while the clean
   file passes. This proves the gate can actually fail, so a future regression
   in ``app/agents/**`` cannot slip through green.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_GATEWAY_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _GATEWAY_ROOT.parents[1]
_CI_YAML = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
_PYPROJECT = _GATEWAY_ROOT / "pyproject.toml"
_STEP_NAME = "Agent subsystem - blocking full-ruleset lint + format (#551)"

_REQUIRED_PATHS = (
    "services/gateway/app/agents",
    "services/gateway/app/main.py",
    "services/gateway/tests/agents",
)


def _step_block() -> str:
    text = _CI_YAML.read_text(encoding="utf-8")
    assert _STEP_NAME in text, f"CI gate step {_STEP_NAME!r} is missing from ci.yml"
    start = text.index(f"- name: {_STEP_NAME}")
    rest = text[start + 1 :]
    # The step ends at the first sibling boundary: the next `- name:` step OR the
    # next 6-space-indented comment block (the advisory steps below are preceded
    # by such a comment). Taking the EARLIEST keeps a neighbouring step's prose
    # — e.g. a comment mentioning `continue-on-error` — out of this block.
    ends = [rest.find(marker) for marker in ("\n      - name:", "\n      # ")]
    ends = [e for e in ends if e != -1]
    return rest if not ends else rest[: min(ends)]


def test_gate_step_is_present_and_runs_both_checks() -> None:
    block = _step_block()
    assert "ruff check" in block, "gate must run `ruff check`"
    assert "ruff format --check" in block, "gate must run `ruff format --check`"
    for path in _REQUIRED_PATHS:
        assert path in block, f"gate must cover {path}"


def test_gate_is_blocking_not_advisory() -> None:
    block = _step_block()
    assert "continue-on-error" not in block, "the agent lint gate must not be advisory"
    assert "|| true" not in block, "the agent lint gate must not swallow failures"
    assert "|| :" not in block


def test_gate_uses_full_ruleset_not_a_select_subset() -> None:
    """A `--select` on the gate's ruff check would narrow it to a real-bug
    subset and let style/security findings through. The gate must rely on the
    pyproject `select`, so no `--select` may appear on its ruff check."""
    block = _step_block()
    # Isolate the gate's own `ruff check` invocation lines.
    for line in block.splitlines():
        if "ruff check" in line:
            assert "--select" not in line, "gate ruff check must not narrow with --select"
            assert "--exit-zero" not in line, "gate ruff check must not use --exit-zero"


@pytest.mark.skipif(shutil.which("ruff") is None, reason="ruff binary not on PATH")
def test_planted_violation_makes_ruff_fail(tmp_path: Path) -> None:
    owned = _GATEWAY_ROOT / "app" / "agents" / "permissions.py"
    clean = tmp_path / "permissions_clean.py"
    dirty = tmp_path / "permissions_dirty.py"
    clean.write_text(owned.read_text(encoding="utf-8"), encoding="utf-8")
    # A known, unambiguous violation: an unused import (F401 is in the gateway
    # `select`). It is appended so the rest of the owned file is unchanged.
    dirty.write_text(
        owned.read_text(encoding="utf-8") + "\nimport os  # planted unused import\n",
        encoding="utf-8",
    )

    def _ruff(target: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["ruff", "check", "--config", str(_PYPROJECT), "--no-cache", str(target)],
            capture_output=True,
            text=True,
            check=False,
        )

    clean_run = _ruff(clean)
    dirty_run = _ruff(dirty)

    assert (
        clean_run.returncode == 0
    ), f"the unmodified owned file must pass the gate, got:\n{clean_run.stdout}"
    assert dirty_run.returncode != 0, "a planted ruff violation must fail the gate"
    assert "F401" in dirty_run.stdout, f"expected F401 in output, got:\n{dirty_run.stdout}"


def test_python_is_modern_enough_for_config() -> None:
    # Guards against a runner regression: the gate assumes py312 (UP rules target
    # `datetime.UTC`, `X | None`, etc.). The suite itself runs on 3.12+.
    assert sys.version_info[:2] >= (3, 12)
