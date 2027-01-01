"""The agent-subsystem type gate (#551) must stay blocking and absolute.

Two independent proofs:

1. *Policy*: the ``ci.yml`` step exists, runs ``mypy`` over the committed
   surface manifest, is not ``continue-on-error``, does not swallow failure with
   ``|| true``, and does not disable error codes or narrow the surface.
2. *Behaviour*: planting a known type error into an owned agent file makes
   ``mypy`` exit non-zero on that surface — while the clean tree passes. This
   proves the gate can actually fail, so a future regression cannot slip through
   green, and that ``0 total errors`` is enforced, not asserted.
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
_MANIFEST = _GATEWAY_ROOT / "tests" / "ci_hardening" / "agent_type_surface.txt"
_STEP_NAME = "Agent subsystem - blocking type-check, zero total (#551)"

_MYPY_ARGS = [
    "--ignore-missing-imports",
    "--explicit-package-bases",
    "--namespace-packages",
    "--follow-imports=silent",
]


def _step_block() -> str:
    text = _CI_YAML.read_text(encoding="utf-8")
    assert _STEP_NAME in text, f"CI type-gate step {_STEP_NAME!r} is missing from ci.yml"
    start = text.index(f"- name: {_STEP_NAME}")
    rest = text[start + 1 :]
    ends = [rest.find(marker) for marker in ("\n      - name:", "\n      # ")]
    ends = [e for e in ends if e != -1]
    return rest if not ends else rest[: min(ends)]


def test_manifest_exists_and_is_nonempty() -> None:
    files = [ln.strip() for ln in _MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert files, "the type-surface manifest must list the checked files"
    # every listed file must exist
    for rel in files:
        assert (_GATEWAY_ROOT / rel).is_file(), f"manifest names a missing file: {rel}"


def test_type_gate_step_runs_mypy_over_the_manifest() -> None:
    block = _step_block()
    assert "mypy" in block, "type gate must run mypy"
    assert "agent_type_surface.txt" in block, "type gate must read the committed manifest"
    assert "--follow-imports=silent" in block


def test_type_gate_is_blocking_not_advisory() -> None:
    block = _step_block()
    assert "continue-on-error" not in block, "the type gate must not be advisory"
    assert "|| true" not in block, "the type gate must not swallow failures"
    assert "|| :" not in block


def test_type_gate_does_not_disable_codes_or_narrow() -> None:
    block = _step_block()
    for banned in ("--disable-error-code", "--no-strict", "# type: ignore", "|| echo"):
        assert banned not in block, f"type gate must not use {banned!r}"


@pytest.mark.skipif(shutil.which("mypy") is None, reason="mypy not on PATH")
def test_planted_type_error_makes_mypy_fail(tmp_path: Path) -> None:
    # A real owned file with a known-clean type surface.
    owned = _GATEWAY_ROOT / "app" / "agents" / "permissions.py"
    clean = tmp_path / "permissions_clean.py"
    dirty = tmp_path / "permissions_dirty.py"
    clean.write_text(owned.read_text(encoding="utf-8"), encoding="utf-8")
    # An unambiguous type error: assign an int to a str-annotated variable.
    dirty.write_text(
        owned.read_text(encoding="utf-8") + "\n_planted_type_error: str = 123\n",
        encoding="utf-8",
    )

    def _mypy(target: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "mypy", *_MYPY_ARGS, str(target)],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(_GATEWAY_ROOT),
        )

    clean_run = _mypy(clean)
    dirty_run = _mypy(dirty)

    assert (
        clean_run.returncode == 0
    ), f"the unmodified owned file must pass the type gate, got:\n{clean_run.stdout}"
    assert dirty_run.returncode != 0, "a planted type error must fail the type gate"
    assert (
        "assignment" in dirty_run.stdout or "incompatible" in dirty_run.stdout.lower()
    ), f"expected an assignment/incompatible error, got:\n{dirty_run.stdout}"
