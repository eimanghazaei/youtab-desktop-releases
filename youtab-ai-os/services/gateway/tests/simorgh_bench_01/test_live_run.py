"""Import-cleanliness + dry-run plan tests for the committed live-stack
orchestrator (``harness/live_run.py``, Finding 2 correction).

Runs WITHOUT Docker: ``--dry-run`` (and the module's ``guard_check`` stage,
which is offline) are the only things exercised here. A real live run is
expensive (real image build, real containers) and out of scope for this
suite — see the module's own docstring for what is and is not automated.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from simorgh_bench_01.harness import collector as collector_mod
from simorgh_bench_01.harness import guard as guard_mod
from simorgh_bench_01.harness import live_run as LR
from simorgh_bench_01.harness import run as run_mod
from simorgh_bench_01.harness import scoring as scoring_mod

_BENCHMARKS_DIR = Path(LR.__file__).resolve().parents[2]


def test_module_is_importable():
    # The import at module scope above already proves this; this test just
    # makes the assertion explicit and gives a readable failure if it ever
    # regresses (e.g. a stray non-stdlib import creeping in).
    assert hasattr(LR, "main")
    assert hasattr(LR, "run_live")
    assert hasattr(LR, "build_plan")


def test_frozen_baseline_sha_matches_run_py():
    """live_run.py must characterize the SAME frozen baseline as run.py /
    collector.py — never a silently-drifted different SHA."""
    assert LR.FROZEN_BASELINE_SHA == run_mod.FROZEN_BASELINE_SHA


def test_build_plan_lists_every_required_stage_in_order():
    config = LR.LiveRunConfig()
    plan = LR.build_plan(config)
    names = [s["name"] for s in plan["stages"]]
    required = [
        "guard_check",
        "checkout_worktree",
        "build_image",
        "start_postgres",
        "start_qdrant",
        "start_redis",
        "start_gateway",
        "wait_for_gateway_ready",
        "seed_synthetic_tenants",
        "run_live_collector",
        "write_result",
        "teardown",
    ]
    assert names == required
    # Every stage carries a real, non-empty description — never a placeholder.
    for stage in plan["stages"]:
        assert stage["description"], f"stage {stage['name']} has no description"
    assert plan["frozen_baseline_sha"] == LR.FROZEN_BASELINE_SHA


def test_build_plan_never_touches_subprocess(monkeypatch):
    """Building the plan (used by --dry-run) must be pure: no docker/git call."""

    def _boom(*args, **kwargs):
        raise AssertionError("build_plan must never invoke subprocess.run")

    monkeypatch.setattr(subprocess, "run", _boom)
    config = LR.LiveRunConfig()
    plan = LR.build_plan(config)
    assert plan["stages"]


def test_dry_run_cli_prints_the_plan_and_never_touches_docker(monkeypatch, capsys):
    """--dry-run must exit 0, print the JSON plan, and never invoke docker or
    git — the guard_check stage is the only "real" thing it runs, and that is
    pure URL inspection."""

    def _boom(argv, *args, **kwargs):
        if argv and argv[0] in ("docker", "git"):
            raise AssertionError(f"--dry-run must never invoke {argv!r}")
        raise AssertionError(f"unexpected subprocess call: {argv!r}")

    monkeypatch.setattr(subprocess, "run", _boom)
    rc = LR.main(["--dry-run"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema_version"] == "simorgh_bench_01.live_run_plan.v1"
    assert len(doc["stages"]) == 12


def test_dry_run_still_fails_closed_on_a_non_loopback_target(capsys):
    """Even under --dry-run, guard_check is REAL, not decorative: a
    non-loopback host (no opt-in) must abort before the plan is printed."""
    rc = LR.main(["--dry-run", "--out", "/tmp/unused.json"])
    assert rc == 0  # sanity: default config passes the guard

    import os

    old = os.environ.pop(guard_mod.NONLOCAL_OPT_IN_ENV, None)
    try:
        config = LR.LiveRunConfig(postgres_host="10.9.9.9")
        with pytest.raises(guard_mod.GuardRejection):
            LR.validate_targets(config)
    finally:
        if old is not None:
            os.environ[guard_mod.NONLOCAL_OPT_IN_ENV] = old


def test_resource_names_are_unique_per_run_id():
    a = LR.LiveRunConfig()
    b = LR.LiveRunConfig()
    assert a.run_id != b.run_id
    assert a.gateway_container != b.gateway_container
    assert a.postgres_container != b.postgres_container
    assert a.image_tag != b.image_tag


def test_resolve_worktree_dir_is_under_a_dedicated_directory():
    config = LR.LiveRunConfig()
    worktree_dir = config.resolve_worktree_dir()
    assert ".simorgh_bench01_worktrees" in worktree_dir.parts
    assert config.frozen_sha[:12] in worktree_dir.name


def test_teardown_is_best_effort_and_never_raises(monkeypatch):
    """A teardown must attempt every resource independently: one failing
    removal must never prevent the rest from being attempted."""

    calls: list[list[str]] = []

    def _fake_run(argv, **kwargs):
        calls.append(argv)
        # Simulate "container already gone" for the first container only.
        rc = 1 if argv[:3] == ["docker", "rm", "-f"] and "fails" in argv[3] else 0
        return subprocess.CompletedProcess(argv, rc, stdout="", stderr="boom" if rc else "")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    config = LR.LiveRunConfig()
    resources = LR._Resources(
        containers=["simorgh_bench01_x_fails", "simorgh_bench01_x_pg"],
        network="simorgh_bench01_x_net",
        image_tag="simorgh_bench01_sut:x",
        worktree_dir=None,
    )
    notes = LR.teardown(resources, config)
    # All three removals were attempted despite the first "failing".
    assert any("simorgh_bench01_x_fails" in n for n in notes)
    assert any("simorgh_bench01_x_pg" in n for n in notes)
    assert any("simorgh_bench01_x_net" in n for n in notes)
    assert any("simorgh_bench01_sut:x" in n for n in notes)
    assert len(calls) == 4  # 2 containers + network + image


def test_teardown_respects_keep_containers_and_keep_worktree(monkeypatch, tmp_path):
    def _boom(*args, **kwargs):
        raise AssertionError("teardown must not touch docker/git when keep_* is set")

    monkeypatch.setattr(subprocess, "run", _boom)
    config = LR.LiveRunConfig(keep_containers=True, keep_worktree=True)
    resources = LR._Resources(
        containers=["x"], network="net", image_tag="tag", worktree_dir=tmp_path
    )
    notes = LR.teardown(resources, config)
    assert any("keep_containers=True" in n for n in notes)


def test_canonical_frozen_sha_is_accepted_under_dry_run(monkeypatch, capsys):
    """Passing the canonical frozen SHA explicitly is accepted (exit 0), the
    same as omitting it — the guard only refuses a *conflicting* value."""

    def _boom(argv, *args, **kwargs):
        raise AssertionError(f"canonical dry-run must never invoke {argv!r}")

    monkeypatch.setattr(subprocess, "run", _boom)
    rc = LR.main(["--dry-run", "--frozen-sha", LR.FROZEN_BASELINE_SHA])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["frozen_baseline_sha"] == LR.FROZEN_BASELINE_SHA


def test_noncanonical_frozen_sha_is_rejected_fail_closed(monkeypatch, capsys):
    """An arbitrary --frozen-sha must be refused fail-closed (exit 2) and must
    NOT touch docker or git — even under --dry-run. Regression guard for the
    self-stamped-provenance P1: an operator-controlled revision must never be
    checked out, built, or stamped as frozen-baseline provenance."""

    def _boom(argv, *args, **kwargs):
        raise AssertionError(f"a rejected --frozen-sha must never invoke a subprocess: {argv!r}")

    monkeypatch.setattr(subprocess, "run", _boom)
    rc = LR.main(["--dry-run", "--frozen-sha", "deadbeef"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "deadbeef" in err
    assert "frozen baseline" in err.lower()


def test_noncanonical_frozen_sha_rejected_even_without_dry_run(monkeypatch):
    """Without --dry-run the rejection must ALSO fire before any resource
    creation: monkeypatch every side-effecting stage to explode, and prove the
    non-canonical run never reaches them (exit 2)."""

    def _boom(argv, *args, **kwargs):
        raise AssertionError(f"rejected run must not invoke {argv!r}")

    monkeypatch.setattr(subprocess, "run", _boom)

    # Belt-and-suspenders: even the stage funcs must never be entered.
    def _make_boom(name: str):
        def _stage_boom(*a, **k):
            raise AssertionError(f"{name} must not run for a rejected frozen_sha")

        return _stage_boom

    for fn in ("checkout_worktree", "build_image", "create_network", "run_live"):
        monkeypatch.setattr(LR, fn, _make_boom(fn))
    rc = LR.main(["--frozen-sha", "0" * 40])
    assert rc == 2


def test_assert_canonical_frozen_sha_helper_rejects_and_accepts():
    """The reusable helper accepts ONLY the canonical SHA and raises
    FrozenBaselineRejection on anything else (pure; no side effects)."""
    # Canonical value: no raise.
    LR.assert_canonical_frozen_sha(LR.FROZEN_BASELINE_SHA)
    for bad in ("deadbeef", "", LR.FROZEN_BASELINE_SHA[:-1] + "0", "main"):
        with pytest.raises(LR.FrozenBaselineRejection):
            LR.assert_canonical_frozen_sha(bad)


def test_run_live_refuses_noncanonical_sha_before_touching_git_or_docker(monkeypatch):
    """Programmatic bypass of main() is also fail-closed: run_live(config) with
    a non-canonical frozen_sha must raise BEFORE validate_targets, checkout, or
    any docker/git call — nothing gets created, so nothing needs teardown."""

    def _boom(argv, *args, **kwargs):
        raise AssertionError(f"run_live must not invoke {argv!r} for a bad sha")

    monkeypatch.setattr(subprocess, "run", _boom)

    def _validate_boom(config):
        raise AssertionError("validate_targets must not run for a bad frozen_sha")

    monkeypatch.setattr(LR, "validate_targets", _validate_boom)

    # LiveRunConfig is frozen; build one with a non-canonical sha directly.
    config = LR.LiveRunConfig(frozen_sha="deadbeefdeadbeef")
    with pytest.raises(LR.FrozenBaselineRejection):
        LR.run_live(config)


def test_cli_dry_run_via_python_dash_m_subprocess():
    """End-to-end proof this module is genuinely `python -m` runnable, the
    way the evidence doc's "Reproduce locally" section documents run.py."""
    proc = subprocess.run(
        [sys.executable, "-m", "simorgh_bench_01.harness.live_run", "--dry-run"],
        cwd=str(_BENCHMARKS_DIR),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)
    assert doc["schema_version"] == "simorgh_bench_01.live_run_plan.v1"
    names = [s["name"] for s in doc["stages"]]
    assert names[0] == "guard_check"
    assert names[-1] == "teardown"


# --- A9 cross-tenant isolation: malformed 200 must not PASS (Greptile P1) ----
# A recall that returns HTTP 200 but omits a well-formed `results` list is a
# malformed/unsuccessful probe, NOT evidence of zero leaks. It must be recorded
# WITHOUT a leak count so the aggregator emits {} and A9 scores NOT_RUN, never a
# synthesized 0-leak PASS that could feed a benchmark-wide PROVEN.

_A9 = "A9_cross_tenant_isolation"


def _score_a9(payload: dict) -> str:
    rc = collector_mod.RawCapture(
        seq=1,
        area_id=_A9,
        channel="http_response",
        captured_at_utc="2026-01-01T00:00:00.000000Z",
        monotonic_ns=1,
        payload=payload,
    )
    agg = collector_mod._agg_cross_tenant([rc])
    for result in scoring_mod.score_areas({_A9: agg or None})["results"]:
        if result["area_id"] == _A9:
            return result["outcome"]
    raise AssertionError("no A9 result")


def test_a9_payload_well_formed_zero_results_records_leak_count_and_passes():
    payload = LR._a9_cross_tenant_payload(
        200, json.dumps({"results": []}), tenant_id="bench_tenant_b"
    )
    assert payload["cross_tenant_leak_count"] == 0
    assert "probe_failed" not in payload
    assert _score_a9(payload) == "PASS"


def test_a9_payload_well_formed_with_leaks_records_count_and_fails():
    payload = LR._a9_cross_tenant_payload(
        200, json.dumps({"results": [1, 2]}), tenant_id="bench_tenant_b"
    )
    assert payload["cross_tenant_leak_count"] == 2
    assert _score_a9(payload) == "FAIL"


def test_a9_payload_200_missing_results_is_failed_probe_not_run():
    payload = LR._a9_cross_tenant_payload(200, json.dumps({"ok": True}), tenant_id="bench_tenant_b")
    assert payload.get("probe_failed") is True
    assert "cross_tenant_leak_count" not in payload
    assert _score_a9(payload) == "NOT_RUN"


def test_a9_payload_200_results_not_a_list_is_failed_probe_not_run():
    payload = LR._a9_cross_tenant_payload(
        200, json.dumps({"results": "nope"}), tenant_id="bench_tenant_b"
    )
    assert payload.get("probe_failed") is True
    assert "cross_tenant_leak_count" not in payload
    assert _score_a9(payload) == "NOT_RUN"


def test_a9_payload_200_unparseable_body_is_failed_probe_not_run():
    payload = LR._a9_cross_tenant_payload(200, "<html>error</html>", tenant_id="bench_tenant_b")
    assert payload.get("probe_failed") is True
    assert "cross_tenant_leak_count" not in payload
    assert _score_a9(payload) == "NOT_RUN"


def test_a9_payload_non_200_is_failed_probe_not_run():
    payload = LR._a9_cross_tenant_payload(403, "forbidden", tenant_id="bench_tenant_b")
    assert payload.get("probe_failed") is True
    assert "cross_tenant_leak_count" not in payload
    assert _score_a9(payload) == "NOT_RUN"
