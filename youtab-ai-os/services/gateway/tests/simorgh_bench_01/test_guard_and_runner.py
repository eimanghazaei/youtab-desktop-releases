"""Synthetic-only guard + runner honesty for SIMORGH-BENCH-01.

Runs WITHOUT any real backend: the guard is offline (URL inspection only) and the
runner is exercised in selftest / dry-measure modes that never connect.
"""

from __future__ import annotations

import json

import pytest

from simorgh_bench_01.harness import guard as guard_mod
from simorgh_bench_01.harness import run as run_mod


def test_guard_refuses_non_disposable_database():
    with pytest.raises(guard_mod.GuardRejection):
        guard_mod.assert_disposable_database("postgresql://u:p@localhost:5432/customers")


def test_guard_refuses_production_marked_host():
    with pytest.raises(guard_mod.GuardRejection):
        guard_mod.assert_disposable_database("postgresql://u:p@db.prod.youtab.ai:5432/youtab_ai")


def test_guard_refuses_non_loopback_without_optin(monkeypatch):
    monkeypatch.delenv(guard_mod.NONLOCAL_OPT_IN_ENV, raising=False)
    with pytest.raises(guard_mod.GuardRejection):
        guard_mod.assert_disposable_database("postgresql://u:p@10.0.0.9:5432/youtab_ai")


def test_guard_refuses_hostless_socket_url():
    with pytest.raises(guard_mod.GuardRejection):
        guard_mod.assert_disposable_database("postgresql:///youtab_ai")


def test_guard_accepts_disposable_loopback():
    # Must not raise.
    guard_mod.assert_disposable_database("postgresql://u:p@127.0.0.1:5432/youtab_simorgh_bench_01")
    guard_mod.assert_disposable_service("http://localhost:6333", "qdrant")


def test_guard_nonlocal_optin_still_rejects_production_marker(monkeypatch):
    """The opt-in is for an isolated CI network, never for a production host."""
    monkeypatch.setenv(guard_mod.NONLOCAL_OPT_IN_ENV, "1")
    with pytest.raises(guard_mod.GuardRejection):
        guard_mod.assert_disposable_service("http://qdrant.production.internal:6333", "qdrant")


def test_runner_selftest_is_implemented_not_proven(capsys):
    rc = run_mod.main(["selftest"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["raw_results"]["status"] == "IMPLEMENTED_NOT_PROVEN"
    assert doc["scorecard"]["proven"] is False
    assert doc["raw_results"]["guard_selfcheck"]["ok"] is True
    # 13 measurable NOT_RUN + 4 blocked BLOCKED, zero PASS/FAIL.
    counts = doc["scorecard"]["counts"]
    assert counts["NOT_RUN"] == 13
    assert counts["BLOCKED"] == 4
    assert counts["PASS"] == 0
    assert counts["FAIL"] == 0


def test_runner_measure_without_observations_fails_loud(capsys, monkeypatch):
    # measure must MEASURE. With no observations file it INVOKES the committed
    # Live Collector; when a real live collection is not authorized/available in
    # this environment it fails loud (exit 3, fail-closed) rather than emitting an
    # all-NOT_RUN scorecard dressed up as a measurement. It must NOT implicitly
    # build/run a Docker stack (SIMORGH_BENCH_LIVE_RUN is unset here).
    for var in ("DATABASE_URL", "QDRANT_URL", "SIMORGH_BENCH_GATEWAY_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("SIMORGH_BENCH_LIVE_RUN", raising=False)
    rc = run_mod.main(["measure"])
    assert rc == 3
    err = capsys.readouterr().err
    assert "could not perform a live collection" in err
    assert "NOT_RUN, not a passing empty result" in err


def test_measure_never_proven_when_sut_is_not_the_frozen_baseline(tmp_path, monkeypatch):
    # Even with observations that would score PASS, a SUT built from a DIFFERENT
    # commit can never be emitted as frozen-baseline PROVEN evidence.
    from simorgh_bench_01.harness import run as R

    obs_file = tmp_path / "obs.json"
    # A single real observation so measure has something to score (any_measured).
    obs_file.write_text(json.dumps({"observations": {"A3_streaming_saw_done": {"saw_done": True}}}))
    rc = R.run(
        "measure",
        str(obs_file),
        str(tmp_path / "out"),
        sut_sha="deadbeef0000000000000000000000000000dead",
    )
    assert rc == 0
    doc = json.loads((tmp_path / "out" / "raw_results.json").read_text())
    assert doc["sut_matches_frozen_baseline"] is False
    assert doc["status"] == "IMPLEMENTED_NOT_PROVEN"
    assert any("frozen baseline" in n for n in doc["notes"])


def test_cli_sut_sha_alone_is_not_enough_without_embedded_provenance(tmp_path):
    # A matching --sut-sha is a SELF-ASSERTION. Without the observations carrying
    # their own provenance.sut_sha, the run can NOT be PROVEN frozen-baseline.
    from simorgh_bench_01.harness import run as R

    obs_file = tmp_path / "obs.json"
    obs_file.write_text(json.dumps({"observations": {"A3_streaming_saw_done": {"saw_done": True}}}))
    R.run("measure", str(obs_file), str(tmp_path / "out"), sut_sha=R.FROZEN_BASELINE_SHA)
    doc = json.loads((tmp_path / "out" / "raw_results.json").read_text())
    assert doc["sut_sha_asserted"] == R.FROZEN_BASELINE_SHA
    assert doc["sut_sha_observed_provenance"] is None
    assert doc["sut_provenance_trusted"] is False
    assert doc["sut_matches_frozen_baseline"] is False
    assert doc["status"] == "IMPLEMENTED_NOT_PROVEN"
    assert any("self-assertion only" in n for n in doc["notes"])


def test_trusted_provenance_plus_matching_cli_allows_baseline_match(tmp_path):
    # When the observations carry their OWN embedded provenance.sut_sha equal to
    # the frozen baseline AND --sut-sha agrees, the baseline match is satisfied
    # (provenance is trusted, not self-asserted).
    from simorgh_bench_01.harness import run as R

    obs_file = tmp_path / "obs.json"
    obs_file.write_text(
        json.dumps(
            {
                "provenance": {"sut_sha": R.FROZEN_BASELINE_SHA},
                "observations": {"A3_streaming_saw_done": {"saw_done": True}},
            }
        )
    )
    R.run("measure", str(obs_file), str(tmp_path / "out"), sut_sha=R.FROZEN_BASELINE_SHA)
    doc = json.loads((tmp_path / "out" / "raw_results.json").read_text())
    assert doc["sut_sha_observed_provenance"] == R.FROZEN_BASELINE_SHA
    assert doc["sut_provenance_trusted"] is True
    assert doc["sut_matches_frozen_baseline"] is True
    assert doc["any_area_measured"] is True


def test_a_hand_written_file_can_never_be_proven_without_a_live_collector(tmp_path):
    # Even a file that matches provenance AND covers areas is IMPLEMENTED_NOT_PROVEN:
    # a hand-writable --observations file is self-asserted, so it is NOT an in-run
    # live collection (live_performed is False) and can never earn PROVEN. The gate
    # is the runtime `live_performed` signal, not a static switch.
    from simorgh_bench_01.harness import areas as A
    from simorgh_bench_01.harness import run as R

    observations = {a.area_id: {} for a in A.MEASURABLE_NOW_AREAS}  # all areas present
    obs_file = tmp_path / "obs.json"
    obs_file.write_text(
        json.dumps({"provenance": {"sut_sha": R.FROZEN_BASELINE_SHA}, "observations": observations})
    )
    R.run("measure", str(obs_file), str(tmp_path / "out"), sut_sha=R.FROZEN_BASELINE_SHA)
    doc = json.loads((tmp_path / "out" / "raw_results.json").read_text())
    assert doc["all_measurable_areas_ran"] is True
    assert doc["provenance_source"] == "file"
    assert doc["live_collection_performed"] is False
    assert doc["status"] == "IMPLEMENTED_NOT_PROVEN"
    assert any("live collector" in n for n in doc["notes"])


def test_runner_measure_aborts_on_non_disposable_target(capsys, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db.prod.youtab.ai:5432/youtab_ai")
    rc = run_mod.main(["measure"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "refusing to measure" in err


def test_runner_writes_four_artifacts(tmp_path):
    out = tmp_path / "evidence_run"
    rc = run_mod.main(["selftest", "--out-dir", str(out)])
    assert rc == 0
    for name in (
        "raw_results.json",
        "scorecard.json",
        "environment_manifest.json",
        "areas_matrix.json",
    ):
        assert (out / name).is_file(), f"missing artifact {name}"
    manifest = json.loads((out / "environment_manifest.json").read_text())
    assert manifest["frozen_baseline_short_sha"] == "5019eb41"
    assert set(manifest["dataset_sha256"]) == {
        "synthetic_users.json",
        "chat_prompts.jsonl",
        "memory_scenarios.json",
    }


def test_areas_matrix_lists_blocked_reasons():
    matrix = run_mod.areas_matrix()
    blocked_ids = {b["area_id"] for b in matrix["blocked"]}
    assert "N1_memory_explicit_update_delete" in blocked_ids
    assert "N2_knowledge_fabric_retrieval" in blocked_ids
    assert "N3_tool_agent_autonomy" in blocked_ids
    assert "N4_learning_promotion" in blocked_ids
    for b in matrix["blocked"]:
        assert b["reason"], f"blocked area {b['area_id']} lacks a reason"
