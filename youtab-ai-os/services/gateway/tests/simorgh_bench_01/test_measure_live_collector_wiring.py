"""Measure-path integration + scoring-completeness tests (SIMORGH-BENCH-01 P1s).

Covers the two Greptile P1 defects:

* run.py: the documented ``measure`` command now INVOKES the committed Live
  Collector (via an injectable callable, default ``_default_live_collect``) and
  fails closed when it cannot complete — it never turns an unavailable/empty live
  run into a passing result.
* scoring.py: an aggregate result can never be ``proven`` while any MEASURABLE_NOW
  area is NOT_RUN, even when another area passes.

All positive tests inject a FAKE collector — no Docker, no network, no real
benchmark is performed or claimed. A1-A13 real-run status is unchanged by these
tests.
"""

from __future__ import annotations

import json

import pytest

from simorgh_bench_01.harness import areas as A
from simorgh_bench_01.harness import run as R
from simorgh_bench_01.harness import scoring as S


def _all_pass_observations() -> dict[str, dict]:
    """Passing observations for EVERY MEASURABLE_NOW area (matches scoring.py)."""
    return {
        "A1_chat_stream_ttft": {"ttft_samples_ms": [10.0, 12.0]},
        "A2_completion_tokens": {"completion_tokens": [5, 6], "all_reported": True},
        "A3_saw_done_correctness": {"answered": 2, "truncated": 0, "mismatches": 0},
        "A4_usage_honesty": {"turns": 2, "estimated_published_as_measured": 0},
        "A5_token_throughput_rate": {"counter_delta": 100, "window_seconds": 10.0},
        "A6_memory_write_recall_reflect": {
            "recall_hits": 2,
            "min_hits": 1,
            "reflect_nonempty": True,
        },
        "A7_memory_temporal_supersession": {"prefers_newer": True},
        "A8_memory_contradiction": {"surfaced_or_resolved": True},
        "A9_cross_tenant_isolation": {"cross_tenant_leak_count_single_probe": 0},
        "A10_pg_qdrant_recall": {"pg_recall_ok": True, "qdrant_recall_ok": True},
        "A11_observability_selfcheck": {"missing_metrics": [], "pii_labels": []},
        "A12_latency_distributions": {"latency_samples_ms": [20.0, 25.0]},
        "A13_error_timeout_cancel_retry": {"observed_outcomes": ["ok"], "unexpected": 0},
    }


def _fake_collector(observations, sut_sha=R.FROZEN_BASELINE_SHA):
    def _collect(_operator_sut_sha):
        return {"observations": observations, "provenance": {"sut_sha": sut_sha}}

    return _collect


# --------------------------------------------------------------------------
# Defect 1 — measure invokes the Live Collector / fails closed
# --------------------------------------------------------------------------


def test_measure_invokes_injected_collector_and_marks_live(tmp_path):
    obs = {"A3_saw_done_correctness": {"answered": 1, "truncated": 0, "mismatches": 0}}
    rc = R.run(
        "measure",
        None,
        str(tmp_path / "out"),
        sut_sha=R.FROZEN_BASELINE_SHA,
        live_collector=_fake_collector(obs),
    )
    assert rc == 0
    doc = json.loads((tmp_path / "out" / "raw_results.json").read_text())
    assert doc["live_collection_performed"] is True
    assert doc["provenance_source"] == "live"
    assert doc["any_area_measured"] is True
    # A single area is not the full measurable surface -> honest partial, not PROVEN.
    assert doc["status"] == "IMPLEMENTED_NOT_PROVEN"


def test_measure_proven_reachable_with_full_live_collection(tmp_path):
    """A genuine, complete, frozen-baseline in-run collection CAN reach PROVEN."""
    rc = R.run(
        "measure",
        None,
        str(tmp_path / "out"),
        sut_sha=R.FROZEN_BASELINE_SHA,
        live_collector=_fake_collector(_all_pass_observations()),
    )
    assert rc == 0
    doc = json.loads((tmp_path / "out" / "raw_results.json").read_text())
    assert doc["live_collection_performed"] is True
    assert doc["all_measurable_areas_ran"] is True
    assert doc["sut_matches_frozen_baseline"] is True
    assert doc["status"] == "PROVEN"


def test_measure_fails_closed_when_collector_unavailable(capsys, tmp_path):
    def _boom(_sut):
        raise R.LiveCollectionUnavailable("docker not available")

    rc = R.run(
        "measure", None, str(tmp_path / "out"), sut_sha=R.FROZEN_BASELINE_SHA, live_collector=_boom
    )
    assert rc == 3
    err = capsys.readouterr().err
    assert "could not perform a live collection" in err
    assert "NOT_RUN, not a passing empty result" in err
    # No scorecard artifact written on the fail-closed path.
    assert not (tmp_path / "out" / "raw_results.json").exists()


def test_measure_fails_closed_on_empty_observations(capsys, tmp_path):
    rc = R.run(
        "measure",
        None,
        str(tmp_path / "out"),
        sut_sha=R.FROZEN_BASELINE_SHA,
        live_collector=_fake_collector({}),
    )
    assert rc == 3
    err = capsys.readouterr().err
    assert "no observations" in err or "empty" in err


def test_measure_partial_live_run_is_not_proven(tmp_path):
    partial = _all_pass_observations()
    del partial["A1_chat_stream_ttft"]  # one measurable area omitted -> NOT_RUN
    rc = R.run(
        "measure",
        None,
        str(tmp_path / "out"),
        sut_sha=R.FROZEN_BASELINE_SHA,
        live_collector=_fake_collector(partial),
    )
    assert rc == 0
    doc = json.loads((tmp_path / "out" / "raw_results.json").read_text())
    assert doc["all_measurable_areas_ran"] is False
    assert doc["status"] == "IMPLEMENTED_NOT_PROVEN"


def test_measure_sut_identity_mismatch_is_not_proven(tmp_path):
    # Full passing observations, but the collector-stamped provenance is NOT the
    # frozen baseline -> can never be PROVEN frozen-baseline evidence.
    rc = R.run(
        "measure",
        None,
        str(tmp_path / "out"),
        sut_sha=R.FROZEN_BASELINE_SHA,
        live_collector=_fake_collector(_all_pass_observations(), sut_sha="dead" * 10),
    )
    assert rc == 0
    doc = json.loads((tmp_path / "out" / "raw_results.json").read_text())
    assert doc["sut_matches_frozen_baseline"] is False
    assert doc["status"] == "IMPLEMENTED_NOT_PROVEN"


def test_default_collector_refuses_to_run_docker_without_optin(monkeypatch):
    monkeypatch.delenv("SIMORGH_BENCH_LIVE_RUN", raising=False)
    with pytest.raises(R.LiveCollectionUnavailable) as exc:
        R._default_live_collect(R.FROZEN_BASELINE_SHA)
    assert "not authorized" in str(exc.value)


# --------------------------------------------------------------------------
# Defect 2 — scoring completeness: one PASS cannot hide a measurable NOT_RUN
# --------------------------------------------------------------------------


def test_one_pass_cannot_hide_a_measurable_not_run():
    # Exactly the defect: A9 passes, every other measurable area is NOT_RUN, 0 FAIL.
    sc = S.score_areas({"A9_cross_tenant_isolation": {"cross_tenant_leak_count_single_probe": 0}})
    assert sc["counts"]["PASS"] >= 1
    assert sc["counts"]["FAIL"] == 0
    assert sc["measurable_not_run"] > 0
    assert sc["proven"] is False


def test_proven_only_when_every_measurable_area_ran_and_passed():
    sc = S.score_areas(_all_pass_observations())
    assert sc["measurable_not_run"] == 0
    assert sc["counts"]["FAIL"] == 0
    assert sc["proven"] is True


def test_a_single_fail_blocks_proven_even_if_complete():
    obs = _all_pass_observations()
    obs["A6_memory_write_recall_reflect"] = {
        "recall_hits": 0,
        "min_hits": 1,
        "reflect_nonempty": False,
    }
    sc = S.score_areas(obs)
    assert sc["counts"]["FAIL"] >= 1
    assert sc["proven"] is False


def test_blocked_areas_never_count_as_incomplete_measurable():
    # N1-N4 are BLOCKED; they must not push measurable_not_run above 0 on a full
    # measurable pass.
    sc = S.score_areas(_all_pass_observations())
    blocked = [r for r in sc["results"] if r["outcome"] == "BLOCKED"]
    assert len(blocked) == len(A.BLOCKED_AREAS)
    assert sc["measurable_not_run"] == 0


def test_present_but_empty_observation_scores_not_run_not_pass():
    # Greptile P1 (round 3): A3/A4/A11/A13 must NOT default absent decisive
    # fields to a PASS. A present-but-empty observation is no evidence -> NOT_RUN.
    for area in (
        "A3_saw_done_correctness",
        "A4_usage_honesty",
        "A11_observability_selfcheck",
        "A13_error_timeout_cancel_retry",
    ):
        sc = S.score_areas({area: {}})
        r = next(x for x in sc["results"] if x["area_id"] == area)
        assert r["outcome"] == "NOT_RUN", f"{area} empty obs -> {r['outcome']}, expected NOT_RUN"
        # And an empty-observation area can never make the run proven.
        assert sc["proven"] is False
    # A proper observation for each still PASSes (no false NOT_RUN regression).
    full = S.score_areas(_all_pass_observations())
    for area in (
        "A3_saw_done_correctness",
        "A4_usage_honesty",
        "A11_observability_selfcheck",
        "A13_error_timeout_cancel_retry",
    ):
        r = next(x for x in full["results"] if x["area_id"] == area)
        assert r["outcome"] == "PASS"


def test_a11_empty_list_with_key_present_is_a_real_pass():
    # Distinguish "no scrape" (key absent -> NOT_RUN) from "scrape found nothing
    # missing" (key present, empty list -> PASS).
    sc = S.score_areas({"A11_observability_selfcheck": {"missing_metrics": [], "pii_labels": []}})
    r = next(x for x in sc["results"] if x["area_id"] == "A11_observability_selfcheck")
    assert r["outcome"] == "PASS"


# --------------------------------------------------------------------------
# Collector aggregators must not synthesize decisive keys from empty captures
# (Greptile P1 round 3 collector half) — end-to-end aggregate -> score.
# --------------------------------------------------------------------------

from simorgh_bench_01.harness import collector as C  # noqa: E402


def _cap(area_id, payload, seq=0):
    return C.RawCapture(
        seq=seq,
        area_id=area_id,
        channel="test",
        captured_at_utc="2026-09-05T00:00:00Z",
        monotonic_ns=seq,
        payload=payload,
    )


def test_aggregator_emits_no_decisive_keys_for_evidence_less_captures():
    # A capture with NO decisive payload for A3/A4/A11 must aggregate to {} so
    # the scorer records NOT_RUN — not a synthesized zero/empty PASS.
    for area in (
        "A3_saw_done_correctness",
        "A4_usage_honesty",
        "A11_observability_selfcheck",
    ):
        agg = C._aggregate([_cap(area, {"unrelated": 1})])
        assert agg[area] == {}, f"{area} evidence-less capture synthesized keys: {agg[area]}"
        r = next(x for x in S.score_areas(agg)["results"] if x["area_id"] == area)
        assert r["outcome"] == "NOT_RUN"


def test_aggregator_keeps_real_evidence_scorable():
    agg = C._aggregate(
        [
            # A COMPLETE A3 record states all three outcome flags.
            _cap(
                "A3_saw_done_correctness",
                {"answered": True, "truncated": False, "mismatch": False},
            ),
            _cap("A4_usage_honesty", {"estimated_published_as_measured": False}),
            _cap("A11_observability_selfcheck", {"missing_metrics": [], "pii_labels": []}),
        ]
    )
    results = {r["area_id"]: r["outcome"] for r in S.score_areas(agg)["results"]}
    assert results["A3_saw_done_correctness"] == "PASS"
    assert results["A4_usage_honesty"] == "PASS"
    assert results["A11_observability_selfcheck"] == "PASS"


def test_partial_capture_is_not_run_not_a_synthesized_pass():
    # Greptile P1 (round 6): a PARTIAL capture must not synthesize the absent
    # decisive fields into a PASS. A3 with only 'answered', A11 with only
    # 'missing_metrics' -> aggregate to {} -> NOT_RUN.
    a3 = C._aggregate([_cap("A3_saw_done_correctness", {"answered": True})])
    assert a3["A3_saw_done_correctness"] == {}
    r = next(x for x in S.score_areas(a3)["results"] if x["area_id"] == "A3_saw_done_correctness")
    assert r["outcome"] == "NOT_RUN"

    a11 = C._aggregate([_cap("A11_observability_selfcheck", {"missing_metrics": []})])
    assert a11["A11_observability_selfcheck"] == {}
    r = next(
        x for x in S.score_areas(a11)["results"] if x["area_id"] == "A11_observability_selfcheck"
    )
    assert r["outcome"] == "NOT_RUN"


def test_a9_failed_probe_is_not_run_not_a_zero_leak_pass():
    # Greptile P1 (round 5): a failed/unsupported cross-tenant probe records NO
    # leak count; it must score NOT_RUN, never a synthesized 0-leak PASS.
    agg = C._aggregate(
        [_cap("A9_cross_tenant_isolation", {"probe_failed": True, "http_status": 503})]
    )
    assert agg["A9_cross_tenant_isolation"] == {}
    r = next(
        x for x in S.score_areas(agg)["results"] if x["area_id"] == "A9_cross_tenant_isolation"
    )
    assert r["outcome"] == "NOT_RUN"


def test_a9_real_probe_scores_pass_or_fail_by_leak_count():
    clean = C._aggregate([_cap("A9_cross_tenant_isolation", {"cross_tenant_leak_count": 0})])
    r = next(
        x for x in S.score_areas(clean)["results"] if x["area_id"] == "A9_cross_tenant_isolation"
    )
    assert r["outcome"] == "PASS"
    leaked = C._aggregate([_cap("A9_cross_tenant_isolation", {"cross_tenant_leak_count": 2})])
    r = next(
        x for x in S.score_areas(leaked)["results"] if x["area_id"] == "A9_cross_tenant_isolation"
    )
    assert r["outcome"] == "FAIL"
