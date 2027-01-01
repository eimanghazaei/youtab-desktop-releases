"""Scoring determinism + NOT_RUN/BLOCKED honesty for SIMORGH-BENCH-01.

Runs WITHOUT any real backend: scoring is pure.
"""

from __future__ import annotations

import json

from simorgh_bench_01.harness import areas as areas_mod
from simorgh_bench_01.harness import scoring as scoring_mod
from simorgh_bench_01.harness.stats import rate_per_second


def _canon(doc: dict) -> str:
    return json.dumps(doc, sort_keys=True, ensure_ascii=False)


def test_scoring_is_deterministic_for_fixed_observations():
    observations = {
        "A1_chat_stream_ttft": {"ttft_samples_ms": [12.0, 15.5, 20.0, 9.0]},
        "A9_cross_tenant_isolation": {"cross_tenant_leak_count_single_probe": 0},
        "A6_memory_write_recall_reflect": {
            "recall_hits": 2,
            "min_hits": 1,
            "reflect_nonempty": True,
        },
    }
    first = scoring_mod.score_areas(observations)
    second = scoring_mod.score_areas(observations)
    assert _canon(first) == _canon(second)


def test_empty_observations_yield_not_run_and_blocked_only():
    card = scoring_mod.score_areas({})
    by_outcome: dict[str, set[str]] = {}
    for r in card["results"]:
        by_outcome.setdefault(r["outcome"], set()).add(r["area_id"])
    # Every measurable area is NOT_RUN; every blocked area is BLOCKED.
    assert by_outcome.get("NOT_RUN", set()) == set(areas_mod.MEASURABLE_AREA_IDS)
    assert by_outcome.get("BLOCKED", set()) == set(areas_mod.BLOCKED_AREA_IDS)
    assert "PASS" not in by_outcome
    assert "FAIL" not in by_outcome
    assert card["proven"] is False


def test_blocked_areas_can_never_be_upgraded_to_pass():
    """Even if someone hands a blocked area an 'observation', it stays BLOCKED."""
    forged = {
        area_id: {"cross_tenant_leak_count_single_probe": 0}
        for area_id in areas_mod.BLOCKED_AREA_IDS
    }
    card = scoring_mod.score_areas(forged)
    for r in card["results"]:
        if r["area_id"] in areas_mod.BLOCKED_AREA_IDS:
            assert r["outcome"] == "BLOCKED"


def test_cross_tenant_leak_fails_closed():
    leak = scoring_mod.score_areas(
        {"A9_cross_tenant_isolation": {"cross_tenant_leak_count_single_probe": 1}}
    )
    a9 = next(r for r in leak["results"] if r["area_id"] == "A9_cross_tenant_isolation")
    assert a9["outcome"] == "FAIL"
    # Unmeasured (missing count = a failed/unsupported probe) must never PASS.
    # It scores NOT_RUN (not a false FAIL): the probe did not measure isolation,
    # and NOT_RUN of a MEASURABLE_NOW area already blocks a benchmark-wide PROVEN
    # via the completeness rule. Both outcomes are "never PASS"; NOT_RUN is the
    # honest one (Greptile P1 round 5: a failed probe is not evidence of a leak).
    unmeasured = scoring_mod.score_areas({"A9_cross_tenant_isolation": {}})
    a9u = next(r for r in unmeasured["results"] if r["area_id"] == "A9_cross_tenant_isolation")
    assert a9u["outcome"] == "NOT_RUN"
    assert unmeasured["proven"] is False


def test_cross_tenant_leak_detail_uses_the_explicit_single_probe_key():
    """The scored detail always reports the explicit-scope key, never the bare
    legacy name, so a fresh scorecard is never ambiguous about A9's scope."""
    card = scoring_mod.score_areas(
        {"A9_cross_tenant_isolation": {"cross_tenant_leak_count_single_probe": 0}}
    )
    a9 = next(r for r in card["results"] if r["area_id"] == "A9_cross_tenant_isolation")
    assert a9["detail"] == {"cross_tenant_leak_count_single_probe": 0}
    assert "cross_tenant_leak_count" not in a9["detail"]


def test_cross_tenant_legacy_field_name_still_scores_for_backward_compatibility():
    """An already-committed evidence file (e.g.
    benchmarks/simorgh_bench_01/evidence/2026-09-04_isolated_local_run_collector_result.json)
    was produced BEFORE this observation field was renamed to make its
    single-probe scope explicit. Renaming the scoring contract must not
    silently regress that file's genuine PASS to NOT_RUN/FAIL."""
    legacy_pass = scoring_mod.score_areas(
        {"A9_cross_tenant_isolation": {"cross_tenant_leak_count": 0}}
    )
    a9 = next(r for r in legacy_pass["results"] if r["area_id"] == "A9_cross_tenant_isolation")
    assert a9["outcome"] == "PASS"

    legacy_fail = scoring_mod.score_areas(
        {"A9_cross_tenant_isolation": {"cross_tenant_leak_count": 2}}
    )
    a9f = next(r for r in legacy_fail["results"] if r["area_id"] == "A9_cross_tenant_isolation")
    assert a9f["outcome"] == "FAIL"

    # When BOTH keys are present, the explicit-scope key wins.
    both = scoring_mod.score_areas(
        {
            "A9_cross_tenant_isolation": {
                "cross_tenant_leak_count_single_probe": 0,
                "cross_tenant_leak_count": 99,
            }
        }
    )
    a9b = next(r for r in both["results"] if r["area_id"] == "A9_cross_tenant_isolation")
    assert a9b["outcome"] == "PASS"


def test_zero_window_throughput_is_not_fabricated():
    """A single-frame / zero-duration stream must yield NOT_MEASURED, not a rate."""
    assert rate_per_second(50, 0.0) == "NOT_MEASURED"
    assert rate_per_second(50, -1.0) == "NOT_MEASURED"
    card = scoring_mod.score_areas(
        {"A5_token_throughput_rate": {"counter_delta": 50, "window_seconds": 0.0}}
    )
    a5 = next(r for r in card["results"] if r["area_id"] == "A5_token_throughput_rate")
    assert a5["outcome"] == "NOT_RUN"
    assert a5["detail"]["tokens_per_second"] == "NOT_MEASURED"
    # A positive window DOES produce a rate.
    card2 = scoring_mod.score_areas(
        {"A5_token_throughput_rate": {"counter_delta": 50, "window_seconds": 2.0}}
    )
    a5b = next(r for r in card2["results"] if r["area_id"] == "A5_token_throughput_rate")
    assert a5b["outcome"] == "PASS"
    assert a5b["detail"]["tokens_per_second"] == 25.0


def test_usage_honesty_fails_when_estimate_published_as_measured():
    card = scoring_mod.score_areas(
        {"A4_usage_honesty": {"turns": 5, "estimated_published_as_measured": 1}}
    )
    a4 = next(r for r in card["results"] if r["area_id"] == "A4_usage_honesty")
    assert a4["outcome"] == "FAIL"


def test_usage_honesty_missing_decisive_field_is_not_run_not_pass():
    """A4 present-but-partial: ``turns`` recorded but the decisive
    ``estimated_published_as_measured`` count ABSENT must score NOT_RUN, never a
    default zero-bad PASS. Guarding only on ``turns`` would default the decisive
    count to 0 and pass unsupported."""
    card = scoring_mod.score_areas({"A4_usage_honesty": {"turns": 3}})
    a4 = next(r for r in card["results"] if r["area_id"] == "A4_usage_honesty")
    assert a4["outcome"] == "NOT_RUN"
    assert card["proven"] is False


def test_usage_honesty_both_fields_present_scores_pass_and_fail():
    """With BOTH decisive fields present the happy/sad paths are unchanged:
    bad=0 -> PASS, bad>0 -> FAIL."""
    clean = scoring_mod.score_areas(
        {"A4_usage_honesty": {"turns": 4, "estimated_published_as_measured": 0}}
    )
    a4_pass = next(r for r in clean["results"] if r["area_id"] == "A4_usage_honesty")
    assert a4_pass["outcome"] == "PASS"

    dishonest = scoring_mod.score_areas(
        {"A4_usage_honesty": {"turns": 4, "estimated_published_as_measured": 2}}
    )
    a4_fail = next(r for r in dishonest["results"] if r["area_id"] == "A4_usage_honesty")
    assert a4_fail["outcome"] == "FAIL"


def test_error_timeout_missing_unexpected_field_is_not_run_not_pass():
    """A13 present-but-partial: outcomes observed but the decisive ``unexpected``
    count ABSENT must score NOT_RUN, never a default zero-unexpected PASS."""
    card = scoring_mod.score_areas(
        {"A13_error_timeout_cancel_retry": {"observed_outcomes": ["timeout"]}}
    )
    a13 = next(r for r in card["results"] if r["area_id"] == "A13_error_timeout_cancel_retry")
    assert a13["outcome"] == "NOT_RUN"
    assert card["proven"] is False


def test_error_timeout_both_fields_present_scores_pass_and_fail():
    """With a non-empty ``observed_outcomes`` AND the decisive ``unexpected``
    count present: unexpected=0 -> PASS, unexpected>0 -> FAIL."""
    clean = scoring_mod.score_areas(
        {
            "A13_error_timeout_cancel_retry": {
                "observed_outcomes": ["timeout", "retry"],
                "unexpected": 0,
            }
        }
    )
    a13_pass = next(r for r in clean["results"] if r["area_id"] == "A13_error_timeout_cancel_retry")
    assert a13_pass["outcome"] == "PASS"

    bad = scoring_mod.score_areas(
        {
            "A13_error_timeout_cancel_retry": {
                "observed_outcomes": ["timeout"],
                "unexpected": 1,
            }
        }
    )
    a13_fail = next(r for r in bad["results"] if r["area_id"] == "A13_error_timeout_cancel_retry")
    assert a13_fail["outcome"] == "FAIL"


def test_missing_decisive_field_can_never_yield_pass_for_a4_and_a13():
    """Mutation-style invariant: for A4 and A13, dropping the decisive bad-count
    field from ANY otherwise-passing observation must never leave a PASS. The
    volume field alone (turns / observed_outcomes) is not evidence of a clean
    verdict — a present-but-partial observation must degrade to NOT_RUN."""
    cases = [
        # (area_id, volume-only observation missing the decisive count)
        ("A4_usage_honesty", {"turns": 7}),
        ("A4_usage_honesty", {"turns": 0}),
        ("A13_error_timeout_cancel_retry", {"observed_outcomes": ["timeout"]}),
        ("A13_error_timeout_cancel_retry", {"observed_outcomes": ["cancel", "retry"]}),
    ]
    for area_id, obs in cases:
        card = scoring_mod.score_areas({area_id: obs})
        r = next(rr for rr in card["results"] if rr["area_id"] == area_id)
        assert r["outcome"] != "PASS", (area_id, obs, r["outcome"])
        assert r["outcome"] == "NOT_RUN", (area_id, obs, r["outcome"])


def test_observability_pii_label_fails():
    card = scoring_mod.score_areas(
        {"A11_observability_selfcheck": {"missing_metrics": [], "pii_labels": ["user_id"]}}
    )
    a11 = next(r for r in card["results"] if r["area_id"] == "A11_observability_selfcheck")
    assert a11["outcome"] == "FAIL"


def test_proven_requires_a_real_pass_no_fail_and_no_measurable_not_run():
    # Completeness rule (scoring P1): a single PASS must NOT earn proven while
    # other MEASURABLE_NOW areas are NOT_RUN — a partial run is never proven.
    partial = scoring_mod.score_areas(
        {"A9_cross_tenant_isolation": {"cross_tenant_leak_count_single_probe": 0}}
    )
    assert partial["counts"]["PASS"] >= 1
    assert partial["counts"]["FAIL"] == 0
    assert partial["measurable_not_run"] > 0
    assert partial["proven"] is False
    # A fail also blocks proven.
    mixed = scoring_mod.score_areas(
        {
            "A9_cross_tenant_isolation": {"cross_tenant_leak_count_single_probe": 0},
            "A4_usage_honesty": {"turns": 1, "estimated_published_as_measured": 1},
        }
    )
    assert mixed["proven"] is False


def test_throughput_missing_counter_delta_is_not_run_not_pass():
    """A5 present-but-partial: a window recorded but the decisive ``counter_delta``
    ABSENT must score NOT_RUN, never a synthesized 0 tok/s PASS. Guarding only via
    defaults (delta->0) would let ``{"window_seconds": 5.0}`` pass unsupported —
    A5 has no FAIL branch, so any positive window would otherwise always PASS."""
    card = scoring_mod.score_areas({"A5_token_throughput_rate": {"window_seconds": 5.0}})
    a5 = next(r for r in card["results"] if r["area_id"] == "A5_token_throughput_rate")
    assert a5["outcome"] == "NOT_RUN"
    assert card["proven"] is False


def test_throughput_missing_window_is_not_run():
    """The symmetric partial: a counter_delta with no window is also incomplete."""
    card = scoring_mod.score_areas({"A5_token_throughput_rate": {"counter_delta": 100}})
    a5 = next(r for r in card["results"] if r["area_id"] == "A5_token_throughput_rate")
    assert a5["outcome"] == "NOT_RUN"


def test_throughput_both_fields_present_scores_pass():
    """Happy path intact: both decisive fields present with a positive window."""
    card = scoring_mod.score_areas(
        {"A5_token_throughput_rate": {"counter_delta": 100, "window_seconds": 2.0}}
    )
    a5 = next(r for r in card["results"] if r["area_id"] == "A5_token_throughput_rate")
    assert a5["outcome"] == "PASS"


def test_throughput_present_zero_window_still_not_run():
    """A present but zero-duration window is honestly refused (rate not fabricated)."""
    card = scoring_mod.score_areas(
        {"A5_token_throughput_rate": {"counter_delta": 100, "window_seconds": 0.0}}
    )
    a5 = next(r for r in card["results"] if r["area_id"] == "A5_token_throughput_rate")
    assert a5["outcome"] == "NOT_RUN"
