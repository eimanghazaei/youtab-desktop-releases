"""Offline tests for the A2/A5 streamed-usage reproof driver.

No real gateway/Ollama required: these pin the driver's PURE logic — the
engine-call / metric parsers and the fail-closed scorer — so the guarantees that
matter (an estimate can never be scored as a measurement; the two independent
observations must agree; a cancelled turn is never throughput) are regression
tested without a backend. The live drive itself is exercised by the operator run
recorded under ``benchmarks/simorgh_bench_01/evidence/``.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from simorgh_bench_01.harness import a2a5_reproof as mod
from simorgh_bench_01.harness import guard as guard_mod


def _cfg(**kw):
    return mod.A2A5Config(turns=kw.pop("turns", 3), warmup=0, **kw)


def _answered_turn(i: int, *, ttft=100.0, total=1100.0, decode=1000.0):
    return mod.TurnResult(
        index=i,
        ttft_ms=ttft,
        total_ms=total,
        decode_ms=decode,
        content_frames=8,
        saw_done=True,
        http_status=200,
        outcome="answered",
    )


def _call(completion: int, *, reported: bool = True, outcome: str = "answered"):
    return mod.EngineCall(
        outcome=outcome,
        provider="ollama",
        model="qwen3.5:9b",
        tier="Eco v.01",
        prompt=780,
        completion=completion,
        reasoning=0,
        cached=0,
        reported=reported,
    )


def test_engine_call_regex_parses_real_line():
    line = (
        "engine_call outcome=answered provider=ollama model=qwen3.5:9b tier=Eco v.01 "
        "prompt_tokens=781 completion_tokens=8 reasoning_tokens=0 "
        "cached_prompt_tokens=0 tokens_reported=True"
    )
    m = mod._ENGINE_CALL_RE.search(line)
    assert m is not None
    assert m.group("outcome") == "answered"
    assert m.group("model") == "qwen3.5:9b"
    assert int(m.group("completion")) == 8
    assert m.group("reported") == "True"


def test_tokens_total_regex_parses_metric_line():
    text = (
        "# HELP youtab_llm_tokens_total total\n"
        'youtab_llm_tokens_total{engine="ollama.qwen3_5_9b",model="qwen3.5:9b",'
        'provider="ollama"} 59.0\n'
    )
    matches = list(mod._TOKENS_TOTAL_RE.finditer(text))
    assert len(matches) == 1
    assert float(matches[0].group("value")) == 59.0


def test_parse_log_ts_parses_docker_rfc3339nano():
    # docker logs -t emits RFC3339Nano with a trailing Z and 9 fractional digits;
    # both a fractional and a whole-second stamp must parse to a UTC epoch
    # (fromisoformat accepts <=6 fractional digits, so nanoseconds are truncated).
    a = mod._parse_log_ts("2026-09-09T10:00:05.123456789Z")
    b = mod._parse_log_ts("2026-09-09T10:00:06Z")
    assert a is not None and b is not None
    assert 0.8 < b - a < 0.9  # ~0.8765s apart, timezone-correct
    assert mod._parse_log_ts("not-a-timestamp") is None


def _ec_line(ts: str, completion: int, reported: bool) -> str:
    return (
        f"{ts} app engine_call outcome=answered provider=ollama model=qwen3.5:9b "
        f"tier=Eco v.01 prompt_tokens=780 completion_tokens={completion} "
        f"reasoning_tokens=0 cached_prompt_tokens=0 tokens_reported={reported}\n"
    )


def test_parse_engine_calls_excludes_post_window_record():
    # Greptile P1 (population scoping), UPPER bound: the log query extends past the
    # terminal metric snapshot to log-read time. A record emitted in that tail — a
    # timeout completing late, or a per-turn retry — is not in the population the
    # metric delta covers and must not be scored. Critically, the OLD trailing-slice
    # selection could keep such a late record and EVICT an earlier in-window record;
    # here that early record is an estimate leak (tokens_reported=False), so eviction
    # would hide the very dishonesty the A2 gate exists to catch. Timestamp-bounding
    # keeps the leak and drops the late record.
    since = datetime.fromisoformat("2026-09-09T10:00:00+00:00").timestamp()
    until = datetime.fromisoformat("2026-09-09T10:00:10+00:00").timestamp()
    text = _ec_line("2026-09-09T10:00:05.100000000Z", 40, False) + _ec_line(
        "2026-09-09T10:00:20.500000000Z", 55, True
    )
    calls = mod._parse_engine_calls(text, since, until)
    assert len(calls) == 1  # only the in-window record is scored
    assert calls[0].reported is False  # the estimate leak is retained, never masked
    assert calls[0].completion == 40
    # No bounds -> both records parse (back-compat for untimestamped callers).
    assert len(mod._parse_engine_calls(text, None, None)) == 2


def test_parse_engine_calls_excludes_pre_window_record():
    # Greptile P1 (population scoping), LOWER bound: `docker logs --since` cannot be
    # trusted to fix the window start — the docker CLI parses a bare timestamp in the
    # client's local timezone, so a naive-UTC --since swept in hours of PRE-run
    # records (earlier probes/attempts), inflating the token sum and population and
    # tripping the fail-closed guards. A record before since_epoch must be trimmed.
    since = datetime.fromisoformat("2026-09-09T10:00:10+00:00").timestamp()
    until = datetime.fromisoformat("2026-09-09T10:00:20+00:00").timestamp()
    text = _ec_line("2026-09-09T10:00:05.000000000Z", 99, True) + _ec_line(  # pre-run
        "2026-09-09T10:00:15.000000000Z",
        42,
        True,  # in-window
    )
    calls = mod._parse_engine_calls(text, since, until)
    assert len(calls) == 1  # the pre-window record is trimmed
    assert calls[0].completion == 42


def test_parse_engine_calls_skips_untimestamped_line_when_bounded():
    # With a bound requested, a line whose timestamp cannot be placed is not scored
    # (docker logs -t always stamps every line; this only ever drops, never admits an
    # out-of-window record, so it cannot mask an in-window one).
    until = datetime.fromisoformat("2026-09-09T10:00:10+00:00").timestamp()
    text = (
        "no-timestamp-prefix engine_call outcome=answered provider=ollama "
        "model=qwen3.5:9b tier=Eco v.01 prompt_tokens=780 completion_tokens=9 "
        "reasoning_tokens=0 cached_prompt_tokens=0 tokens_reported=True\n"
    )
    assert mod._parse_engine_calls(text, None, until) == []
    assert len(mod._parse_engine_calls(text, None, None)) == 1


def test_score_all_reported_and_consistent_is_proven():
    turns = [_answered_turn(i) for i in range(3)]
    calls = [_call(10), _call(20), _call(29)]  # sum 59
    label = 'engine="ollama.qwen3_5_9b",model="qwen3.5:9b",provider="ollama"'
    before = {label: 0.0}
    after = {label: 59.0}  # metric delta 59 == provider sum 59
    res = mod.score(_cfg(), turns, before, after, calls, run_wall_s=60.0)
    assert res["A2_completion_tokens"]["verdict"] == "PASS"
    assert res["A5_token_throughput_rate"]["verdict"] == "PASS"
    assert res["A2_completion_tokens"]["provider_reported_completion_tokens_total"] == 59
    assert res["A2_completion_tokens"]["cross_check_consistent"] is True
    assert res["status"] == "PROVEN_LOCAL"
    assert res["fail_closed_reasons"] == []
    assert res["observed_engine_identity"] == ["ollama/qwen3.5:9b"]


def test_score_estimate_leak_fails_closed():
    # An answered turn recorded tokens_reported=False = an estimate presented as a
    # measurement. Must fail closed, never PASS.
    turns = [_answered_turn(i) for i in range(3)]
    calls = [_call(10), _call(20, reported=False), _call(29)]
    label = 'engine="ollama.qwen3_5_9b",model="qwen3.5:9b",provider="ollama"'
    res = mod.score(_cfg(), turns, {label: 0.0}, {label: 39.0}, calls, run_wall_s=60.0)
    assert res["A2_completion_tokens"]["verdict"] == "FAIL"
    assert res["A5_token_throughput_rate"]["verdict"] == "FAIL"
    assert any("tokens_reported=False" in r for r in res["fail_closed_reasons"])
    assert res["status"] == "NOT_PROVEN"


def test_score_gross_metric_mismatch_fails_closed():
    # A GROSS disagreement between the per-turn sum (59) and the counter delta
    # (200) — far beyond the boundary tolerance (2 * max completion = 58) — is a
    # real counting inconsistency, so it fails closed.
    turns = [_answered_turn(i) for i in range(3)]
    calls = [_call(10), _call(20), _call(29)]
    label = 'engine="ollama.qwen3_5_9b",model="qwen3.5:9b",provider="ollama"'
    res = mod.score(_cfg(), turns, {label: 0.0}, {label: 200.0}, calls, run_wall_s=60.0)
    assert res["A2_completion_tokens"]["verdict"] == "FAIL"
    assert res["A2_completion_tokens"]["cross_check_consistent"] is False
    assert any("disagree" in r for r in res["fail_closed_reasons"])


def test_score_boundary_discrepancy_within_tolerance_passes():
    # A SMALL sum-vs-delta gap (59 vs 55) is a measurement-window boundary artifact
    # (a turn straddling a metric scrape), within 2 * max completion (58); the two
    # independent PROVIDER-REPORTED sources still agree. It must PASS — the honesty
    # gate is estimate-leaks (0 here), not exact metric equality.
    turns = [_answered_turn(i) for i in range(3)]
    calls = [_call(10), _call(20), _call(29)]  # sum 59, max 29 -> tol 58
    label = 'engine="ollama.qwen3_5_9b",model="qwen3.5:9b",provider="ollama"'
    res = mod.score(_cfg(), turns, {label: 0.0}, {label: 55.0}, calls, run_wall_s=60.0)
    assert res["A2_completion_tokens"]["verdict"] == "PASS"
    assert res["A2_completion_tokens"]["cross_check_consistent"] is True
    assert res["A2_completion_tokens"]["cross_check_abs_delta"] == 4
    assert res["status"] == "PROVEN_LOCAL"


def test_score_no_answered_turns_not_run():
    turns = [
        mod.TurnResult(0, None, 500.0, None, 0, False, 0, "timeout"),
    ]
    res = mod.score(_cfg(turns=1), turns, {}, {}, [], run_wall_s=10.0)
    assert res["A2_completion_tokens"]["verdict"] in ("FAIL", "NOT_RUN")
    assert res["status"] == "NOT_PROVEN"
    assert res["counts"]["answered"] == 0


def test_score_cancelled_turn_not_counted_as_throughput():
    # One answered + reported, one cancelled (client-observed 'failed'): only the
    # answered turn feeds A2/A5; the cancelled one never inflates throughput.
    turns = [_answered_turn(0), mod.TurnResult(1, 50.0, 300.0, None, 1, False, 200, "failed")]
    calls = [_call(15), _call(0, outcome="cancelled", reported=False)]
    label = 'engine="ollama.qwen3_5_9b",model="qwen3.5:9b",provider="ollama"'
    res = mod.score(_cfg(turns=2), turns, {label: 0.0}, {label: 15.0}, calls, run_wall_s=30.0)
    assert res["counts"]["answered"] == 1
    assert res["counts"]["provider_reported_turns"] == 1
    assert res["A2_completion_tokens"]["provider_reported_completion_tokens_total"] == 15
    assert res["A2_completion_tokens"]["verdict"] == "PASS"


def test_score_population_mismatch_fails_closed():
    # Client and server turn populations that diverge beyond tolerance mean the two
    # uncorrelated channels can no longer be trusted to describe the same turns —
    # fail closed rather than pair records across the gap (Greptile P1).
    turns = [_answered_turn(i) for i in range(8)]  # 8 client-answered
    calls = [_call(10), _call(20), _call(29)]  # only 3 server-reported (sum 59)
    label = 'engine="ollama.qwen3_5_9b",model="qwen3.5:9b",provider="ollama"'
    res = mod.score(_cfg(turns=8), turns, {label: 0.0}, {label: 59.0}, calls, run_wall_s=120.0)
    assert res["A2_completion_tokens"]["verdict"] == "FAIL"
    assert res["A5_token_throughput_rate"]["population_delta"] == 5
    assert any("populations diverge" in r for r in res["fail_closed_reasons"])


def test_score_a5_is_single_source_no_cross_channel_fields():
    # A5 must report single-source rates only: the server-only token counter rate
    # (authoritative) and the client-self-correlated CONTENT-FRAME rate (context) —
    # never server tokens ÷ client decode, and never a client frame count relabelled
    # as tokens.
    turns = [_answered_turn(i) for i in range(3)]
    calls = [_call(10), _call(20), _call(29)]
    label = 'engine="ollama.qwen3_5_9b",model="qwen3.5:9b",provider="ollama"'
    res = mod.score(_cfg(), turns, {label: 0.0}, {label: 59.0}, calls, run_wall_s=59.0)
    a5 = res["A5_token_throughput_rate"]
    assert a5["verdict"] == "PASS"
    # A5 rate is the in-window answered+reported completion SUM over wall (same
    # population A2 certifies), not the raw counter delta.
    assert a5["provider_reported_token_rate_tok_s"] == 1.0  # 59 tokens / 59 s
    assert a5["provider_reported_token_total"] == 59
    # The client-observed rate is a CONTENT-FRAME rate, never labelled as tokens
    # (Greptile P1: "frames are not tokens").
    frame_rate = a5["client_observed_content_frame_rate"]
    assert "aggregate_frames_per_second" in frame_rate
    assert "per_turn_frames_per_second" in frame_rate
    assert "provider_counter_rate_tok_s" not in a5  # counter no longer the rate basis
    assert "client_observed_generation_rate_tok_s" not in a5  # no token-labelled frame rate
    assert "aggregate_tokens_per_second_over_decode_window" not in a5  # no cross-channel field
    assert "per_turn_tokens_per_second" not in a5  # no mispaired field


def test_score_a5_rate_excludes_out_of_window_metric_tokens():
    # Greptile P1 (terminal-population misalignment): a boundary/timed-out completion
    # whose counter increment lands in the metric delta but whose engine-call record
    # is outside the scored window must NOT inflate the authoritative A5 rate. A5 is
    # rate() of the in-window answered+reported SUM, so it ignores the extra metric
    # tokens; the surplus shows only as a within-tolerance cross-check delta.
    turns = [_answered_turn(i) for i in range(3)]
    calls = [_call(10), _call(20), _call(29)]  # in-window sum 59, max 29 -> tol 58
    label = 'engine="ollama.qwen3_5_9b",model="qwen3.5:9b",provider="ollama"'
    # metric delta 65 = the 59 in-window tokens + a 6-token boundary completion not
    # present in the scored engine-call population.
    res = mod.score(_cfg(), turns, {label: 0.0}, {label: 65.0}, calls, run_wall_s=59.0)
    a5 = res["A5_token_throughput_rate"]
    assert a5["provider_reported_token_rate_tok_s"] == 1.0  # 59/59, NOT 65/59
    assert a5["provider_reported_token_total"] == 59
    a2 = res["A2_completion_tokens"]
    assert a2["cross_check_consistent"] is True  # |Δ|=6 within tolerance 58
    assert a2["cross_check_abs_delta"] == 6
    assert res["status"] == "PROVEN_LOCAL"


def test_preflight_detects_wedged_engine():
    # All warm-up turns empty (a wedged runner: answered stream but 0 content
    # frames, or outright failures) -> preflight must report no content so the
    # campaign fails fast instead of recording 200 empty turns.
    empty_answered = mod.TurnResult(0, None, 500.0, 400.0, 0, True, 200, "answered")
    failed = mod.TurnResult(1, None, 300.0, None, 0, False, 200, "failed")
    assert mod._preflight_has_content([empty_answered, failed]) is False
    # A warm-up turn with real content -> preflight passes.
    assert mod._preflight_has_content([empty_answered, _answered_turn(2)]) is True
    assert mod._preflight_has_content([]) is False


def test_run_reproof_guards_non_loopback(monkeypatch):
    # The driver must fail closed BEFORE any drive if pointed at a non-synthetic
    # gateway, reusing the shared guard.
    cfg = mod.A2A5Config(gateway_url="http://gateway.prod.youtab.ai:8080")
    with pytest.raises(guard_mod.GuardRejection):
        mod.run_reproof(cfg)
