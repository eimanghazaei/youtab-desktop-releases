"""SCALE-01 unit tests for the low-cardinality metrics helpers (no DB, no app).

Covers the label schema, method whitelist, status bucketing, the honesty gate,
and the fail-safe contract of the recording helpers. Also pins SCALE-01 Option B:
there is no per-turn ``youtab_llm_tokens_per_second`` histogram — throughput is
derived from the monotonic ``youtab_llm_tokens_total`` counter.
"""

from __future__ import annotations

from pathlib import Path

from app.monitoring import metrics as M
from prometheus_client import REGISTRY

_EVIDENCE_DOC = (
    Path(__file__).resolve().parents[4] / "docs/roadmap/SCALE01_OBSERVABILITY_EVIDENCE.md"
)


def test_http_metric_label_schema_is_bounded():
    # The counter must be labelled by method/route_template/status_class only,
    # and the latency histogram by method/route_template only — never a raw path.
    assert set(M.REQUEST_COUNT._labelnames) == {
        "method",
        "route_template",
        "status_class",
    }
    assert set(M.REQUEST_LATENCY._labelnames) == {"method", "route_template"}
    for m in (M.LLM_TTFT_SECONDS, M.LLM_TOKENS_TOTAL):
        assert set(m._labelnames) == {"provider", "model", "engine"}


def test_method_whitelist_bounds_unknown_verbs():
    assert M.normalize_method("GET") == "GET"
    assert M.normalize_method("POST") == "POST"
    assert M.normalize_method("PROPFIND") == "OTHER"
    assert M.normalize_method("' OR 1=1;--") == "OTHER"


def test_status_class_buckets():
    assert M.status_class(200) == "2xx"
    assert M.status_class(404) == "4xx"
    assert M.status_class(503) == "5xx"
    assert M.status_class(None) == "unknown"
    assert M.status_class("nope") == "unknown"


def test_record_http_request_uses_unmatched_sentinel_for_none_template():
    before = _series_for(M.REQUEST_COUNT, route_template=M.UNMATCHED_ROUTE)
    M.record_http_request("GET", None, 404, 0.01)
    after = _series_for(M.REQUEST_COUNT, route_template=M.UNMATCHED_ROUTE)
    assert after > before  # None template collapsed to the single constant


def test_record_llm_turn_honesty_gate_suppresses_estimates():
    # reported=False must emit nothing — an estimate is never a measured metric.
    label = ("prov_estimate_only", "m", "e")
    before = _llm_tokens(label)
    M.record_llm_turn(
        provider=label[0],
        model=label[1],
        engine=label[2],
        reported=False,
        ttft_seconds=0.3,
        completion_tokens=100,
    )
    assert _llm_tokens(label) == before  # unchanged


def test_record_llm_turn_emits_when_reported():
    label = ("prov_reported", "m", "e")
    before = _llm_tokens(label)
    M.record_llm_turn(
        provider=label[0],
        model=label[1],
        engine=label[2],
        reported=True,
        ttft_seconds=0.3,
        completion_tokens=120,
    )
    assert _llm_tokens(label) == before + 120


def test_single_frame_turn_increments_the_token_counter():
    # A single-frame completion (whole payload in one content frame) has no
    # measurable generation window, but the monotonic counter still increments —
    # so throughput via rate(youtab_llm_tokens_total) never drops the turn and
    # never divides by a zero window. Regression for the "single-frame throughput
    # dropped" review finding: Option B keeps the turn by counting, not by
    # fabricating a per-turn rate.
    label = ("prov_single_frame", "m", "e")
    before = _llm_tokens(label)
    M.record_llm_turn(
        provider=label[0],
        model=label[1],
        engine=label[2],
        reported=True,
        ttft_seconds=0.0,
        completion_tokens=50,
    )
    assert _llm_tokens(label) == before + 50


def test_recording_helpers_never_raise_on_bad_input():
    # Best-effort contract: telemetry must never propagate an exception.
    M.record_http_request("GET", object(), object(), float("nan"))
    M.record_llm_turn(
        provider=None,
        model=None,
        engine=None,
        reported=True,
        ttft_seconds=None,
        completion_tokens=None,
    )


def test_no_tokens_per_second_metric_exists_anywhere():
    # SCALE-01 Option B: the per-turn tokens/second histogram is gone. It must not
    # exist as a module attribute, and no collector in the default process registry
    # may expose a youtab_llm_tokens_per_second series.
    assert not hasattr(M, "LLM_TOKENS_PER_SECOND")
    names = {sample.name for family in REGISTRY.collect() for sample in family.samples}
    assert not any(
        name.startswith("youtab_llm_tokens_per_second") for name in names
    ), "youtab_llm_tokens_per_second must not be registered"
    source = (Path(M.__file__)).read_text(encoding="utf-8")
    # The only permitted occurrences of the retired name are the removal-rationale
    # comments; there must be no Histogram(...) definition of it.
    assert 'Histogram(\n    "youtab_llm_tokens_per_second"' not in source


def test_documented_throughput_is_counter_derived():
    # The human/machine evidence twin must document throughput as a counter rate,
    # not a deleted histogram, so the runbook query stays consistent with the code.
    text = _EVIDENCE_DOC.read_text(encoding="utf-8")
    assert "rate(youtab_llm_tokens_total" in text
    assert "youtab_llm_tokens_per_second" not in text


def test_no_pii_label_names_anywhere():
    forbidden = {
        "user_id",
        "tenant_id",
        "org_id",
        "conversation_id",
        "session_id",
        "request_id",
        "path",
        "endpoint",
        "email",
        "prompt",
    }
    for m in (
        M.REQUEST_COUNT,
        M.REQUEST_LATENCY,
        M.LLM_TTFT_SECONDS,
        M.LLM_TOKENS_TOTAL,
    ):
        assert not (set(m._labelnames) & forbidden), m._name


# --- helpers -------------------------------------------------------------


def _series_for(counter, **match) -> float:
    total = 0.0
    for family in counter.collect():
        for s in family.samples:
            if s.name.endswith("_total") and all(s.labels.get(k) == v for k, v in match.items()):
                total += s.value
    return total


def _llm_tokens(label) -> float:
    provider, model, engine = label
    for family in M.LLM_TOKENS_TOTAL.collect():
        for s in family.samples:
            if (
                s.name.endswith("_total")
                and s.labels.get("provider") == provider
                and s.labels.get("model") == model
                and s.labels.get("engine") == engine
            ):
                return s.value
    return 0.0
