"""Negative-control tests for the trusted SIMORGH-BENCH-01 Live Collector.

Every test here runs with NO real gateway/PostgreSQL/Qdrant stack. The only
"server" involved is a stdlib ``http.server`` the TEST itself starts, bound to
loopback, standing in for a SUT's ``/version`` endpoint — this is exactly the
"provable locally without a running stack" scope asked of the Live Collector:
it proves the collector's fail-closed MECHANISM, not a real benchmark result.
"""

from __future__ import annotations

import contextlib
import json
import subprocess as _real_subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from simorgh_bench_01.harness import areas as areas_mod
from simorgh_bench_01.harness import collector as C
from simorgh_bench_01.harness import guard as guard_mod
from simorgh_bench_01.harness import scoring as scoring_mod

FROZEN_SHA = "5019eb4178ec4935eaece94b127bd14e73763958"
OTHER_SHA = "deadbeef0000000000000000000000000000dead"

# ``collector.subprocess`` and ``manifest.subprocess`` are the SAME module
# object (Python caches imports in sys.modules), so monkeypatching
# ``collector.subprocess.run`` patches ``subprocess.run`` process-wide,
# including ``manifest.git_head_sha()``'s own ``git rev-parse HEAD`` call
# inside ``finalize()``. Captured here, before any test monkeypatches it, so
# the fake docker-inspect ``run`` below can pass non-docker commands through
# to the real implementation instead of breaking every other subprocess call
# in the process.
_REAL_SUBPROCESS_RUN = _real_subprocess.run


class _FakeVersionHandler(BaseHTTPRequestHandler):
    """Minimal stdlib HTTP handler standing in for a SUT's /version endpoint."""

    sha_to_serve = FROZEN_SHA
    body_override: bytes | None = None

    def do_GET(self) -> None:  # stdlib-mandated method name
        if self.path != "/version":
            self.send_response(404)
            self.end_headers()
            return
        body = (
            self.body_override
            if self.body_override is not None
            else json.dumps({"commit_sha": self.sha_to_serve}).encode("utf-8")
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args, **kwargs) -> None:  # silence test stdout
        pass


@contextlib.contextmanager
def fake_sut_server(sha: str = FROZEN_SHA, body_override: bytes | None = None):
    _FakeVersionHandler.sha_to_serve = sha
    _FakeVersionHandler.body_override = body_override
    server = HTTPServer(("127.0.0.1", 0), _FakeVersionHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        _FakeVersionHandler.body_override = None


def _capture_all_areas(coll: C.LiveCollector) -> C.LiveCollector:
    """Capture a real-shaped observation for every one of the 13 measurable
    areas on ``coll`` and return it, so ``finalize()`` can pass its
    partial-collection check regardless of which identity channel the
    collector was constructed with."""
    coll.capture("A1_chat_stream_ttft", "http_stream", {"ttft_ms": 12.0})
    coll.capture(
        "A2_completion_tokens", "http_response", {"completion_tokens": 42, "reported": True}
    )
    coll.capture(
        "A3_saw_done_correctness",
        "http_response",
        {"answered": True, "truncated": False, "mismatch": False},
    )
    coll.capture("A4_usage_honesty", "http_response", {"estimated_published_as_measured": False})
    coll.capture(
        "A5_token_throughput_rate",
        "metrics_scrape",
        {"counter_delta": 100, "window_seconds": 5.0},
    )
    coll.capture(
        "A6_memory_write_recall_reflect",
        "http_response",
        {"recall_hits": 3, "min_hits": 1, "reflect_nonempty": True},
    )
    coll.capture("A7_memory_temporal_supersession", "http_response", {"prefers_newer": True})
    coll.capture("A8_memory_contradiction", "http_response", {"surfaced_or_resolved": True})
    coll.capture(
        "A9_cross_tenant_isolation",
        "db_query",
        {"cross_tenant_leak_count": 0, "tenant_id": "bench_tenant_a"},
    )
    coll.capture(
        "A10_pg_qdrant_recall",
        "qdrant_query",
        {"pg_recall_ok": True, "qdrant_recall_ok": True},
    )
    coll.capture(
        "A11_observability_selfcheck",
        "metrics_scrape",
        {"missing_metrics": [], "pii_labels": []},
    )
    coll.capture("A12_latency_distributions", "http_response", {"latency_ms": 5.0})
    coll.capture(
        "A13_error_timeout_cancel_retry",
        "http_response",
        {"outcome": "success", "unexpected": False},
    )
    return coll


def _fully_captured_collector(gateway_url: str | None) -> C.LiveCollector:
    coll = C.LiveCollector(gateway_url=gateway_url)
    return _capture_all_areas(coll)


# ---------------------------------------------------------------------------
# Negative control: production DSNs / hosts (guard integration at construction)
# ---------------------------------------------------------------------------


def test_constructor_rejects_production_marked_gateway_target():
    with pytest.raises(guard_mod.GuardRejection):
        C.LiveCollector(gateway_url="http://gateway.prod.youtab.ai:8080")


def test_constructor_rejects_non_disposable_database_target():
    with pytest.raises(guard_mod.GuardRejection):
        C.LiveCollector(
            gateway_url="http://127.0.0.1:8080",
            targets={"database": "postgresql://u:p@localhost:5432/customers"},
        )


def test_constructor_accepts_disposable_loopback_targets():
    # Must not raise.
    coll = C.LiveCollector(
        gateway_url="http://127.0.0.1:8080",
        targets={"database": "postgresql://u:p@127.0.0.1:5432/youtab_simorgh_bench_01"},
    )
    assert coll is not None


# ---------------------------------------------------------------------------
# Negative control: credentials / buckets / user data leaking into a payload
# ---------------------------------------------------------------------------


def test_capture_rejects_production_marker_in_payload():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.capture("A1_chat_stream_ttft", "http_stream", {"note": "hit db.prod.youtab.ai"})


def test_capture_rejects_embedded_credentials():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.capture(
            "A9_cross_tenant_isolation",
            "db_query",
            {"detail": "connected with password=S3cr3tValue123"},
        )


def test_capture_rejects_embedded_url_credentials():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.capture(
            "A10_pg_qdrant_recall",
            "db_query",
            {"dsn": "postgresql://realuser:realpassword@10.9.9.9:5432/livecustomers"},
        )


def test_capture_rejects_bucket_reference():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.capture(
            "A12_latency_distributions",
            "http_response",
            {"latency_ms": 1.0, "note": "artifact uploaded to s3://real-customer-bucket/x"},
        )


def test_capture_rejects_non_synthetic_email():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.capture(
            "A6_memory_write_recall_reflect",
            "http_response",
            {
                "recall_hits": 1,
                "min_hits": 1,
                "reflect_nonempty": True,
                "who": "real.user@gmail.com",
            },
        )


def test_capture_accepts_synthetic_invalid_email():
    coll = C.LiveCollector(gateway_url=None)
    # Must not raise: the .invalid TLD is the reserved synthetic domain.
    coll.capture(
        "A6_memory_write_recall_reflect",
        "http_response",
        {
            "recall_hits": 1,
            "min_hits": 1,
            "reflect_nonempty": True,
            "who": "synthetic.user@bench.invalid",
        },
    )


def test_capture_rejects_non_bench_tenant_id():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.capture(
            "A9_cross_tenant_isolation",
            "db_query",
            {"cross_tenant_leak_count": 0, "tenant_id": "_platform"},
        )


def test_capture_rejects_unknown_channel():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.capture("A1_chat_stream_ttft", "raw_socket", {"ttft_ms": 1.0})


def test_capture_rejects_unknown_area():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.capture("N1_memory_explicit_update_delete", "http_response", {})


def test_area_cannot_be_both_captured_and_waived():
    coll = C.LiveCollector(gateway_url=None)
    coll.capture("A1_chat_stream_ttft", "http_stream", {"ttft_ms": 1.0})
    with pytest.raises(C.CollectorRejection):
        coll.mark_unsupported("A1_chat_stream_ttft", "NOT_RUN", "already captured")
    coll2 = C.LiveCollector(gateway_url=None)
    coll2.mark_unsupported("A1_chat_stream_ttft", "NOT_RUN", "driver not wired")
    with pytest.raises(C.CollectorRejection):
        coll2.capture("A1_chat_stream_ttft", "http_stream", {"ttft_ms": 1.0})


# ---------------------------------------------------------------------------
# Negative control: never fabricate a metric for an unsupported capability
# ---------------------------------------------------------------------------


def test_mark_unsupported_rejects_fabricated_pass_outcome():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.mark_unsupported("A2_completion_tokens", "PASS", "pretend it passed")


def test_mark_unsupported_rejects_fabricated_fail_outcome():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.mark_unsupported("A2_completion_tokens", "FAIL", "pretend it failed")


def test_mark_unsupported_requires_a_reason():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.mark_unsupported("A2_completion_tokens", "NOT_RUN", "")


# ---------------------------------------------------------------------------
# Negative control: partial collection fails closed
# ---------------------------------------------------------------------------


def test_finalize_fails_closed_on_partial_collection():
    with fake_sut_server() as url:
        coll = C.LiveCollector(gateway_url=url)
        coll.capture("A1_chat_stream_ttft", "http_stream", {"ttft_ms": 1.0})
        # Deliberately do not account for the other 12 measurable areas.
        with pytest.raises(C.CollectorRejection) as exc:
            coll.finalize(sut_sha_claimed=FROZEN_SHA)
    assert "partial collection" in str(exc.value)


def test_finalize_allows_explicit_waiver_to_cover_missing_areas():
    with fake_sut_server(sha=FROZEN_SHA) as url:
        coll = C.LiveCollector(gateway_url=url)
        coll.capture("A1_chat_stream_ttft", "http_stream", {"ttft_ms": 1.0})
        for area_id in areas_mod.MEASURABLE_AREA_IDS - {"A1_chat_stream_ttft"}:
            coll.mark_unsupported(area_id, "NOT_RUN", "driver not wired for this pass")
        result = coll.finalize(sut_sha_claimed=FROZEN_SHA)
    assert result["observations"]["A1_chat_stream_ttft"] == {"ttft_samples_ms": [1.0]}
    for area_id in areas_mod.MEASURABLE_AREA_IDS - {"A1_chat_stream_ttft"}:
        assert result["observations"][area_id] is None
        assert result["unsupported_areas"][area_id]["outcome"] == "NOT_RUN"


# ---------------------------------------------------------------------------
# Negative control: claimed SUT SHA vs independently-read SUT SHA
# ---------------------------------------------------------------------------


def test_finalize_rejects_mismatched_claimed_sut_sha():
    with fake_sut_server(sha=OTHER_SHA) as url:
        coll = _fully_captured_collector(url)
        with pytest.raises(C.CollectorRejection) as exc:
            coll.finalize(sut_sha_claimed=FROZEN_SHA)
    assert "independently observed" in str(exc.value)


def test_finalize_fails_closed_when_sut_reports_no_verifiable_sha():
    # Mirrors the CURRENT gateway /health contract, which reports a static
    # semver ("3.3.0"), not a git commit SHA: the collector must refuse this
    # as insufficient identity rather than accept a non-SHA value.
    body = json.dumps({"status": "ok", "version": "3.3.0"}).encode("utf-8")
    with fake_sut_server(body_override=body) as url:
        coll = _fully_captured_collector(url)
        with pytest.raises(C.CollectorRejection) as exc:
            coll.finalize(sut_sha_claimed=FROZEN_SHA)
    assert "7-40 hex" in str(exc.value)


def test_fetch_sut_identity_fails_closed_when_unreachable():
    coll = C.LiveCollector(gateway_url="http://127.0.0.1:1")  # nothing listens on port 1
    with pytest.raises(C.CollectorRejection):
        coll.fetch_sut_identity(timeout_seconds=1.0)


def test_fetch_sut_identity_requires_a_configured_gateway():
    coll = C.LiveCollector(gateway_url=None)
    with pytest.raises(C.CollectorRejection):
        coll.fetch_sut_identity()


# ---------------------------------------------------------------------------
# Positive control: a genuine finalize() produces a verifiable result
# ---------------------------------------------------------------------------


def test_finalize_produces_a_verifiable_result_when_identity_matches():
    with fake_sut_server(sha=FROZEN_SHA) as url:
        coll = _fully_captured_collector(url)
        result = coll.finalize(sut_sha_claimed=FROZEN_SHA)

    assert result["schema_version"] == C.RESULT_SCHEMA_VERSION
    assert result["provenance"]["sut_sha"] == FROZEN_SHA
    assert result["provenance"]["harness_sha"]
    assert result["provenance"]["dataset_sha256"]
    assert result["provenance"]["collector_version"] == C.COLLECTOR_VERSION
    assert result["provenance"]["configuration_hash"]
    assert result["provenance"]["environment_manifest"]["schema_version"]
    assert result["provenance"]["started_at_utc"]
    assert result["provenance"]["ended_at_utc"]
    assert result["raw_capture_manifest_sha256"]
    assert len(result["raw_captures"]) == len(areas_mod.MEASURABLE_AREA_IDS)
    assert C.verify_result_manifest(result) is True


def test_cross_tenant_observation_uses_the_explicit_single_probe_field_name():
    """A9's aggregated observation must be reported under the explicit-scope
    field name, not the bare legacy name, so a fresh collector result is
    never ambiguous about how many probes backed a 0-leak PASS."""
    with fake_sut_server(sha=FROZEN_SHA) as url:
        coll = _fully_captured_collector(url)
        result = coll.finalize(sut_sha_claimed=FROZEN_SHA)
    a9_obs = result["observations"]["A9_cross_tenant_isolation"]
    assert a9_obs == {"cross_tenant_leak_count_single_probe": 0}
    assert "cross_tenant_leak_count" not in a9_obs


def test_finalize_twice_is_rejected():
    with fake_sut_server(sha=FROZEN_SHA) as url:
        coll = _fully_captured_collector(url)
        coll.finalize(sut_sha_claimed=FROZEN_SHA)
        with pytest.raises(C.CollectorRejection):
            coll.finalize(sut_sha_claimed=FROZEN_SHA)


def test_capture_after_finalize_is_rejected():
    with fake_sut_server(sha=FROZEN_SHA) as url:
        coll = _fully_captured_collector(url)
        coll.finalize(sut_sha_claimed=FROZEN_SHA)
        with pytest.raises(C.CollectorRejection):
            coll.capture("A1_chat_stream_ttft", "http_stream", {"ttft_ms": 1.0})


# ---------------------------------------------------------------------------
# Negative control: a hand-authored observations file can never be "proven"
# ---------------------------------------------------------------------------


def test_verify_result_manifest_rejects_a_hand_written_stub():
    hand_written = {
        "schema_version": C.RESULT_SCHEMA_VERSION,
        "provenance": {"sut_sha": FROZEN_SHA},
        "raw_captures": [],
        "raw_capture_manifest_sha256": "0" * 64,
        "observations": {},
        "result_sha256": "0" * 64,
    }
    assert C.verify_result_manifest(hand_written) is False


def test_verify_result_manifest_rejects_a_plausible_but_fabricated_document():
    # A more sophisticated hand-author copies the field NAMES and constructs a
    # raw_captures-shaped list, but never went through LiveCollector.finalize,
    # so the hash chain is fabricated rather than recomputed from real data.
    fabricated = {
        "schema_version": C.RESULT_SCHEMA_VERSION,
        "provenance": {"sut_sha": FROZEN_SHA},
        "raw_captures": [
            {
                "seq": 0,
                "area_id": "A1_chat_stream_ttft",
                "channel": "http_stream",
                "captured_at_utc": "2026-01-01T00:00:00.000000Z",
                "monotonic_ns": 1,
                "payload": {"ttft_ms": 1.0},
            }
        ],
        "raw_capture_manifest_sha256": "deadbeef",  # hand-typed, not recomputed
        "observations": {},
        "result_sha256": "deadbeef",
    }
    assert C.verify_result_manifest(fabricated) is False


def test_verify_result_manifest_detects_post_collection_tamper():
    with fake_sut_server(sha=FROZEN_SHA) as url:
        coll = _fully_captured_collector(url)
        result = coll.finalize(sut_sha_claimed=FROZEN_SHA)
    assert C.verify_result_manifest(result) is True

    tampered = json.loads(json.dumps(result))
    tampered["observations"]["A1_chat_stream_ttft"]["ttft_samples_ms"] = [0.001]
    assert C.verify_result_manifest(tampered) is False


def test_verify_result_manifest_rejects_non_dict_and_missing_raw_captures():
    assert C.verify_result_manifest("not a dict") is False
    assert C.verify_result_manifest({"schema_version": C.RESULT_SCHEMA_VERSION}) is False
    assert (
        C.verify_result_manifest({"schema_version": C.RESULT_SCHEMA_VERSION, "raw_captures": []})
        is False
    )


# ---------------------------------------------------------------------------
# Trusted SUT identity — docker_image_label channel (STEP 1 of this lane's
# brief: an OCI-label identity mechanism that needs NO application change).
#
# These tests fake the LOCAL Docker CLI (never a real daemon, never a real
# container) by monkeypatching ``collector.subprocess.run``, exactly as the
# HTTP tests above fake a SUT's /version endpoint with a stdlib server. Two
# ``docker inspect`` calls are distinguished by which ``ref`` argument they
# were given: the container name resolves to an image id, and the image id
# resolves to its OCI revision label.
# ---------------------------------------------------------------------------

_FAKE_CONTAINER = "simorgh_bench01_gw"
_FAKE_IMAGE_ID = "sha256:f21bd0df7e9198a90d95bd500b8f1412e5988bfce39e7db434a00fd74beb4625"


class _FakeCompletedProcess:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def _fake_docker_run(container_stdout: str, image_stdout: str, *, fail_on: str | None = None):
    """Build a fake ``subprocess.run`` for two-step ``docker inspect`` calls.

    ``fail_on`` — "container" or "image" — makes that specific call return a
    non-zero exit code instead of succeeding, to prove the failure is
    surfaced rather than swallowed.
    """

    def _run(argv, **kwargs):
        if argv[:2] != ["docker", "inspect"]:
            # Pass through anything that isn't our own fake target (e.g. the
            # harness's own `git rev-parse HEAD` inside finalize()) to the
            # real subprocess.run — see _REAL_SUBPROCESS_RUN above.
            return _REAL_SUBPROCESS_RUN(argv, **kwargs)
        ref = argv[2]
        if ref == _FAKE_CONTAINER:
            if fail_on == "container":
                return _FakeCompletedProcess(stderr="no such container", returncode=1)
            return _FakeCompletedProcess(stdout=container_stdout + "\n")
        if ref == _FAKE_IMAGE_ID:
            if fail_on == "image":
                return _FakeCompletedProcess(stderr="no such image", returncode=1)
            return _FakeCompletedProcess(stdout=image_stdout + "\n")
        raise AssertionError(f"unexpected docker inspect ref: {ref!r}")

    return _run


def _docker_collector(monkeypatch, *, label_value: str = FROZEN_SHA) -> C.LiveCollector:
    monkeypatch.setattr(
        C.subprocess,
        "run",
        _fake_docker_run(_FAKE_IMAGE_ID, label_value),
    )
    return C.LiveCollector(
        gateway_url=None,
        identity_channel="docker_image_label",
        sut_container=_FAKE_CONTAINER,
    )


def test_live_collector_requires_sut_container_for_docker_channel():
    with pytest.raises(C.CollectorRejection):
        C.LiveCollector(gateway_url=None, identity_channel="docker_image_label")


def test_live_collector_rejects_unknown_identity_channel():
    with pytest.raises(C.CollectorRejection):
        C.LiveCollector(gateway_url=None, identity_channel="telepathy")


def test_fetch_sut_identity_via_docker_label_success(monkeypatch):
    coll = _docker_collector(monkeypatch, label_value=FROZEN_SHA)
    identity = coll.fetch_sut_identity_via_docker_label()
    assert identity["sut_sha"] == FROZEN_SHA
    assert identity["raw_identity_response"]["channel"] == "docker_image_label"
    assert identity["raw_identity_response"]["image_id"] == _FAKE_IMAGE_ID
    assert identity["raw_identity_response"]["container"] == _FAKE_CONTAINER


def test_fetch_sut_identity_via_docker_label_dispatches_from_fetch_sut_identity(monkeypatch):
    coll = _docker_collector(monkeypatch, label_value=FROZEN_SHA)
    identity = coll.fetch_sut_identity()
    assert identity["sut_sha"] == FROZEN_SHA


def test_fetch_sut_identity_via_docker_label_fails_closed_when_label_missing(monkeypatch):
    coll = _docker_collector(monkeypatch, label_value="<no value>")
    with pytest.raises(C.CollectorRejection):
        coll.fetch_sut_identity_via_docker_label()


def test_fetch_sut_identity_via_docker_label_fails_closed_when_label_empty(monkeypatch):
    coll = _docker_collector(monkeypatch, label_value="")
    with pytest.raises(C.CollectorRejection):
        coll.fetch_sut_identity_via_docker_label()


def test_fetch_sut_identity_via_docker_label_fails_closed_when_not_a_git_sha(monkeypatch):
    coll = _docker_collector(monkeypatch, label_value="not-a-git-sha!!")
    with pytest.raises(C.CollectorRejection):
        coll.fetch_sut_identity_via_docker_label()


def test_fetch_sut_identity_via_docker_label_fails_closed_when_container_not_found(monkeypatch):
    monkeypatch.setattr(
        C.subprocess, "run", _fake_docker_run(_FAKE_IMAGE_ID, FROZEN_SHA, fail_on="container")
    )
    coll = C.LiveCollector(
        gateway_url=None, identity_channel="docker_image_label", sut_container=_FAKE_CONTAINER
    )
    with pytest.raises(C.CollectorRejection):
        coll.fetch_sut_identity_via_docker_label()


def test_fetch_sut_identity_via_docker_label_fails_closed_when_image_not_found(monkeypatch):
    monkeypatch.setattr(
        C.subprocess, "run", _fake_docker_run(_FAKE_IMAGE_ID, FROZEN_SHA, fail_on="image")
    )
    coll = C.LiveCollector(
        gateway_url=None, identity_channel="docker_image_label", sut_container=_FAKE_CONTAINER
    )
    with pytest.raises(C.CollectorRejection):
        coll.fetch_sut_identity_via_docker_label()


def test_fetch_sut_identity_via_docker_label_fails_closed_when_docker_missing(monkeypatch):
    def _raise_not_found(*args, **kwargs):
        raise FileNotFoundError("docker: command not found")

    monkeypatch.setattr(C.subprocess, "run", _raise_not_found)
    coll = C.LiveCollector(
        gateway_url=None, identity_channel="docker_image_label", sut_container=_FAKE_CONTAINER
    )
    with pytest.raises(C.CollectorRejection):
        coll.fetch_sut_identity_via_docker_label()


def test_finalize_via_docker_label_produces_a_verifiable_result(monkeypatch):
    coll = _docker_collector(monkeypatch, label_value=FROZEN_SHA)
    _capture_all_areas(coll)
    result = coll.finalize(sut_sha_claimed=FROZEN_SHA)
    assert result["provenance"]["sut_sha"] == FROZEN_SHA
    assert result["provenance"]["sut_identity_channel"] == "docker_image_label"
    assert C.verify_result_manifest(result) is True


def test_finalize_via_docker_label_rejects_mismatched_claimed_sut_sha(monkeypatch):
    coll = _docker_collector(monkeypatch, label_value=FROZEN_SHA)
    _capture_all_areas(coll)
    with pytest.raises(C.CollectorRejection):
        coll.finalize(sut_sha_claimed=OTHER_SHA)


def test_finalize_via_docker_label_fails_closed_when_label_is_missing(monkeypatch):
    coll = _docker_collector(monkeypatch, label_value="<no value>")
    _capture_all_areas(coll)
    with pytest.raises(C.CollectorRejection):
        coll.finalize()


# ---------------------------------------------------------------------------
# Negative control: a per-area aggregator must PRESERVE INCOMPLETENESS.
#
# Captures are grouped per area_id before reaching an aggregator, so every
# capture handed to an area aggregator is an intended capture OF THAT AREA.
# Two aggregators used to silently discard partial captures and aggregate the
# complete survivors, so a mix of (complete + partial) synthesized a
# complete-looking observation that then scored PASS — erasing the
# incompleteness. The contract is now: if ANY capture is partial, emit {} so
# the area scores NOT_RUN (never a synthesized PASS). Only when EVERY capture
# is complete does the aggregator aggregate.
# ---------------------------------------------------------------------------


def _raw(area_id: str, payload: dict, seq: int = 1) -> C.RawCapture:
    """Construct a RawCapture directly (no live stack needed), matching the
    per-area shape the collector groups before handing to an aggregator."""
    return C.RawCapture(
        seq=seq,
        area_id=area_id,
        channel="test",
        captured_at_utc="2026-01-01T00:00:00.000000Z",
        monotonic_ns=seq,
        payload=payload,
    )


def _outcome_for(area_id: str, observation: dict | None) -> str:
    """Score a single area's observation and return its outcome string."""
    for result in scoring_mod.score_areas({area_id: observation})["results"]:
        if result["area_id"] == area_id:
            return result["outcome"]
    raise AssertionError(f"no scorer result for {area_id!r}")


_A3 = "A3_saw_done_correctness"
_A11 = "A11_observability_selfcheck"


def _saw_done_complete(*, answered=True, truncated=False, mismatch=False) -> dict:
    return {"answered": answered, "truncated": truncated, "mismatch": mismatch}


def _scrape_complete(*, missing_metrics=None, pii_labels=None) -> dict:
    return {
        "missing_metrics": list(missing_metrics or []),
        "pii_labels": list(pii_labels or []),
    }


# --- A3: saw_done correctness -------------------------------------------------


def test_agg_saw_done_mix_of_complete_and_partial_forces_not_run():
    # 1 complete + 1 partial (only ``answered``): the partial must force the
    # whole area to NOT_RUN, not synthesize a clean 0-mismatch PASS.
    caps = [
        _raw(_A3, _saw_done_complete(), 1),
        _raw(_A3, {"answered": True}, 2),
    ]
    obs = C._agg_saw_done(caps)
    assert obs == {}
    assert _outcome_for(_A3, obs or None) == "NOT_RUN"


def test_agg_saw_done_all_complete_and_clean_still_passes():
    caps = [
        _raw(_A3, _saw_done_complete(), 1),
        _raw(_A3, _saw_done_complete(answered=True, truncated=False, mismatch=False), 2),
    ]
    obs = C._agg_saw_done(caps)
    assert obs == {"answered": 2, "truncated": 0, "mismatches": 0}
    assert _outcome_for(_A3, obs) == "PASS"


def test_agg_saw_done_all_complete_with_a_mismatch_still_fails():
    caps = [
        _raw(_A3, _saw_done_complete(), 1),
        _raw(_A3, _saw_done_complete(mismatch=True), 2),
    ]
    obs = C._agg_saw_done(caps)
    assert obs == {"answered": 2, "truncated": 0, "mismatches": 1}
    assert _outcome_for(_A3, obs) == "FAIL"


def test_agg_saw_done_zero_captures_stay_not_run():
    obs = C._agg_saw_done([])
    assert obs == {}
    assert _outcome_for(_A3, obs or None) == "NOT_RUN"


# --- A11: observability self-check -------------------------------------------


def test_agg_observability_mix_of_complete_and_partial_forces_not_run():
    # 1 complete scrape + 1 partial scrape (only ``missing_metrics``): the
    # partial must force NOT_RUN, not synthesize a clean empty-findings PASS.
    caps = [
        _raw(_A11, _scrape_complete(), 1),
        _raw(_A11, {"missing_metrics": []}, 2),
    ]
    obs = C._agg_observability(caps)
    assert obs == {}
    assert _outcome_for(_A11, obs or None) == "NOT_RUN"


def test_agg_observability_all_complete_and_empty_still_passes():
    caps = [
        _raw(_A11, _scrape_complete(), 1),
        _raw(_A11, _scrape_complete(), 2),
    ]
    obs = C._agg_observability(caps)
    assert obs == {"missing_metrics": [], "pii_labels": []}
    assert _outcome_for(_A11, obs) == "PASS"


def test_agg_observability_all_complete_with_findings_still_fails():
    caps = [
        _raw(_A11, _scrape_complete(), 1),
        _raw(_A11, _scrape_complete(missing_metrics=["youtab_llm_ttft_seconds"]), 2),
    ]
    obs = C._agg_observability(caps)
    assert obs == {"missing_metrics": ["youtab_llm_ttft_seconds"], "pii_labels": []}
    assert _outcome_for(_A11, obs) == "FAIL"

    caps_pii = [
        _raw(_A11, _scrape_complete(pii_labels=["user_email"]), 1),
    ]
    obs_pii = C._agg_observability(caps_pii)
    assert obs_pii == {"missing_metrics": [], "pii_labels": ["user_email"]}
    assert _outcome_for(_A11, obs_pii) == "FAIL"


def test_agg_observability_zero_captures_stay_not_run():
    obs = C._agg_observability([])
    assert obs == {}
    assert _outcome_for(_A11, obs or None) == "NOT_RUN"


# --- Mutation-style: a single partial capture flips PASS -> NOT_RUN ----------


def test_single_partial_capture_flips_saw_done_pass_to_not_run():
    complete_only = [_raw(_A3, _saw_done_complete(), 1)]
    assert _outcome_for(_A3, C._agg_saw_done(complete_only)) == "PASS"

    with_partial = [*complete_only, _raw(_A3, {"answered": True}, 2)]
    assert _outcome_for(_A3, C._agg_saw_done(with_partial) or None) == "NOT_RUN"


def test_single_partial_capture_flips_observability_pass_to_not_run():
    complete_only = [_raw(_A11, _scrape_complete(), 1)]
    assert _outcome_for(_A11, C._agg_observability(complete_only)) == "PASS"

    with_partial = [*complete_only, _raw(_A11, {"pii_labels": []}, 2)]
    assert _outcome_for(_A11, C._agg_observability(with_partial) or None) == "NOT_RUN"


# --- Audit-driven fail-open regressions (A4/A5/A6/A9/A13 aggregators) ---------
# Same family as A3/A11 above: an aggregator must never silently drop a partial
# or failed capture from a mixed set and synthesize a PASS. Each test proves the
# presence of one partial/failed capture flips an otherwise-clean area away from
# an unsupported PASS.

_A4 = "A4_usage_honesty"
_A5 = "A5_token_throughput_rate"
_A6 = "A6_memory_write_recall_reflect"
_A9 = "A9_cross_tenant_isolation"
_A13 = "A13_error_timeout_cancel_retry"


def test_agg_usage_honesty_mix_of_complete_and_partial_forces_not_run():
    complete = [_raw(_A4, {"estimated_published_as_measured": 0}, 1)]
    assert _outcome_for(_A4, C._agg_usage_honesty(complete)) == "PASS"
    with_partial = [*complete, _raw(_A4, {}, 2)]  # a turn missing the decisive field
    assert C._agg_usage_honesty(with_partial) == {}
    assert _outcome_for(_A4, C._agg_usage_honesty(with_partial) or None) == "NOT_RUN"


def test_agg_usage_honesty_all_complete_with_bad_still_fails():
    caps = [
        _raw(_A4, {"estimated_published_as_measured": 0}, 1),
        _raw(_A4, {"estimated_published_as_measured": 1}, 2),
    ]
    assert _outcome_for(_A4, C._agg_usage_honesty(caps)) == "FAIL"


def test_agg_cross_tenant_failed_probe_in_mix_forces_not_run():
    good = [_raw(_A9, {"cross_tenant_leak_count": 0}, 1)]
    assert _outcome_for(_A9, C._agg_cross_tenant(good)) == "PASS"
    # A failed probe (non-200 recall) records no leak count; it must not be
    # dropped and masked behind a synthesized "0 leaks" PASS.
    with_failed = [*good, _raw(_A9, {"probe_failed": True}, 2)]
    assert C._agg_cross_tenant(with_failed) == {}
    assert _outcome_for(_A9, C._agg_cross_tenant(with_failed) or None) == "NOT_RUN"


def test_agg_cross_tenant_all_probes_with_a_leak_still_fails():
    caps = [
        _raw(_A9, {"cross_tenant_leak_count": 0}, 1),
        _raw(_A9, {"cross_tenant_leak_count": 1}, 2),
    ]
    assert _outcome_for(_A9, C._agg_cross_tenant(caps)) == "FAIL"


def test_agg_error_states_missing_unexpected_flag_forces_not_run():
    complete = [_raw(_A13, {"outcome": "ok", "unexpected": False}, 1)]
    assert _outcome_for(_A13, C._agg_error_states(complete)) == "PASS"
    # An error capture that omits the decisive `unexpected` flag must not be
    # counted as expected (a synthesized PASS); the set is incomplete.
    with_partial = [*complete, _raw(_A13, {"outcome": "error"}, 2)]
    assert C._agg_error_states(with_partial) == {}
    assert _outcome_for(_A13, C._agg_error_states(with_partial) or None) == "NOT_RUN"


def test_agg_error_states_all_complete_with_unexpected_still_fails():
    caps = [
        _raw(_A13, {"outcome": "ok", "unexpected": False}, 1),
        _raw(_A13, {"outcome": "error", "unexpected": True}, 2),
    ]
    assert _outcome_for(_A13, C._agg_error_states(caps)) == "FAIL"


def test_agg_memory_round_trip_earlier_failed_capture_is_not_hidden_by_last_wins():
    # A failing round-trip followed by a good one must not be hidden by last-wins;
    # the fail-closed reduction must surface the failure (FAIL), never PASS.
    caps = [
        _raw(_A6, {"recall_hits": 0, "min_hits": 1, "reflect_nonempty": False}, 1),
        _raw(_A6, {"recall_hits": 5, "min_hits": 1, "reflect_nonempty": True}, 2),
    ]
    assert _outcome_for(_A6, C._agg_memory_round_trip(caps)) == "FAIL"


def test_agg_memory_round_trip_partial_capture_forces_not_run():
    with_partial = [
        _raw(_A6, {"recall_hits": 5, "min_hits": 1, "reflect_nonempty": True}, 1),
        _raw(_A6, {"recall_hits": 5}, 2),  # missing min_hits / reflect_nonempty
    ]
    assert C._agg_memory_round_trip(with_partial) == {}
    assert _outcome_for(_A6, C._agg_memory_round_trip(with_partial) or None) == "NOT_RUN"


def test_agg_memory_round_trip_all_good_still_passes():
    caps = [
        _raw(_A6, {"recall_hits": 5, "min_hits": 1, "reflect_nonempty": True}, 1),
        _raw(_A6, {"recall_hits": 3, "min_hits": 1, "reflect_nonempty": True}, 2),
    ]
    assert _outcome_for(_A6, C._agg_memory_round_trip(caps)) == "PASS"


def test_agg_throughput_failed_window_probe_in_mix_forces_not_run():
    good = [_raw(_A5, {"counter_delta": 100, "window_seconds": 2.0}, 1)]
    assert _outcome_for(_A5, C._agg_throughput(good)) == "PASS"
    # A degenerate window (<= 0) is a failed probe; mixing it with a good window
    # must not silently PASS on the surviving window.
    with_failed = [
        _raw(_A5, {"counter_delta": 10, "window_seconds": 0.0}, 1),
        _raw(_A5, {"counter_delta": 100, "window_seconds": 2.0}, 2),
    ]
    assert C._agg_throughput(with_failed) == {}
    assert _outcome_for(_A5, C._agg_throughput(with_failed) or None) == "NOT_RUN"


def test_agg_throughput_partial_capture_forces_not_run():
    with_partial = [
        _raw(_A5, {"counter_delta": 100, "window_seconds": 2.0}, 1),
        _raw(_A5, {"counter_delta": 50}, 2),  # missing window_seconds
    ]
    assert C._agg_throughput(with_partial) == {}
    assert _outcome_for(_A5, C._agg_throughput(with_partial) or None) == "NOT_RUN"
