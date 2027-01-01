"""Unit tests for the Chat OCR fallback (:mod:`app.files.attachment_ocr`).

This is the Chat mirror of the Agent OCR path. The tests prove the security and
availability properties that matter when an untrusted user file is turned into
model context:

* fail-OPEN on every failure (unconfigured, unreadable, upstream error, at
  capacity) — an OCR problem degrades to native carriage, it never raises into
  the chat turn;
* the internal service URL and raw upstream error never reach the returned text
  or a user surface (only a stable ``code`` is logged);
* the byte ceiling is enforced BEFORE any network call;
* successful output is wrapped in a data-only fence and carries no brand leak.
"""

from __future__ import annotations

from app.core.brand_lint import find_brand_leaks
from app.files import attachment_ocr as ocr
from app.files.mineru_client import MineruExtractionError


class _Cfg:
    def __init__(self, url: str = "http://mineru.internal:8000", timeout: int = 30) -> None:
        self.mineru_api_url = url
        self.mineru_timeout_seconds = timeout


def _configure(monkeypatch, *, url: str = "http://mineru.internal:8000") -> None:
    monkeypatch.setattr(ocr, "get_settings", lambda: _Cfg(url))
    # By default hand OCR some bytes so tests that don't care about the read
    # reach the extractor; individual tests override this.
    monkeypatch.setattr(ocr, "read_stored_bytes", lambda *_a, **_k: b"file-bytes")
    # Disable the durable sidecar cache for the flow tests so each controls the
    # path end-to-end; the cache has its own dedicated test below.
    monkeypatch.setattr(ocr, "_cache_get", lambda *_a, **_k: None)
    monkeypatch.setattr(ocr, "_cache_put", lambda *_a, **_k: None)


def test_unconfigured_is_off(monkeypatch):
    monkeypatch.setattr(ocr, "get_settings", lambda: _Cfg(url=""))
    assert ocr.is_ocr_configured() is False
    assert ocr.ocr_markdown(storage_path="/tmp/x.pdf", filename="x.pdf") is None


def test_success_wraps_markdown_in_data_only_fence(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(ocr, "extract_markdown", lambda **_k: "# Invoice\n| pen | 3 |")
    assert ocr.is_ocr_configured() is True
    out = ocr.ocr_markdown(storage_path="/tmp/scan.pdf", filename="scan.pdf")
    assert out is not None
    assert "data only" in out  # the untrusted-content fence
    assert out.rstrip().endswith("[end OCR extract]")
    assert "| pen | 3 |" in out  # the real table survives


def test_success_output_has_no_brand_leak(monkeypatch):
    """A09/ADR-0020: the fence wording never names a provider/model."""
    _configure(monkeypatch)
    monkeypatch.setattr(ocr, "extract_markdown", lambda **_k: "plain text")
    out = ocr.ocr_markdown(storage_path="/tmp/scan.pdf", filename="scan.pdf")
    # Only the fence + generic content — must be clean of substrate names.
    assert find_brand_leaks(out.replace("plain text", "")) == []


def test_upstream_error_fails_open_without_leaking_url(monkeypatch, caplog):
    _configure(monkeypatch)

    def _boom(**_k):
        # The human message deliberately contains the internal URL to prove it
        # is dropped.
        raise MineruExtractionError("mineru_unavailable", "down at http://mineru.internal:8000")

    monkeypatch.setattr(ocr, "extract_markdown", _boom)
    with caplog.at_level("WARNING"):
        assert ocr.ocr_markdown(storage_path="/tmp/scan.pdf", filename="scan.pdf") is None
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "mineru.internal" not in text  # URL never logged
    assert "mineru_unavailable" in text  # stable code is


def test_byte_ceiling_enforced_before_network(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(ocr, "read_stored_bytes", lambda *_a, **_k: None)  # > cap / unreadable
    called = {"n": 0}

    def _should_not_run(**_k):
        called["n"] += 1
        return "x"

    monkeypatch.setattr(ocr, "extract_markdown", _should_not_run)
    assert ocr.ocr_markdown(storage_path="/tmp/big.pdf", filename="big.pdf") is None
    assert called["n"] == 0  # never reached the extractor


def test_capacity_full_fails_open(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(ocr, "extract_markdown", lambda **_k: "text")
    # Drain every slot so the acquire fails.
    drained = []
    while ocr._OCR_SLOTS.acquire(blocking=False):
        drained.append(True)
    try:
        assert ocr.ocr_markdown(storage_path="/tmp/scan.pdf", filename="scan.pdf") is None
    finally:
        for _ in drained:
            ocr._OCR_SLOTS.release()


def test_empty_extract_returns_none(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(ocr, "extract_markdown", lambda **_k: "")
    assert ocr.ocr_markdown(storage_path="/tmp/scan.pdf", filename="scan.pdf") is None


def test_inmemory_cache_avoids_a_second_mineru_call(monkeypatch):
    """OCR runs at most once per file per worker: the fenced result is kept in
    process memory and reused on a later turn, so a follow-up keeps the document
    content without re-running MinerU (and nothing is written to disk)."""
    monkeypatch.setattr(ocr, "get_settings", lambda: _Cfg())
    monkeypatch.setattr(ocr, "read_stored_bytes", lambda *_a, **_k: b"bytes")
    ocr._MEM_CACHE.clear()
    path = "/tmp/scan_inmem.pdf"
    calls = {"n": 0}

    def _extract(**_k):
        calls["n"] += 1
        return "# Extracted invoice"

    monkeypatch.setattr(ocr, "extract_markdown", _extract)

    first = ocr.ocr_markdown(storage_path=path, filename="scan.pdf")
    assert first is not None and "# Extracted invoice" in first
    assert calls["n"] == 1
    assert path in ocr._MEM_CACHE  # cached in memory, not on disk

    # A second turn (even history) must reuse the cache, not call MinerU again.
    def _boom(**_k):
        raise AssertionError("MinerU must not be called on a cache hit")

    monkeypatch.setattr(ocr, "extract_markdown", _boom)
    second = ocr.ocr_markdown(storage_path=path, filename="scan.pdf")
    assert second == first
    assert calls["n"] == 1  # unchanged


def test_malformed_extract_response_fails_open(monkeypatch, caplog):
    """A malformed 200 body can raise ValueError/AttributeError from the client's
    .json()/.get(); the wrapper must degrade to None (native carriage), not let it
    500 the chat turn, and must not leak the exception message."""
    _configure(monkeypatch)

    def _bad(**_k):
        raise ValueError("bad json at https://mineru.internal:8000/...")

    monkeypatch.setattr(ocr, "extract_markdown", _bad)
    with caplog.at_level("WARNING"):
        assert ocr.ocr_markdown(storage_path="/tmp/x.pdf", filename="x.pdf") is None
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "mineru.internal" not in text  # exception message not logged


def test_purge_cache_drops_the_in_memory_entry(monkeypatch):
    """A user-initiated delete must remove the file's extracted text from the
    in-memory cache (and its per-file lock), so it does not outlive the delete."""
    monkeypatch.setattr(ocr, "get_settings", lambda: _Cfg())
    monkeypatch.setattr(ocr, "read_stored_bytes", lambda *_a, **_k: b"bytes")
    monkeypatch.setattr(ocr, "extract_markdown", lambda **_k: "# doc")
    ocr._MEM_CACHE.clear()
    path = "/tmp/purge_inmem.pdf"

    ocr.ocr_markdown(storage_path=path, filename="p.pdf")
    assert path in ocr._MEM_CACHE

    ocr.purge_cache(path)
    assert path not in ocr._MEM_CACHE  # extracted text no longer retained
    assert path not in ocr._FILE_LOCKS  # lock reclaimed
    ocr.purge_cache(None)  # never raises
