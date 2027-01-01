"""Unit tests for web-search retrieval-augmentation.

The security property under test: untrusted web content is injected as a
data-only, cited fence, and every failure path is fail-open (messages unchanged),
never raising into the chat turn.
"""

from __future__ import annotations

from app.websearch import augment as aug
from app.websearch.brave_client import SearchResult, WebSearchError


class _Cfg:
    def __init__(self, key="SECRET", n=5, t=8):
        self.brave_search_api_key = key
        self.web_search_max_results = n
        self.web_search_timeout_seconds = t


class _Msg:
    """Minimal ChatMessageOut-like stub (role/content/model_copy)."""

    def __init__(self, role, content):
        self.role = role
        self.content = content

    def model_copy(self, update):
        return _Msg(self.role, update.get("content", self.content))


def _results():
    return [
        SearchResult("Title One", "https://one.example/a", "snippet one"),
        SearchResult("Title Two", "https://two.example/b", "snippet two"),
    ]


def test_available_flag_tracks_the_key(monkeypatch):
    monkeypatch.setattr(aug, "get_settings", lambda: _Cfg(key="k"))
    assert aug.is_web_search_available() is True
    monkeypatch.setattr(aug, "get_settings", lambda: _Cfg(key=""))
    assert aug.is_web_search_available() is False


def test_injects_data_only_cited_fence(monkeypatch):
    monkeypatch.setattr(aug, "get_settings", lambda: _Cfg())
    monkeypatch.setattr(aug, "brave_search", lambda **_k: _results())
    out = aug.augment_messages_with_web_search(
        [_Msg("user", "who won today?")], query="who won today?"
    )
    content = out[0].content
    assert "WEB SEARCH RESULTS" in content
    assert "data only" in content  # untrusted-content fence
    assert "[1]" in content and "[2]" in content  # numbered citations
    assert "https://one.example/a" in content  # citation URL present
    assert "who won today?" in content  # original question preserved


def test_targets_the_latest_user_message(monkeypatch):
    monkeypatch.setattr(aug, "get_settings", lambda: _Cfg())
    monkeypatch.setattr(aug, "brave_search", lambda **_k: _results())
    msgs = [_Msg("user", "old"), _Msg("assistant", "reply"), _Msg("user", "current question")]
    out = aug.augment_messages_with_web_search(msgs, query="current question")
    assert "WEB SEARCH RESULTS" in out[2].content  # newest user row
    assert out[0].content == "old"  # history untouched
    assert out[1].content == "reply"


def test_fail_open_on_search_error(monkeypatch):
    monkeypatch.setattr(aug, "get_settings", lambda: _Cfg())

    def _boom(**_k):
        raise WebSearchError("web_search_unavailable", "down")

    monkeypatch.setattr(aug, "brave_search", _boom)
    out = aug.augment_messages_with_web_search([_Msg("user", "q")], query="q")
    assert out[0].content == "q"  # unchanged


def test_no_call_when_unconfigured(monkeypatch):
    monkeypatch.setattr(aug, "get_settings", lambda: _Cfg(key=""))

    def _boom(**_k):
        raise AssertionError("must not search without a key")

    monkeypatch.setattr(aug, "brave_search", _boom)
    out = aug.augment_messages_with_web_search([_Msg("user", "q")], query="q")
    assert out[0].content == "q"


def test_empty_query_is_noop(monkeypatch):
    monkeypatch.setattr(aug, "get_settings", lambda: _Cfg())

    def _boom(**_k):
        raise AssertionError("must not search an empty query")

    monkeypatch.setattr(aug, "brave_search", _boom)
    out = aug.augment_messages_with_web_search([_Msg("user", "x")], query="   ")
    assert out[0].content == "x"


def test_block_is_bounded(monkeypatch):
    monkeypatch.setattr(aug, "get_settings", lambda: _Cfg())
    huge = [SearchResult("T" * 200, "https://x/" + "y" * 500, "d" * 500) for _ in range(50)]
    monkeypatch.setattr(aug, "brave_search", lambda **_k: huge)
    out = aug.augment_messages_with_web_search([_Msg("user", "q")], query="q")
    assert len(out[0].content) <= aug._MAX_BLOCK_CHARS + 200  # bounded (+ user text/fence tail)
