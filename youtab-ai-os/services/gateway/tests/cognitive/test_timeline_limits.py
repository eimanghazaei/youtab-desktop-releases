"""Phase 6.2.1 — property tests for ``app.cognitive.timeline.limits``."""

from __future__ import annotations

import importlib

import pytest

from app.cognitive.timeline import limits


def test_max_timeline_query_limit_default_is_500() -> None:
    assert limits.MAX_TIMELINE_QUERY_LIMIT == 500


def test_max_deadline_window_seconds_default_is_30_days() -> None:
    assert limits.MAX_DEADLINE_WINDOW_SECONDS == 30 * 86400


def test_max_causal_inference_depth_matches_lineage_default() -> None:
    """Mirrors MAX_LINEAGE_DEPTH from Phase 6.1.1 for discipline
    consistency."""
    from app.memory.limits import MAX_LINEAGE_DEPTH

    assert limits.MAX_CAUSAL_INFERENCE_DEPTH == MAX_LINEAGE_DEPTH == 8


def test_max_causal_inference_candidates_default_is_200() -> None:
    assert limits.MAX_CAUSAL_INFERENCE_CANDIDATES == 200


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


_EXPECTED_EXCEPTIONS: tuple[str, ...] = (
    "TimelineLimitExceeded",
    "TimelineQueryLimitExceeded",
    "DeadlineWindowExceeded",
    "CausalInferenceDepthExceeded",
    "CausalInferenceCandidatesExceeded",
)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTIONS)
def test_exception_class_exists(name: str) -> None:
    assert hasattr(limits, name)


@pytest.mark.parametrize(
    "name",
    [n for n in _EXPECTED_EXCEPTIONS if n != "TimelineLimitExceeded"],
)
def test_exception_inherits_from_base(name: str) -> None:
    cls = getattr(limits, name)
    assert issubclass(cls, limits.TimelineLimitExceeded)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTIONS)
def test_exception_carries_error_code(name: str) -> None:
    cls = getattr(limits, name)
    assert hasattr(cls, "error_code")
    assert isinstance(cls.error_code, str)
    assert cls.error_code.startswith("timeline_")


def test_causal_inference_depth_exceeded_carries_partial() -> None:
    err = limits.CausalInferenceDepthExceeded(max_depth=8, partial=("a", "b"))
    assert err.max_depth == 8
    assert err.partial == ("a", "b")


# ---------------------------------------------------------------------------
# Env-var override.
# ---------------------------------------------------------------------------


def test_env_var_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIMELINE_MAX_QUERY_LIMIT", "100")
    reloaded = importlib.reload(limits)
    assert reloaded.MAX_TIMELINE_QUERY_LIMIT == 100
    monkeypatch.delenv("TIMELINE_MAX_QUERY_LIMIT", raising=False)
    importlib.reload(limits)


def test_env_var_invalid_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TIMELINE_MAX_CAUSAL_INFERENCE_DEPTH", "not_a_number")
    reloaded = importlib.reload(limits)
    assert reloaded.MAX_CAUSAL_INFERENCE_DEPTH == 8
    monkeypatch.delenv("TIMELINE_MAX_CAUSAL_INFERENCE_DEPTH", raising=False)
    importlib.reload(limits)


# ---------------------------------------------------------------------------
# __all__ completeness.
# ---------------------------------------------------------------------------


def test_dunder_all_covers_constants_and_exceptions() -> None:
    expected = {
        "MAX_TIMELINE_QUERY_LIMIT",
        "MAX_DEADLINE_WINDOW_SECONDS",
        "MAX_CAUSAL_INFERENCE_DEPTH",
        "MAX_CAUSAL_INFERENCE_CANDIDATES",
    } | set(_EXPECTED_EXCEPTIONS)
    actual = set(limits.__all__)
    missing = expected - actual
    assert not missing, f"missing from __all__: {missing}"
