"""Phase 6.4.1 — property tests for ``app.cognitive.loop.limits``."""

from __future__ import annotations

import importlib

import pytest

from app.cognitive.loop import limits


# ---------------------------------------------------------------------------
# Compile-time defaults.
# ---------------------------------------------------------------------------


def test_max_loop_steps_per_iteration_default_is_20() -> None:
    assert limits.MAX_LOOP_STEPS_PER_ITERATION == 20


def test_max_loop_iteration_wall_clock_seconds_default_is_300() -> None:
    assert limits.MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS == 300


def test_max_reason_tokens_per_step_default_is_4000() -> None:
    assert limits.MAX_REASON_TOKENS_PER_STEP == 4000


def test_max_reflection_context_horizon_days_default_is_7() -> None:
    assert limits.MAX_REFLECTION_CONTEXT_HORIZON_DAYS == 7


def test_max_reflection_context_count_default_is_8() -> None:
    assert limits.MAX_REFLECTION_CONTEXT_COUNT == 8


# ---------------------------------------------------------------------------
# Env-var override.
# ---------------------------------------------------------------------------


def test_env_var_overrides_compiled_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOP_MAX_STEPS_PER_ITERATION", "42")
    reloaded = importlib.reload(limits)
    try:
        assert reloaded.MAX_LOOP_STEPS_PER_ITERATION == 42
    finally:
        monkeypatch.delenv("LOOP_MAX_STEPS_PER_ITERATION", raising=False)
        importlib.reload(limits)


def test_invalid_env_value_falls_back_silently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOOP_MAX_REASON_TOKENS_PER_STEP", "not-a-number")
    reloaded = importlib.reload(limits)
    try:
        assert reloaded.MAX_REASON_TOKENS_PER_STEP == 4000
    finally:
        monkeypatch.delenv("LOOP_MAX_REASON_TOKENS_PER_STEP", raising=False)
        importlib.reload(limits)


def test_empty_env_value_falls_back_silently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOOP_MAX_REFLECTION_HORIZON_DAYS", "")
    reloaded = importlib.reload(limits)
    try:
        assert reloaded.MAX_REFLECTION_CONTEXT_HORIZON_DAYS == 7
    finally:
        monkeypatch.delenv("LOOP_MAX_REFLECTION_HORIZON_DAYS", raising=False)
        importlib.reload(limits)


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


_EXPECTED_EXCEPTIONS: tuple[str, ...] = (
    "LoopLimitExceeded",
    "LoopStepsPerIterationExceeded",
    "LoopWallClockExceeded",
    "LoopReasonTokensExceeded",
    "LoopReflectionHorizonExceeded",
    "LoopReflectionCountExceeded",
)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTIONS)
def test_exception_class_exists(name: str) -> None:
    assert hasattr(limits, name)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTIONS[1:])
def test_exception_inherits_from_base(name: str) -> None:
    cls = getattr(limits, name)
    assert issubclass(cls, limits.LoopLimitExceeded)


def test_base_exception_has_error_code_and_http_status() -> None:
    assert limits.LoopLimitExceeded.error_code == "loop_limit_exceeded"
    assert limits.LoopLimitExceeded.http_status == 413
