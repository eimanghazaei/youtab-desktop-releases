"""Phase 6.1 Commit 6.1.1 — property tests for ``app.memory.limits``.

These tests guard the operator-locked bounded-execution invariants
(Phase 6.1 invariant #5) and the high-signal-preservation discipline
(operator caution 2026-05-16). They are intentionally narrow: they
verify the constants module + exception hierarchy, not the runtime
that consults them. Runtime tests for the bus / recall / compaction
paths land in 6.1.4 / 6.1.6 / 6.1.8.

Every named constant + exception in :mod:`app.memory.limits` MUST
appear in at least one assertion below. If you add a new constant,
add a test. If you remove one, fix the assertion. This is a
deliberate forcing function — the constants module is load-bearing.
"""

from __future__ import annotations

import importlib

import pytest

from app.memory import limits


# ---------------------------------------------------------------------------
# Storage cap.
# ---------------------------------------------------------------------------


def test_max_active_memories_per_tenant_default_is_10_million() -> None:
    """Operator Q3 (2026-05-16): 10M is the storage upper bound."""
    assert limits.MAX_ACTIVE_MEMORIES_PER_TENANT == 10_000_000


# ---------------------------------------------------------------------------
# Active recall window — bounded separately from storage cap (operator Q3).
# ---------------------------------------------------------------------------


def test_recall_candidate_pool_default_is_200() -> None:
    """k₁ candidate pool matches memory.md §5.2 retrieval pipeline."""
    assert limits.MAX_RECALL_CANDIDATE_POOL == 200


def test_recall_final_k_default_is_12() -> None:
    """k₃ final result count after rerank + dedup, per memory.md §5.2."""
    assert limits.MAX_RECALL_FINAL_K == 12


def test_recall_candidate_pool_strictly_greater_than_final_k() -> None:
    """Pipeline invariant: candidate pool must exceed final-k so rerank
    has room to discriminate."""
    assert limits.MAX_RECALL_CANDIDATE_POOL > limits.MAX_RECALL_FINAL_K


def test_recall_time_window_default_is_365_days() -> None:
    assert limits.MAX_RECALL_TIME_WINDOW_DAYS == 365


# ---------------------------------------------------------------------------
# Lineage + reflection depth caps.
# ---------------------------------------------------------------------------


def test_max_lineage_depth_default_is_8() -> None:
    assert limits.MAX_LINEAGE_DEPTH == 8


def test_max_reflection_chain_depth_default_is_4() -> None:
    assert limits.MAX_REFLECTION_CHAIN_DEPTH == 4


def test_reflection_chain_strictly_less_than_lineage_depth() -> None:
    """Reflection chains are bounded tighter than lineage walks because
    reflection-of-reflection towers are abstraction risks."""
    assert limits.MAX_REFLECTION_CHAIN_DEPTH < limits.MAX_LINEAGE_DEPTH


def test_reflection_generation_defaults_are_bounded_and_keep_forty_question_capability() -> None:
    assert limits.MAX_REFLECTION_QUESTIONS_PER_CYCLE == 64
    assert limits.MAX_REFLECTION_SOURCE_ITEM_CHARS == 2_000
    assert limits.MAX_REFLECTION_SOURCE_ITEMS == 64
    assert limits.MAX_REFLECTION_HORIZON_HOURS == 24 * 365
    assert limits.MAX_REFLECTION_QUESTION_RESPONSE_CHARS == 64_000
    assert limits.MAX_REFLECTION_QUESTION_CHARS == 1_000
    assert limits.MAX_REFLECTION_INSIGHT_CHARS == 4_000
    assert limits.MAX_REFLECTION_PROMPT_CHARS == 30_000
    assert limits.MAX_REFLECTION_PROVIDER_CALL_SECONDS == 30
    assert limits.MAX_REFLECTION_PROVIDER_CYCLE_SECONDS == 600
    assert limits.MAX_REFLECTION_PROVIDER_CONCURRENCY == 4
    assert limits.MAX_REFLECTION_PROVIDER_PENDING_CALLS == 128
    assert limits.MAX_REFLECTION_EMBEDDING_SECONDS == 10
    assert limits.MAX_REFLECTION_EMBEDDING_WORKERS == 2
    assert limits.MAX_REFLECTION_DB_STATEMENT_MS == 5_000
    assert limits.MAX_REFLECTION_DB_LOCK_MS == 2_000
    assert limits.REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN == 6
    assert limits.MAX_REFLECTION_QUESTIONS_PER_CYCLE >= 40


# ---------------------------------------------------------------------------
# Artifact + write-rate caps.
# ---------------------------------------------------------------------------


def test_max_artifacts_per_memory_default_is_16() -> None:
    assert limits.MAX_ARTIFACTS_PER_MEMORY == 16


def test_write_rate_limit_per_tenant_per_min_default_is_60() -> None:
    assert limits.WRITE_RATE_LIMIT_PER_TENANT_PER_MIN == 60


def test_public_remember_content_default_is_16_kib() -> None:
    assert limits.MAX_PUBLIC_REMEMBER_CONTENT_BYTES == 16_384
    assert limits.MAX_PUBLIC_REMEMBER_TAGS == 32
    assert limits.MAX_PUBLIC_REMEMBER_ENTITIES == 64
    assert limits.MAX_PUBLIC_REMEMBER_LABEL_BYTES == 256


# ---------------------------------------------------------------------------
# Selective-memory threshold (operator Q2 — configurable + observable).
# ---------------------------------------------------------------------------


def test_importance_write_threshold_default_is_two_point_zero() -> None:
    """Operator Q2 (2026-05-16): accept 2.0 as the initial default."""
    assert limits.IMPORTANCE_WRITE_THRESHOLD == pytest.approx(2.0)


def test_importance_write_threshold_within_zero_ten_scale() -> None:
    """Importance scoring lives on a 0-10 LLM-judge scale."""
    assert 0.0 <= limits.IMPORTANCE_WRITE_THRESHOLD <= 10.0


# ---------------------------------------------------------------------------
# Emotional-contextual TTL caps (operator §14.3).
# ---------------------------------------------------------------------------


def test_emotional_contextual_ttl_hard_cap_is_7_days() -> None:
    """Operator §14.3: 7-day hard cap. Never higher."""
    assert limits.EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS == 168


def test_emotional_contextual_default_ttl_is_48_hours() -> None:
    """Aggressive-by-design default per §14.3."""
    assert limits.EMOTIONAL_CONTEXTUAL_DEFAULT_TTL_HOURS == 48


def test_emotional_contextual_default_less_than_hard_cap() -> None:
    """Default TTL must stay strictly under the hard cap."""
    assert (
        limits.EMOTIONAL_CONTEXTUAL_DEFAULT_TTL_HOURS
        < limits.EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS
    )


# ---------------------------------------------------------------------------
# High-signal preservation defaults (operator caution 2026-05-16).
# ---------------------------------------------------------------------------


def test_preference_decay_floor_default_is_high() -> None:
    """Preferences resist decay (operator caution: 'high-signal not
    minimal')."""
    assert limits.PREFERENCE_DECAY_FLOOR_DEFAULT == pytest.approx(0.5)


def test_architectural_decision_force_persist_default_is_true() -> None:
    """Architectural decisions ALWAYS persist by default — they are
    continuity-critical."""
    assert limits.ARCHITECTURAL_DECISION_FORCE_PERSIST_DEFAULT is True


def test_project_context_decay_floor_is_above_zero() -> None:
    """Project context survives short interaction droughts."""
    assert limits.PROJECT_CONTEXT_DECAY_FLOOR_DEFAULT > 0.0


def test_preference_decay_floor_higher_than_project_decay_floor() -> None:
    """Preference signal resists decay more than project context
    because projects complete + go stale."""
    assert limits.PREFERENCE_DECAY_FLOOR_DEFAULT > limits.PROJECT_CONTEXT_DECAY_FLOOR_DEFAULT


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


_EXPECTED_EXCEPTION_CLASSES: tuple[str, ...] = (
    "MemoryLimitExceeded",
    "ActiveMemoryCountExceeded",
    "LineageDepthExceeded",
    "ReflectionChainDepthExceeded",
    "ReflectionHorizonExceeded",
    "ReflectionQuestionBudgetExceeded",
    "ArtifactCountExceeded",
    "RecallKExceeded",
    "RecallTimeWindowExceeded",
    "WriteRateLimitExceeded",
    "EmotionalContextualTTLExceeded",
)


def test_all_expected_exception_classes_present() -> None:
    for name in _EXPECTED_EXCEPTION_CLASSES:
        assert hasattr(limits, name), f"missing exception class: {name}"


@pytest.mark.parametrize(
    "name",
    [n for n in _EXPECTED_EXCEPTION_CLASSES if n != "MemoryLimitExceeded"],
)
def test_every_exception_inherits_from_memory_limit_exceeded(name: str) -> None:
    cls = getattr(limits, name)
    assert issubclass(cls, limits.MemoryLimitExceeded)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTION_CLASSES)
def test_every_exception_carries_error_code(name: str) -> None:
    cls = getattr(limits, name)
    assert hasattr(cls, "error_code")
    assert isinstance(cls.error_code, str)
    assert cls.error_code.startswith("memory_")


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTION_CLASSES)
def test_every_exception_has_http_status(name: str) -> None:
    cls = getattr(limits, name)
    assert hasattr(cls, "http_status")
    assert cls.http_status is None or 400 <= cls.http_status < 600


def test_active_memory_count_exceeded_carries_context() -> None:
    """Caller can introspect the breach for actionable error UX."""
    err = limits.ActiveMemoryCountExceeded(tenant_id="tenant_x", current_count=10_000_001)
    assert err.tenant_id == "tenant_x"
    assert err.current_count == 10_000_001
    assert "tenant_x" in str(err)


def test_lineage_depth_exceeded_carries_partial_trail() -> None:
    """Partial result is attached so callers can surface a truncated
    answer rather than losing the work."""
    partial = ["ref_a", "ref_b", "ref_c"]
    err = limits.LineageDepthExceeded(max_depth=8, partial=partial)
    assert err.max_depth == 8
    assert err.partial == partial


def test_write_rate_limit_uses_429_status() -> None:
    """Rate-limit semantics map to HTTP 429."""
    assert limits.WriteRateLimitExceeded.http_status == 429


def test_emotional_contextual_ttl_uses_422_status() -> None:
    """TTL violation is a semantic-validation error → 422."""
    assert limits.EmotionalContextualTTLExceeded.http_status == 422


# ---------------------------------------------------------------------------
# Env-var override hot-path — reload module with env injected.
# ---------------------------------------------------------------------------


def test_env_var_override_for_importance_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Operator Q2: must remain configurable. Lowering the threshold
    catches more rows + keeps continuity signal."""
    monkeypatch.setenv("MEMORY_IMPORTANCE_WRITE_THRESHOLD", "1.0")
    reloaded = importlib.reload(limits)
    assert reloaded.IMPORTANCE_WRITE_THRESHOLD == pytest.approx(1.0)
    # Restore module state for downstream tests.
    monkeypatch.delenv("MEMORY_IMPORTANCE_WRITE_THRESHOLD", raising=False)
    importlib.reload(limits)


def test_env_var_override_invalid_value_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Robustness: garbage env values do not crash the gateway boot."""
    monkeypatch.setenv("MEMORY_MAX_LINEAGE_DEPTH", "not_a_number")
    reloaded = importlib.reload(limits)
    assert reloaded.MAX_LINEAGE_DEPTH == 8  # compiled default
    monkeypatch.delenv("MEMORY_MAX_LINEAGE_DEPTH", raising=False)
    importlib.reload(limits)


def test_env_var_override_empty_string_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty env value is treated as 'unset' so deploy scripts can
    blank the variable without flipping behaviour."""
    monkeypatch.setenv("MEMORY_MAX_LINEAGE_DEPTH", "")
    reloaded = importlib.reload(limits)
    assert reloaded.MAX_LINEAGE_DEPTH == 8
    monkeypatch.delenv("MEMORY_MAX_LINEAGE_DEPTH", raising=False)
    importlib.reload(limits)


def test_reflection_prompt_override_cannot_exceed_executor_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.youtab_chat.limits import MAX_MESSAGE_CONTENT_LENGTH

    monkeypatch.setenv("MEMORY_MAX_REFLECTION_PROMPT_CHARS", "1000000")
    reloaded = importlib.reload(limits)
    assert reloaded.MAX_REFLECTION_PROMPT_CHARS == MAX_MESSAGE_CONTENT_LENGTH
    monkeypatch.delenv("MEMORY_MAX_REFLECTION_PROMPT_CHARS", raising=False)
    importlib.reload(limits)


# ---------------------------------------------------------------------------
# __all__ completeness — the dunder export list MUST cover every public
# constant + every exception. This is the contract that downstream code
# imports through.
# ---------------------------------------------------------------------------


def test_dunder_all_covers_every_expected_constant() -> None:
    expected_constants = {
        "MAX_ACTIVE_MEMORIES_PER_TENANT",
        "MAX_RECALL_CANDIDATE_POOL",
        "MAX_RECALL_FINAL_K",
        "MAX_RECALL_TIME_WINDOW_DAYS",
        "MAX_LINEAGE_DEPTH",
        "MAX_REFLECTION_CHAIN_DEPTH",
        "MAX_REFLECTION_INSIGHT_CHARS",
        "MAX_REFLECTION_HORIZON_HOURS",
        "MAX_REFLECTION_DB_LOCK_MS",
        "MAX_REFLECTION_DB_STATEMENT_MS",
        "MAX_REFLECTION_EMBEDDING_SECONDS",
        "MAX_REFLECTION_EMBEDDING_WORKERS",
        "MAX_REFLECTION_QUESTIONS_PER_CYCLE",
        "MAX_REFLECTION_QUESTION_CHARS",
        "MAX_REFLECTION_QUESTION_RESPONSE_CHARS",
        "MAX_REFLECTION_PROMPT_CHARS",
        "MAX_REFLECTION_PROVIDER_CALL_SECONDS",
        "MAX_REFLECTION_PROVIDER_CONCURRENCY",
        "MAX_REFLECTION_PROVIDER_CYCLE_SECONDS",
        "MAX_REFLECTION_PROVIDER_PENDING_CALLS",
        "MAX_REFLECTION_SOURCE_ITEM_CHARS",
        "MAX_REFLECTION_SOURCE_ITEMS",
        "MAX_ARTIFACTS_PER_MEMORY",
        "MAX_PUBLIC_REMEMBER_CONTENT_BYTES",
        "MAX_PUBLIC_REMEMBER_ENTITIES",
        "MAX_PUBLIC_REMEMBER_LABEL_BYTES",
        "MAX_PUBLIC_REMEMBER_TAGS",
        "WRITE_RATE_LIMIT_PER_TENANT_PER_MIN",
        "REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN",
        "IMPORTANCE_WRITE_THRESHOLD",
        "EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS",
        "EMOTIONAL_CONTEXTUAL_DEFAULT_TTL_HOURS",
        "PREFERENCE_DECAY_FLOOR_DEFAULT",
        "ARCHITECTURAL_DECISION_FORCE_PERSIST_DEFAULT",
        "PROJECT_CONTEXT_DECAY_FLOOR_DEFAULT",
    }
    actual = set(limits.__all__)
    missing = expected_constants - actual
    assert not missing, f"constants missing from __all__: {missing}"


def test_dunder_all_covers_every_expected_exception() -> None:
    actual = set(limits.__all__)
    missing = set(_EXPECTED_EXCEPTION_CLASSES) - actual
    assert not missing, f"exceptions missing from __all__: {missing}"
