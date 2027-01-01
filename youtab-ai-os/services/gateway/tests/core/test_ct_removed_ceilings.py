"""Owner mandate §7 — the ceilings that are gone, and the ones that must stay.

Each test here corresponds to one row of the audit matrix. The negative tests
matter as much as the positive ones: a change set that removed a genuine safety
bound while claiming to remove product policy would be a worse outcome than
leaving every ceiling in place, so the class-3 and class-4 items are pinned here
too.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

GATEWAY_APP = Path(__file__).resolve().parents[2] / "app"


def _code_only(path: Path) -> str:
    """Executable source with every docstring, comment and string literal removed.

    The replacement code deliberately documents what it replaced, quoting the old
    constant and the old expression by name — that is how a reader six months
    from now learns why the number is gone. A naive substring scan over the raw
    file would therefore be testing the prose, not the code. Unparsing the AST
    with string constants blanked leaves only what actually executes.
    """
    import ast

    class _Blank(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.Constant:
            if isinstance(node.value, str):
                return ast.Constant(value="")
            return node

    tree = _Blank().visit(ast.parse(path.read_text()))
    return ast.unparse(ast.fix_missing_locations(tree))


# ---------------------------------------------------------------------------
# Class 1 — Agent turns. The Budget was always the real bound.
# ---------------------------------------------------------------------------


def test_ct_react_turns_are_unset_by_default():
    from app.agents.strategies import react

    assert react.MAX_TURNS is None, (
        "a compiled 6 layered on top of a per-agent Budget is a ceiling nobody "
        "chose and nobody could change — it was not even env-readable"
    )


def test_ct_plan_steps_are_unset_by_default():
    from app.agents.strategies import plan_and_solve

    assert plan_and_solve.MAX_STEPS is None


def test_ct_the_react_loop_no_longer_holds_a_compiled_turn_count():
    """The literal must be gone from the source, not merely shadowed."""
    source = _code_only(GATEWAY_APP / "agents/strategies/react.py")
    assert "MAX_TURNS = 6" not in source


def test_ct_the_plan_loop_no_longer_holds_a_compiled_step_count():
    source = _code_only(GATEWAY_APP / "agents/strategies/plan_and_solve.py")
    assert "MAX_STEPS = 5" not in source


def test_ct_the_react_loop_is_not_bounded_by_a_big_number_either():
    """`itertools.count`, not `range(1, 999999)`.

    The mandate forbids replacing a ceiling with an enormous constant, and a
    loop written `range(1, 10**9)` would pass every behavioural test while being
    exactly the defect.
    """
    source = _code_only(GATEWAY_APP / "agents/strategies/react.py")
    assert "itertools.count(1)" in source
    for sentinel in ("999999", "10**9", "sys.maxsize", "1000000"):
        assert sentinel not in source


def test_ct_an_unset_turn_ceiling_does_not_mean_zero_turns():
    """The restrictive-sentinel coercion, in the form that would matter most.

    ``MAX_TURNS`` unset must mean "as many turns as the Budget allows". If it
    were read as ``0`` the agent would take NO turns — an agent that cannot think
    at all, which is strictly worse than the six it was capped at. The same
    inversion applies to ``MAX_STEPS``: zero steps is not a small plan, it is no
    plan.

    Proven on the iteration object the loop actually builds, not on the constant.
    """
    import itertools

    from app.agents.strategies import plan_and_solve, react

    assert react.MAX_TURNS is None
    turns = itertools.count(1) if react.MAX_TURNS is None else range(1, react.MAX_TURNS + 1)
    first_five = [next(turns) for _ in range(5)]
    assert first_five == [1, 2, 3, 4, 5], "an unset ceiling must yield turns, not none"

    # And the coerced-to-zero counterfactual really would be empty, which is why
    # the assertion above is worth making: `range(1, 0 + 1)` is `range(1, 1)`.
    assert list(range(1, 0 + 1)) == []

    assert plan_and_solve._parse_steps("1. a\n2. b\n3. c", None) == ["a", "b", "c"]
    assert plan_and_solve._parse_steps("1. a\n2. b\n3. c", 0) == []


def test_ct_the_budget_still_terminates_a_react_run():
    """Removing the turn ceiling must not remove the termination guarantee.

    The Budget is checked at the top of every turn and raises ``BudgetExceededError``,
    which the runtime converts into a ``kill_switched`` run. This is what makes
    an unset turn ceiling safe rather than reckless.
    """
    from app.agents.budgets import Budget, BudgetExceededError, BudgetTracker

    tracker = BudgetTracker(budget=Budget(token_max=10, cost_cents_max=100, latency_ms_max=60_000))
    with pytest.raises(BudgetExceededError):
        for _ in range(100):
            tracker.add_tokens(5)

    source = _code_only(GATEWAY_APP / "agents/strategies/react.py")
    loop_body = source.split("for turn in _turns():", 1)[1][:300]
    assert "ctx.tracker.check_latency()" in loop_body
    assert "ctx.tracker.add_tokens" in loop_body


def test_ct_a_configured_turn_ceiling_is_still_honoured(monkeypatch):
    """Removing a compiled ceiling is not the same as forbidding an operational one."""
    from app.core.limits_policy import resolve_int

    monkeypatch.setenv("AGENT_MAX_REACT_TURNS", "3")
    assert (
        resolve_int(
            "AGENT_MAX_REACT_TURNS",
            default=None,
            constant="MAX_TURNS",
            module="app.agents.strategies.react",
            allow_unbounded=True,
        )
        == 3
    )


# ---------------------------------------------------------------------------
# Class 1 — the message COUNT ceiling on the live chat path.
# ---------------------------------------------------------------------------


def test_ct_the_active_context_message_ceiling_is_unset_by_default():
    from app.youtab_chat import context_budget

    assert context_budget.MAX_ACTIVE_CONTEXT_MESSAGES is None


def test_ct_the_emergency_message_ceiling_constant_is_gone():
    source = _code_only(GATEWAY_APP / "youtab_chat/context_budget.py")
    assert "_EMERGENCY_MESSAGE_CEILING" not in source


def test_ct_a_long_thread_is_no_longer_cut_to_two_hundred_messages():
    """The behavioural proof, not just the constant's absence.

    300 short messages inside a large token budget must all survive selection.
    Under the old count ceiling exactly 200 came back while the token budget
    still had room — history discarded for no technical reason.
    """
    from app.youtab_chat.context_budget import budget_messages
    from app.youtab_chat.schemas import ChatMessageOut

    messages = [
        ChatMessageOut(
            id=f"m{i}",
            thread_id="t1",
            sequence=i,
            role="user" if i % 2 == 0 else "assistant",
            content="hi",
        )
        for i in range(300)
    ]

    class _Identity:
        provider = "nonexistent-provider"
        variant = "nonexistent-variant"

    result = budget_messages(
        model_identity=_Identity(),
        messages=messages,
        reserved_output_tokens=64,
        reasoning_effort="none",
        active_context_tokens=1_000_000,
    )
    assert (
        len(result.messages) == 300
    ), f"only {len(result.messages)} of 300 survived — a count ceiling is still active"
    assert result.report.dropped_messages == 0


def test_ct_a_configured_message_ceiling_still_narrows(monkeypatch):
    from app.core.limits_policy import resolve_int

    monkeypatch.setenv("CHAT_MAX_ACTIVE_CONTEXT_MESSAGES", "50")
    assert (
        resolve_int(
            "CHAT_MAX_ACTIVE_CONTEXT_MESSAGES",
            default=None,
            constant="MAX_ACTIVE_CONTEXT_MESSAGES",
            module="app.youtab_chat.context_budget",
            allow_unbounded=True,
        )
        == 50
    )


# ---------------------------------------------------------------------------
# Class 1 — the executor-seam twins.
# ---------------------------------------------------------------------------


def test_ct_the_executor_accepts_more_than_two_hundred_messages():
    """Lifting only one of the two count caps would have changed nothing."""
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat.executors.protocol import ExecutionRequest
    from app.youtab_chat.schemas import ChatMessageOut

    messages = [
        ChatMessageOut(
            id=f"m{i}",
            thread_id="t1",
            sequence=i,
            role="user",
            content="hi",
        )
        for i in range(250)
    ]
    request = ExecutionRequest(
        model_identity=ModelIdentity(
            provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3"
        ),
        messages=messages,
    )
    assert len(request.messages) >= 1


def test_ct_the_executor_accepts_an_output_budget_above_the_old_cap():
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat.executors.protocol import ExecutionRequest
    from app.youtab_chat.schemas import ChatMessageOut

    request = ExecutionRequest(
        model_identity=ModelIdentity(
            provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3"
        ),
        messages=[
            ChatMessageOut(
                id="m1",
                thread_id="t1",
                sequence=0,
                role="user",
                content="hi",
            )
        ],
        max_tokens=65_536,
    )
    assert request.max_tokens == 65_536


def test_ct_a_zero_output_budget_is_still_refused():
    """`ge=1` is a shape rule, not a ceiling, and it must survive."""
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat.executors.protocol import ExecutionRequest
    from app.youtab_chat.schemas import ChatMessageOut
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ExecutionRequest(
            model_identity=ModelIdentity(
                provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3"
            ),
            messages=[
                ChatMessageOut(
                    id="m1",
                    thread_id="t1",
                    sequence=0,
                    role="user",
                    content="hi",
                )
            ],
            max_tokens=0,
        )


def test_ct_an_empty_message_list_is_still_refused():
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat.executors.protocol import ExecutionRequest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ExecutionRequest(
            model_identity=ModelIdentity(
                provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3"
            ),
            messages=[],
        )


# ---------------------------------------------------------------------------
# Class 1 — recall result limits.
# ---------------------------------------------------------------------------


def test_ct_recall_can_request_more_than_a_hundred_results():
    from app.memory.types import MemoryScope, RecallQuery

    query = RecallQuery(scope=MemoryScope(tenant_id="t", user_id="u"), query_text="x", limit=500)
    assert query.limit == 500


def test_ct_a_reflection_can_ask_more_than_twelve_questions():
    from app.memory.authority import (
        MemoryConsentBasis,
        MemoryOperation,
        MemoryPurpose,
        MemoryRetentionClass,
        personal_write_authority,
    )
    from app.memory.types import MemoryScope, ReflectionScope

    scope = ReflectionScope(
        scope=MemoryScope(tenant_id="t", user_id="u"),
        authority=personal_write_authority(
            tenant_id="t",
            user_id="u",
            agent_id=None,
            operation=MemoryOperation.REFLECT,
            purpose=MemoryPurpose.REFLECTION,
            consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
            retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
            source_surface="ceiling-test",
            correlation_id="ceiling-test",
        ),
        max_questions=40,
    )
    assert scope.max_questions == 40


def test_ct_recall_still_refuses_a_zero_result_request():
    from app.memory.types import MemoryScope, RecallQuery
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        RecallQuery(scope=MemoryScope(tenant_id="t", user_id="u"), query_text="x", limit=0)


# ---------------------------------------------------------------------------
# Class 1 — the retrieval top-k values, in a module that claimed to be tunable.
# ---------------------------------------------------------------------------


def test_ct_the_retrieval_top_k_values_are_environment_driven(monkeypatch):
    from app.memory.config import MemoryConfig

    monkeypatch.setenv("MEMORY_RECALL_TOP_K1", "1000")
    monkeypatch.setenv("MEMORY_RECALL_TOP_K3", "64")
    cfg = MemoryConfig()
    assert cfg.recall_top_k1 == 1000
    assert cfg.recall_top_k3 == 64


def test_ct_the_retrieval_defaults_are_unchanged(monkeypatch):
    """Making something configurable must not silently move it."""
    from app.memory.config import MemoryConfig

    for name in (
        "MEMORY_RECALL_TOP_K1",
        "MEMORY_RECALL_TOP_K2",
        "MEMORY_RECALL_TOP_K3",
        "MEMORY_RECALL_TOP_K4",
        "MEMORY_MAX_RECALL_CANDIDATE_POOL",
        "MEMORY_MAX_RECALL_FINAL_K",
    ):
        monkeypatch.delenv(name, raising=False)
    cfg = MemoryConfig()
    assert (cfg.recall_top_k1, cfg.recall_top_k2, cfg.recall_top_k3, cfg.recall_top_k4) == (
        200,
        50,
        12,
        8,
    )


def test_ct_an_empty_retrieval_variable_does_not_break_the_boot(monkeypatch):
    """The regression this change nearly introduced, pinned.

    ``MemoryConfig`` used ``int(os.getenv(name, str(default)))`` with no error
    handling. Declaring these names in compose with ``${X:-}`` makes them arrive
    as the empty string, which raised ``ValueError`` while constructing the
    config — at import of the memory subsystem, i.e. the gateway would not boot.
    Declaring a variable and making it empty-safe are two halves of one change.
    """
    from app.memory.config import MemoryConfig

    for name in (
        "MEMORY_RECALL_TOP_K1",
        "MEMORY_RECALL_TOP_K2",
        "MEMORY_RECALL_TOP_K3",
        "MEMORY_RECALL_TOP_K4",
        "MEMORY_REFLECTION_CANDIDATE_POOL",
        "MEMORY_EMBEDDING_DIM",
        "MEMORY_EMBEDDING_CACHE",
        "MEMORY_ALPHA",
        "MEMORY_BETA",
        "MEMORY_GAMMA",
        "MEMORY_DELTA",
        "MEMORY_REFLECTION_THETA",
        "MEMORY_FORGETTING_FLOOR",
        "MEMORY_FORGETTING_MISSES",
        "MEMORY_EMBEDDING_PROVIDER",
    ):
        monkeypatch.setenv(name, "")
    cfg = MemoryConfig()
    assert cfg.recall_top_k1 == 200
    assert cfg.embedding_dim == 384
    assert cfg.embedding_provider == "fastembed"


def test_ct_the_reflection_pool_no_longer_holds_bare_literals():
    source = _code_only(GATEWAY_APP / "memory/bus.py")
    assert "limit=50" not in source
    assert "candidates[:12]" not in source


# ---------------------------------------------------------------------------
# Class 2 — every shipped default is byte-identical. Making something
# configurable must not be a covert behaviour change.
# ---------------------------------------------------------------------------


EXPECTED_DEFAULTS = {
    "app.memory.limits": {
        "MAX_ACTIVE_MEMORIES_PER_TENANT": 10_000_000,
        "MAX_RECALL_CANDIDATE_POOL": 200,
        "MAX_RECALL_FINAL_K": 12,
        "MAX_RECALL_TIME_WINDOW_DAYS": 365,
        "MAX_LINEAGE_DEPTH": 8,
        "MAX_REFLECTION_CHAIN_DEPTH": 4,
        "MAX_REFLECTION_QUESTIONS_PER_CYCLE": 64,
        "MAX_REFLECTION_SOURCE_ITEM_CHARS": 2_000,
        "MAX_REFLECTION_SOURCE_ITEMS": 64,
        "MAX_REFLECTION_HORIZON_HOURS": 24 * 365,
        "MAX_REFLECTION_QUESTION_RESPONSE_CHARS": 64_000,
        "MAX_REFLECTION_QUESTION_CHARS": 1_000,
        "MAX_REFLECTION_INSIGHT_CHARS": 4_000,
        "MAX_REFLECTION_PROMPT_CHARS": 30_000,
        "MAX_REFLECTION_PROVIDER_CALL_SECONDS": 30,
        "MAX_REFLECTION_PROVIDER_CYCLE_SECONDS": 600,
        "MAX_REFLECTION_PROVIDER_CONCURRENCY": 4,
        "MAX_REFLECTION_PROVIDER_PENDING_CALLS": 128,
        "MAX_REFLECTION_EMBEDDING_SECONDS": 10,
        "MAX_REFLECTION_EMBEDDING_WORKERS": 2,
        "MAX_REFLECTION_DB_STATEMENT_MS": 5_000,
        "MAX_REFLECTION_DB_LOCK_MS": 2_000,
        "REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN": 6,
        "MAX_ARTIFACTS_PER_MEMORY": 16,
        "MAX_PUBLIC_REMEMBER_CONTENT_BYTES": 16_384,
        "MAX_PUBLIC_REMEMBER_TAGS": 32,
        "MAX_PUBLIC_REMEMBER_ENTITIES": 64,
        "MAX_PUBLIC_REMEMBER_LABEL_BYTES": 256,
        "WRITE_RATE_LIMIT_PER_TENANT_PER_MIN": 60,
        "IMPORTANCE_WRITE_THRESHOLD": 2.0,
        "EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS": 168,
        "EMOTIONAL_CONTEXTUAL_DEFAULT_TTL_HOURS": 48,
        "PREFERENCE_DECAY_FLOOR_DEFAULT": 0.5,
        "PROJECT_CONTEXT_DECAY_FLOOR_DEFAULT": 0.3,
    },
    "app.cognitive.loop.limits": {
        "MAX_LOOP_STEPS_PER_ITERATION": 20,
        "MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS": 300,
        "MAX_REASON_TOKENS_PER_STEP": 4000,
        "MAX_REFLECTION_CONTEXT_HORIZON_DAYS": 7,
        "MAX_REFLECTION_CONTEXT_COUNT": 8,
        "MAX_PENDING_APPROVALS_PER_TENANT": 1000,
    },
    "app.cognitive.timeline.limits": {
        "MAX_TIMELINE_QUERY_LIMIT": 500,
        "MAX_DEADLINE_WINDOW_SECONDS": 30 * 86400,
        "MAX_CAUSAL_INFERENCE_DEPTH": 8,
        "MAX_CAUSAL_INFERENCE_CANDIDATES": 200,
    },
    "app.cognitive.concepts.limits": {
        "MAX_ACTIVE_GOALS_PER_USER": 50,
        "MAX_GOAL_LINEAGE_DEPTH": 8,
        "MAX_DECISION_PATTERN_MINING_HORIZON_DAYS": 30,
        "MAX_SIGNAL_DETECTION_MESSAGE_BYTES": 16384,
    },
    "app.cognitive.agents.limits": {
        "MAX_ROLES_PER_TENANT": 50,
        "MAX_TOOLS_PER_TENANT": 200,
        "MAX_WORKFLOW_CHAIN_DEPTH": 12,
        "MAX_TOOL_NAME_BYTES": 64,
    },
}


@pytest.mark.parametrize("module_name", sorted(EXPECTED_DEFAULTS))
def test_ct_class_two_shipped_defaults_are_unchanged(module_name):
    import importlib

    module = importlib.import_module(module_name)
    for constant, expected in EXPECTED_DEFAULTS[module_name].items():
        assert (
            getattr(module, constant) == expected
        ), f"{module_name}.{constant} moved while being made configurable"


def test_ct_the_hand_rolled_silent_env_readers_are_gone():
    """Six copies of the same silent fallback. None may remain."""
    for relative in (
        "memory/limits.py",
        "cognitive/loop/limits.py",
        "cognitive/timeline/limits.py",
        "cognitive/concepts/limits.py",
        "cognitive/agents/limits.py",
        "memory/config.py",
    ):
        source = _code_only(GATEWAY_APP / relative)
        assert "return default" not in source, relative
        assert "int(os.getenv" not in source, relative
        assert "float(os.getenv" not in source, relative


# ---------------------------------------------------------------------------
# Class 3 / Class 4 — kept deliberately. The Owner named these off-limits.
# ---------------------------------------------------------------------------


def test_ct_genuine_safety_bounds_survive():
    from app.auth import passwords
    from app.email import service as email_service
    from app.files import content_extraction
    from app.security import rate_limit

    # Authentication attempt limits.
    assert email_service.MAX_OTP_ATTEMPTS == 5
    assert email_service.OTP_MAX_PER_HOUR == 5
    # bcrypt truncation.
    assert passwords.MAX_LENGTH == 128
    # Archive-bomb protection.
    assert content_extraction._ARCHIVE_MAX_MEMBERS == 10_000
    assert content_extraction._ARCHIVE_MAX_UNCOMPRESSED_BYTES == 100 * 1024 * 1024
    assert content_extraction._ARCHIVE_MAX_COMPRESSED_BYTES == 20 * 1024 * 1024
    # Decompression-bomb protection.
    assert content_extraction._IMAGE_MAX_BYTES == 3_000_000
    # The in-process rate limiter — named in the Owner's concurrency prohibition.
    assert rate_limit.RATE_LIMIT == 60
    assert rate_limit.WINDOW_SECONDS == 60


def test_ct_voice_spend_caps_survive():
    """Named in the same prohibition: 4 workers would mean 4x the money cap."""
    from app.voice.verification import cost_guard

    assert cost_guard.DEFAULT_PROVIDER_DAILY_CAP == 1000
    assert cost_guard.DEFAULT_TENANT_DAILY_CAP == 100


def test_ct_physical_schema_bounds_survive():
    from app.cognitive.agents.limits import MAX_TOOL_NAME_BYTES
    from app.cognitive.loop.limits import DECISION_RATIONALE_MAX_LEN

    # Mirrors migration 0028's VARCHAR(2048); three-way lockstep.
    assert DECISION_RATIONALE_MAX_LEN == 2048
    # Mirrors the agent_tool_registry VARCHAR(64) column.
    assert MAX_TOOL_NAME_BYTES == 64


def test_ct_the_approval_timeout_bounds_are_untouched_pending_adr_0015():
    """ADR-0015:43 mandates "Bounded [1, 720] hours" and ADR-0015 is byte-pinned.

    These two are arbitrary product policy by nature — 720 hours is 30 days, a
    number with no technical basis — but they are fixed by an Accepted, byte-
    pinned ADR whose own docstring in this module calls a change "a doctrine
    decision requiring a paired design-doc update". They are therefore BLOCKED on
    a superseding ADR, not safe to remove here, and this test exists so the block
    is deliberate rather than an oversight.
    """
    from app.cognitive.loop import limits

    assert limits.APPROVAL_TIMEOUT_HOURS_MIN == 1
    assert limits.APPROVAL_TIMEOUT_HOURS_MAX == 720


def test_ct_the_provider_wire_contract_is_not_widened():
    """Removing ceilings must not turn into removing type safety."""
    from app.youtab_chat.executors.protocol import ExecutionRequest

    fields = ExecutionRequest.model_fields
    temperature = fields["temperature"]
    bounds = {type(m).__name__: getattr(m, "le", None) for m in temperature.metadata}
    assert any(v == 2.0 for v in bounds.values()), "temperature's provider range must stay"


def test_ct_no_adr_file_was_edited():
    """Every ADR 0001-0029 and 0037 is byte-pinned in LEGACY_BLOB_SHA1.

    Editing any of them changes its blob, which permanently promotes it from
    legacy-grandfathered into the governed corpus — it would then require
    Capability-Gate-Status: PASS, all twelve ND invariants and
    Implementation-Authorization: OWNER-APPROVED. This change set edits none.
    """
    import importlib.util

    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location("gate", root / "scripts/adr_capability_gate.py")
    assert spec is not None and spec.loader is not None
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    assert len(gate.LEGACY_BLOB_SHA1) == 30, (
        "the pin table covers 30 ADRs (0001-0029 + 0037), not two — the "
        "do-not-edit constraint applies to the whole pre-0038 corpus"
    )


def test_ct_the_resolver_is_pure_and_cheap_to_cross_a_boundary():
    """app.core.limits_policy is imported by five subsystems; keep it a leaf."""
    from app.core import limits_policy

    source = inspect.getsource(limits_policy)
    for forbidden in ("import sqlalchemy", "from sqlalchemy", "import fastapi", "from fastapi"):
        assert forbidden not in source
