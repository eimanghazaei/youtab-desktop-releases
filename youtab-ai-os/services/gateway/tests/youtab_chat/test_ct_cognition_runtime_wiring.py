"""Owner mandate §7 — the removed ceilings are gone from the RUNTIME path.

The policy record and the console are tested elsewhere. What is asserted here is
that the request path actually consults them: that the entitlement is read and
reaches the budgeter, that an unresolvable entitlement fails open to the engine's
physical capacity rather than to a compiled number, and that neither of the two
reasoning pins still exists.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.usage.contracts import UsageRefusalCode, UsageRefused
from app.youtab_chat import context_budget, endpoint, usage_gate
from app.youtab_chat.executors.protocol import ExecutionRequest
from app.youtab_chat.schemas import ChatMessageIn, ChatMessageOut
from sqlalchemy.exc import SQLAlchemyError

IDENTITY = ModelIdentity(provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3")


def _message(sequence: int, role: str, content: str) -> ChatMessageOut:
    return ChatMessageOut(
        id=f"m-{sequence}",
        thread_id="thread-1",
        sequence=sequence,
        role=role,
        content=content,
        files=[],
    )


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    descriptor = SimpleNamespace(
        capabilities=SimpleNamespace(context_window=1_048_576, prompt_cache=True)
    )
    monkeypatch.setattr(context_budget, "_engine_descriptor", lambda _identity: descriptor)


# ---------------------------------------------------------------------------
# Both reasoning pins are gone.
# ---------------------------------------------------------------------------


def test_ct_the_endpoint_no_longer_holds_a_forced_reasoning_constant() -> None:
    """POSITIVE CONTROL for the second of the two locks.

    ``FORCED_REASONING_EFFORT`` was used in place of ``payload.reasoning_effort``
    when building the ``ExecutionRequest``, so lifting only the schema validator
    would have changed nothing at all. If this attribute comes back, the payload
    is being ignored again.
    """
    assert not hasattr(endpoint, "FORCED_REASONING_EFFORT")


def test_ct_the_schema_no_longer_holds_a_coercing_validator() -> None:
    """POSITIVE CONTROL for the first lock."""
    assert not hasattr(ChatMessageIn, "_pin_reasoning_effort")


def test_ct_the_endpoint_resolves_through_the_policy() -> None:
    """The endpoint must consult the policy, not a constant of its own."""
    assert hasattr(endpoint, "load_cognition_policy")
    assert hasattr(endpoint, "active_context_tokens_for")


# ---------------------------------------------------------------------------
# The entitlement read: fail-open, and to a PHYSICAL bound.
# ---------------------------------------------------------------------------


def test_ct_entitlement_is_read_and_returned(monkeypatch) -> None:
    monkeypatch.setattr(
        usage_gate,
        "resolve_authority",
        lambda _db, **_kw: SimpleNamespace(
            entitlements=SimpleNamespace(active_context_tokens=32_768)
        ),
    )
    value = usage_gate.active_context_tokens_for(
        lambda: SimpleNamespace(close=lambda: None),
        billing_account_id="tenant-1",
    )
    assert value == 32_768


def test_ct_a_governance_refusal_fails_open_to_none(monkeypatch, caplog) -> None:
    """None, never a compiled number.

    Refusing the turn would convert a bookkeeping outage into an outage, which is
    the same trade ``reserve_turn`` already makes. Returning a number here would
    reinstate exactly the compiled ceiling the mandate removed.
    """

    def _refuse(_db, **_kw):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            "governance unavailable",
        )

    monkeypatch.setattr(usage_gate, "resolve_authority", _refuse)
    caplog.set_level(logging.WARNING)

    value = usage_gate.active_context_tokens_for(
        lambda: SimpleNamespace(close=lambda: None),
        billing_account_id="tenant-1",
    )

    assert value is None
    assert "active_context_unresolved" in caplog.text


def test_ct_a_database_outage_fails_open_to_none(monkeypatch) -> None:
    monkeypatch.setattr(
        usage_gate,
        "resolve_authority",
        lambda _db, **_kw: (_ for _ in ()).throw(SQLAlchemyError("down")),
    )
    assert (
        usage_gate.active_context_tokens_for(
            lambda: SimpleNamespace(close=lambda: None),
            billing_account_id="tenant-1",
        )
        is None
    )


def test_ct_a_nonsense_entitlement_is_treated_as_unset(monkeypatch) -> None:
    """Zero or negative is not a ceiling of zero — it is an absent answer.

    A literal reading would produce a context budget of nothing, i.e. a turn
    that cannot carry even the user's own message.
    """
    monkeypatch.setattr(
        usage_gate,
        "resolve_authority",
        lambda _db, **_kw: SimpleNamespace(entitlements=SimpleNamespace(active_context_tokens=0)),
    )
    assert (
        usage_gate.active_context_tokens_for(
            lambda: SimpleNamespace(close=lambda: None),
            billing_account_id="tenant-1",
        )
        is None
    )


def test_ct_a_programming_error_is_not_swallowed(monkeypatch) -> None:
    """POSITIVE CONTROL: fail-open covers outages, not bugs.

    ``reserve_turn`` makes the same distinction deliberately — a bug must
    surface rather than silently disable the read.
    """
    monkeypatch.setattr(
        usage_gate,
        "resolve_authority",
        lambda _db, **_kw: (_ for _ in ()).throw(TypeError("bug")),
    )
    with pytest.raises(TypeError):
        usage_gate.active_context_tokens_for(
            lambda: SimpleNamespace(close=lambda: None),
            billing_account_id="tenant-1",
        )


# ---------------------------------------------------------------------------
# The executor seam: the resolved number reaches budgeting.
# ---------------------------------------------------------------------------


def _long_history():
    history = [_message(0, "system", "policy" * 20)]
    for index in range(1, 60):
        history.append(_message(index, "user" if index % 2 else "assistant", "x" * 400))
    history.append(_message(60, "user", "سلام"))
    return history


def test_ct_execution_request_threads_the_entitlement_into_budgeting() -> None:
    """The field is not decoration — it must change what the model sees.

    Budgeting happens inside a Pydantic validator that can never reach a
    database, which is why the ladder it replaced was compiled. This asserts the
    resolved number actually crosses that seam.
    """
    history = _long_history()

    entitled = ExecutionRequest(
        model_identity=IDENTITY,
        messages=history,
        max_tokens=512,
        active_context_tokens=4_096,
    )
    unentitled = ExecutionRequest(
        model_identity=IDENTITY,
        messages=history,
        max_tokens=512,
    )

    assert len(entitled.messages) < len(history)
    assert len(unentitled.messages) == len(history)


def test_ct_a_short_turn_keeps_its_thread_through_the_executor_seam() -> None:
    """End-to-end regression for the defect, at the seam the endpoint uses.

    A four-character follow-up after a long conversation used to arrive at the
    provider with the conversation removed.
    """
    history = _long_history()
    request = ExecutionRequest(
        model_identity=IDENTITY,
        messages=history,
        max_tokens=512,
        active_context_tokens=32_768,
    )
    # The thread survives, and the newest turn is still last.
    assert len(request.messages) > 20
    assert request.messages[-1].content == "سلام"
    assert request.messages[0].role == "system"


def test_ct_every_reasoning_level_survives_the_executor_seam() -> None:
    """POSITIVE CONTROL: no layer between the API and the provider re-pins it."""
    for level in ("none", "low", "medium", "high"):
        request = ExecutionRequest(
            model_identity=IDENTITY,
            messages=[_message(0, "user", "question")],
            reasoning_effort=level,
        )
        assert request.reasoning_effort == level


def test_ct_a_zero_entitlement_cannot_reach_the_executor() -> None:
    """POSITIVE CONTROL: the seam refuses a value that would starve the turn."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ExecutionRequest(
            model_identity=IDENTITY,
            messages=[_message(0, "user", "question")],
            active_context_tokens=0,
        )
