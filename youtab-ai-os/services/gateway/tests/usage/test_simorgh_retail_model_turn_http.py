"""HTTP dispatch tests for model-turn retail settlement (BF1 buffer, BF3 hold-release).

Covers:
  * Non-streaming success → ledger reserved→settled (provider_reported, retail_model_turn).
  * Non-streaming engine error (BF3) → ledger reserved→failed before exception propagates.
  * Non-streaming settlement error (BF3) → ledger reserved→failed before exception propagates.
  * Streaming success (BF1) → non-terminal chunks buffered until settle, then flushed.
  * Streaming settlement error (BF1+BF3) → no content chunks, error frame, ledger failed.

All tests use a real Postgres journal and ledger; only the network/engine layer is mocked.
"""

import json
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from app.brain.contracts import MemoryWriteDisposition
from app.brain.journal import BrainJournal
from app.brain.memory_link import BrainMemory, BrainRecallPage
from app.brain.runtime import SimorghBrain
from app.cognitive.model_router.models import ModelFamily, ModelIdentity, SovereigntyClass
from app.db.subscription_models import Subscription
from app.db.usage_ledger_models import UsageLedgerEvent, UsageReservation
from app.inference import routes, simorgh
from app.inference.schemas import ChatCompletionsRequest
from app.usage.contracts import UsageRefused, UsageRefusalCode
from app.youtab_chat.executors.protocol import (
    ExecutionResult,
    TokenFrame,
    UsageRecordOutcome,
    UsageSnapshot,
)
from sqlalchemy import select

from .harness import FLASH, POSTGRES_ONLY, PRODUCT, WIDE_KEY, authority_of, new_account
from .test_simorgh_retail_binding import _publish
from .test_simorgh_retail_credit_hold import _fund

pytestmark = POSTGRES_ONLY

_CONTENT = "Top customers: Acme Corp, Beta Ltd, Gamma Inc."


class _FakeEngine:
    engine_id = FLASH
    family = ModelFamily.DEEPSEEK.value

    class capabilities:
        tool_calling = False
        semantic_streaming = True


def _fake_identity() -> ModelIdentity:
    return ModelIdentity(provider="ollama", family=ModelFamily.DEEPSEEK, variant="v4_flash")


def _fake_usage() -> UsageSnapshot:
    snap = UsageSnapshot()
    assert snap.record_provider_usage({
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 10},
        "completion_tokens_details": {"reasoning_tokens": 15},
    }) is UsageRecordOutcome.ACCEPTED
    return snap


def _subscribe(db, account: str) -> None:
    """Create a verified paid subscription for the test account on WIDE_KEY."""
    db.add(Subscription(
        id=f"sub-{uuid.uuid4().hex}",
        org_id=account,
        product_id=PRODUCT,
        plan_id="plan-retail-test",
        status="active",
        active=True,
        package_key=WIDE_KEY,
        payment_verified_at=datetime.now(UTC) - timedelta(days=1),
        current_period_end=None,
    ))
    db.flush()


def _setup_db(db) -> str:
    """Publish entitlement, subscribe and fund a fresh account; return the account id."""
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _subscribe(db, account)
    _fund(db, account, 100_000_000)  # 100 EUR; covers large estimated-usage reservations
    # Commit so that package version, subscription and funding rows are visible
    # to the separate sessions used by _reserve_retail_model and _settle_retail_model.
    db.commit()
    return account


def _make_principal(account: str) -> dict:
    uid = f"u{uuid.uuid4().hex[:12]}"
    wsid = f"ws{uuid.uuid4().hex[:12]}"
    return {
        "tenant_id": account,
        "user_id": uid,
        "workspace_id": wsid,
        "session_id": None,
        "customer_key_id": f"ck{uuid.uuid4().hex[:12]}",
        "retail_billing_account_id": account,  # must equal tenant_id
        "organization_id": None,
    }



def _mock_brain(sessions) -> SimorghBrain:
    return SimorghBrain(
        memory=BrainMemory(),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=sessions),
    )


def _wire(stream: bool = False) -> ChatCompletionsRequest:
    return ChatCompletionsRequest(
        model="simorgh",
        messages=[{"role": "user", "content": "List the top three customers."}],
        stream=stream,
    )


def _patch_common(monkeypatch, sessions, principal: dict) -> None:
    """Patches shared by every test: auth, engine admission, brain, billing session."""
    monkeypatch.setattr(routes, "_require_simorgh_enabled", lambda *_: None)
    monkeypatch.setattr(routes, "_admit_simorgh", lambda *a, **kw: (_FakeEngine(), _fake_identity(), None))
    monkeypatch.setattr(simorgh, "workspace_for", lambda *_: None)
    monkeypatch.setattr(simorgh, "sovereignty_class_for_identity", lambda *_: SovereigntyClass.LOCAL)
    monkeypatch.setattr(simorgh, "get_brain", lambda: _mock_brain(sessions))
    monkeypatch.setattr(simorgh, "SessionLocal", sessions)
    monkeypatch.setattr(simorgh, "require_current_customer_key", lambda *_: None)
    # Memory recall/write with workspace=None returns a degradation, which makes the
    # Brain turn complete as DEGRADED instead of COMPLETED. require_reported_model_turn
    # refuses DEGRADED outcomes (no response_sha256 written). Patch both methods to
    # return success with no memories so the turn completes as COMPLETED.
    monkeypatch.setattr(
        BrainMemory, "recall_page",
        AsyncMock(return_value=BrainRecallPage(memories=(), continuation=None, degradation=None)),
    )
    monkeypatch.setattr(
        BrainMemory, "remember_turn",
        AsyncMock(return_value=(MemoryWriteDisposition.PERSISTED, None)),
    )


def _reserved_rows(db, account: str):
    return list(db.scalars(
        select(UsageReservation).where(UsageReservation.billing_account_id == account)
    ))


def _events_for(db, reservation_id: str):
    return list(db.scalars(
        select(UsageLedgerEvent)
        .where(UsageLedgerEvent.reservation_id == reservation_id)
        .order_by(UsageLedgerEvent.sequence)
    ))


async def _collect_stream(response) -> list[str]:
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# Non-streaming: successful settlement
# ---------------------------------------------------------------------------

async def test_non_stream_successful_settlement(db, sessions, monkeypatch):
    """Provider returns content → settle called → ledger shows reserved→settled."""
    account = _setup_db(db)
    principal = _make_principal(account)
    _patch_common(monkeypatch, sessions, principal)
    monkeypatch.setattr(
        simorgh, "execute_compatible_inference",
        AsyncMock(return_value=(
            ExecutionResult(
                content=_CONTENT, tool_calls=[], model_identity=_fake_identity(), finish_reason="stop",
            ),
            _fake_usage(),
        )),
    )

    result = await routes.inference_chat_completions(
        _wire(), principal=principal, idempotency_key="mdl-ns-success-001",
    )

    assert result["choices"][0]["message"]["content"] == _CONTENT
    assert result.get("simorgh_result") is not None

    db.expire_all()
    rows = _reserved_rows(db, account)
    assert len(rows) == 1
    assert rows[0].state == "settled"
    events = _events_for(db, rows[0].id)
    assert [e.event_type for e in events] == ["reserved", "settled"]
    assert events[1].reason_code == "retail_model_turn"
    assert events[1].usage_source == "provider_reported"
    assert events[1].uncached_input_tokens == 90   # prompt 100 - cached 10
    assert events[1].output_tokens == 25            # completion(40) - reasoning(15) = 25
    assert events[1].reasoning_tokens == 15


# ---------------------------------------------------------------------------
# Non-streaming: engine error releases hold (BF3)
# ---------------------------------------------------------------------------

async def test_non_stream_engine_error_releases_hold(db, sessions, monkeypatch):
    """Engine raises after reservation → _fail_retail_model called → ledger reserved→failed."""
    account = _setup_db(db)
    principal = _make_principal(account)
    _patch_common(monkeypatch, sessions, principal)
    monkeypatch.setattr(
        simorgh, "execute_compatible_inference",
        AsyncMock(side_effect=RuntimeError("upstream engine timeout")),
    )

    with pytest.raises(Exception):
        await routes.inference_chat_completions(
            _wire(), principal=principal, idempotency_key="mdl-ns-engine-err-001",
        )

    db.expire_all()
    rows = _reserved_rows(db, account)
    assert len(rows) == 1
    assert rows[0].state == "failed"
    events = _events_for(db, rows[0].id)
    assert [e.event_type for e in events] == ["reserved", "failed"]


# ---------------------------------------------------------------------------
# Non-streaming: settlement error releases hold (BF3)
# ---------------------------------------------------------------------------

async def test_non_stream_settlement_error_releases_hold(db, sessions, monkeypatch):
    """_settle_retail_model raises UsageRefused → _fail_retail_model called → ledger failed."""
    account = _setup_db(db)
    principal = _make_principal(account)
    _patch_common(monkeypatch, sessions, principal)
    monkeypatch.setattr(
        simorgh, "execute_compatible_inference",
        AsyncMock(return_value=(
            ExecutionResult(
                content=_CONTENT, tool_calls=[], model_identity=_fake_identity(), finish_reason="stop",
            ),
            _fake_usage(),
        )),
    )
    # Simulate a settlement that raises (e.g. RETAIL_CREDIT_INSUFFICIENT).
    def _raise_settle(*_a, **_kw):
        raise UsageRefused(UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT, {})

    monkeypatch.setattr(simorgh, "_settle_retail_model", _raise_settle)

    with pytest.raises(Exception):
        await routes.inference_chat_completions(
            _wire(), principal=principal, idempotency_key="mdl-ns-settle-err-001",
        )

    db.expire_all()
    rows = _reserved_rows(db, account)
    assert len(rows) == 1
    assert rows[0].state == "failed"
    events = _events_for(db, rows[0].id)
    assert [e.event_type for e in events] == ["reserved", "failed"]


# ---------------------------------------------------------------------------
# Streaming: chunks buffered until settlement (BF1)
# ---------------------------------------------------------------------------

async def test_stream_buffers_until_settled(db, sessions, monkeypatch):
    """Non-terminal SSE chunks held back until settle succeeds; ledger shows settled."""
    account = _setup_db(db)
    principal = _make_principal(account)
    _patch_common(monkeypatch, sessions, principal)

    _usage = _fake_usage()

    async def _frames():
        yield TokenFrame(delta="Top customers: Acme Corp"), _usage
        yield TokenFrame(delta=", Beta Ltd, Gamma Inc.", done=True, finish_reason="stop"), _usage

    async def _mock_start_stream(req, *, tenant_id, user_id, model_identity, executor, messages=None):
        async def _close():
            pass
        return _frames(), _usage, _close

    monkeypatch.setattr(simorgh, "start_compatible_stream", _mock_start_stream)

    response = await routes.inference_chat_completions(
        _wire(stream=True), principal=principal, idempotency_key="mdl-st-ok-001",
    )
    chunks = await _collect_stream(response)

    content_chunks = [c for c in chunks if '"delta"' in c and '"content"' in c and "simorgh_result" not in c]
    terminal_chunks = [c for c in chunks if "simorgh_result" in c]
    error_chunks = [c for c in chunks if "simorgh_incomplete" in c]
    done_chunks = [c for c in chunks if "[DONE]" in c]

    assert error_chunks == [], "settlement error must not produce an error frame"
    assert len(content_chunks) >= 1, "at least one non-terminal content chunk expected"
    assert len(terminal_chunks) == 1
    assert len(done_chunks) == 1

    db.expire_all()
    rows = _reserved_rows(db, account)
    assert len(rows) == 1
    assert rows[0].state == "settled"
    events = _events_for(db, rows[0].id)
    assert [e.event_type for e in events] == ["reserved", "settled"]
    assert events[1].reason_code == "retail_model_turn"


# ---------------------------------------------------------------------------
# Streaming: settlement error yields error frame, hold released (BF1 + BF3)
# ---------------------------------------------------------------------------

async def test_stream_settlement_error_no_content(db, sessions, monkeypatch):
    """Settlement raises → _fail_retail_model called → error SSE frame; no content leaked."""
    account = _setup_db(db)
    principal = _make_principal(account)
    _patch_common(monkeypatch, sessions, principal)

    _usage = _fake_usage()

    async def _frames():
        yield TokenFrame(delta="secret content"), _usage
        yield TokenFrame(delta=" more secret.", done=True, finish_reason="stop"), _usage

    async def _mock_start_stream(req, *, tenant_id, user_id, model_identity, executor, messages=None):
        async def _close():
            pass
        return _frames(), _usage, _close

    monkeypatch.setattr(simorgh, "start_compatible_stream", _mock_start_stream)

    def _raise_settle_stream(*_a, **_kw):
        raise UsageRefused(UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT, {})

    monkeypatch.setattr(simorgh, "_settle_retail_model", _raise_settle_stream)

    response = await routes.inference_chat_completions(
        _wire(stream=True), principal=principal, idempotency_key="mdl-st-err-001",
    )
    chunks = await _collect_stream(response)

    content_chunks = [c for c in chunks if '"delta"' in c and '"content"' in c and "simorgh_result" not in c]
    error_chunks = [c for c in chunks if "simorgh_incomplete" in c]

    assert content_chunks == [], "client must receive no content before billing is confirmed"
    assert len(error_chunks) == 1

    db.expire_all()
    rows = _reserved_rows(db, account)
    assert len(rows) == 1
    assert rows[0].state == "failed"
    events = _events_for(db, rows[0].id)
    assert [e.event_type for e in events] == ["reserved", "failed"]


# ---------------------------------------------------------------------------
# Reserve guard: unmapped engine → GOVERNANCE_UNAVAILABLE before hold created
# ---------------------------------------------------------------------------

async def test_non_stream_unmapped_engine_refuses_before_hold(db, sessions, monkeypatch):
    """profile_id_for_engine returns None → GOVERNANCE_UNAVAILABLE raised; no hold created."""
    account = _setup_db(db)
    principal = _make_principal(account)
    _patch_common(monkeypatch, sessions, principal)
    # Simulate an engine that has no profile mapping.
    monkeypatch.setattr(simorgh, "profile_id_for_engine", lambda _: None)

    with pytest.raises(Exception) as exc_info:
        await routes.inference_chat_completions(
            _wire(), principal=principal, idempotency_key="mdl-ns-unmapped-001",
        )

    # Routes converts GOVERNANCE_UNAVAILABLE → 503; no reservation was created.
    from fastapi import HTTPException
    err = exc_info.value
    assert isinstance(err, HTTPException), f"expected HTTPException, got {type(err)}"
    assert err.status_code == 503

    db.expire_all()
    rows = _reserved_rows(db, account)
    assert rows == [], "no reservation must be created when profile lookup fails"
