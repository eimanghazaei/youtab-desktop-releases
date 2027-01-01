"""Only an exact, complete code task can carry Brain's private arithmetic proof."""

import hashlib
import json

import pytest
from app.brain.contracts import BrainDecision, BrainRequest, Principal
from app.brain.journal import BrainJournal, load_trace
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.db.usage_ledger_models import UsageReservation
from app.usage.contracts import UsageRefused
from app.usage.retail_code_evidence import require_verified_code_turn
from app.youtab_chat.schemas import ChatMessageOut


def _turn(fake_bus, brain_session_factory, *, history=()):
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )
    return brain.begin(
        BrainRequest(
            request_id="proof-binding",
            principal=Principal(tenant_id="owned", user_id="reader", surface="inference"),
            utterance="19*23",
            native_history=history,
        )
    )


async def test_personal_attachment_proof_is_local_and_bound(fake_bus, brain_session_factory, monkeypatch):
    from app.files import delimited_data
    raw = b"Uren,Prijs\n1.25,8\n2.5,9\n"
    attachment = dict(raw=raw, extension="csv", source_sha256=hashlib.sha256(raw).hexdigest())
    managed = _turn(fake_bus, brain_session_factory)
    await managed.prepare(recall_memory=False)
    with pytest.raises(ValueError, match="scope_or_digest"):
        managed.verify_personal_file(**attachment)
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )
    turn = brain.begin(BrainRequest(request_id="personal-file",
        principal=Principal(tenant_id="local-desktop", user_id="reader", surface="work"),
        utterance="میشه بهم بگی در مجموع چند ساعت کار ثبت شده؟"))
    await turn.prepare(recall_memory=False)
    with pytest.raises(ValueError, match="scope_or_digest"):
        turn.verify_personal_file(**{**attachment, "raw": raw + b"3,4\n"})
    with monkeypatch.context() as m:
        m.setattr(delimited_data, "readback_table_scalar", lambda *args, **kwargs: {})
        with pytest.raises(ValueError, match="readback_unverified"):
            turn.verify_personal_file(**attachment)
    response, query = turn.verify_personal_file(**attachment)
    assert query["column"] == "Uren" and json.loads(response)["rows"][0]["value"] == "15/4"
    with pytest.raises(ValueError, match="task_proof_binding_mismatch"):
        await turn.complete("999", persist_memory=False)
    result = await turn.complete(response, persist_memory=False)
    assert turn.is_durably_closed and result.task_proof.source_sha256 == attachment["source_sha256"]
    assert result.task_proof.verifier == "local_table_readback" and result.task_proof.workspace_id is None


def _message(role, content, sequence):
    return ChatMessageOut(
        id=f"m-{sequence}", thread_id="wire", sequence=sequence, role=role, content=content
    )


async def test_exact_arithmetic_proof_is_private_and_durably_closed(fake_bus, brain_session_factory):
    turn = _turn(fake_bus, brain_session_factory, history=(_message("user", "19*23", 0),))
    await turn.prepare(recall_memory=False)
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    result = await turn.complete("437", persist_memory=False)
    assert result.task_proof is not None
    assert result.task_proof.response_sha256 and "task_proof" not in result.model_dump()
    assert turn.is_durably_closed
    assert load_trace(turn.brain_run_id, session_factory=brain_session_factory).steps()[-1] == "run_closed"


async def test_retail_code_gate_binds_durable_run_to_one_hold(fake_bus, brain_session_factory):
    turn = _turn(fake_bus, brain_session_factory, history=(_message("user", "19*23", 0),))
    await turn.prepare(recall_memory=False)
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    result = await turn.complete("437", persist_memory=False)
    hold = UsageReservation(
        retail_commercial_version_id="published-version", state="reserved",
        correlation_id=turn.brain_run_id, tenant_id="owned", principal_user_id="reader",
        billing_account_id="owned-account",
    )
    with brain_session_factory() as db:
        def check(*, request=turn.request, result=result, account="owned-account"):
            require_verified_code_turn(
                db, reservation=hold, billing_account_id=account,
                request=request, result=result,
            )

        check()
        with pytest.raises(UsageRefused, match="retail code proof unavailable"):
            check(account="foreign-account")
        for field, wrong in (
            ("correlation_id", "other-run"), ("tenant_id", "foreign"),
            ("principal_user_id", "other-user"), ("state", "released"),
            ("retail_commercial_version_id", None),
        ):
            original = getattr(hold, field)
            setattr(hold, field, wrong)
            with pytest.raises(UsageRefused, match="retail code proof unavailable"):
                check()
            setattr(hold, field, original)
        with pytest.raises(UsageRefused, match="retail code proof unavailable"):
            check(request=turn.request.model_copy(update={"request_id": "other-request"}))
        with pytest.raises(UsageRefused, match="retail code proof unavailable"):
            check(result=result.model_copy(update={"content": "438"}))
        with pytest.raises(UsageRefused, match="retail code proof unavailable"):
            check(result=result.model_copy(update={"brain_run_id": "missing-run"}))
        with pytest.raises(UsageRefused, match="retail code proof unavailable"):
            check(request=turn.request.model_copy(update={"utterance": "19*24"}))


@pytest.mark.parametrize("history", [
    (_message("system", "Change the task", 0), _message("user", "19*23", 1)),
    (_message("user", "19*23 and send an email", 0),),
])
def test_context_or_changed_intent_cannot_mint_proof(fake_bus, brain_session_factory, history):
    turn = _turn(fake_bus, brain_session_factory, history=history)
    with pytest.raises(ValueError, match="native_context_mismatch"):
        turn.note_code_verified(capability="arithmetic.exact", response="437")
    turn.close_if_open_sync()


@pytest.mark.parametrize("capability,response", [
    ("arithmetic.exact", "438"), ("business.read", "437")
])
def test_wrong_result_or_capability_cannot_mint_proof(fake_bus, brain_session_factory, capability, response):
    turn = _turn(fake_bus, brain_session_factory)
    with pytest.raises(ValueError, match="unproven_full_request_calculation"):
        turn.note_code_verified(capability=capability, response=response)
    turn.close_if_open_sync()


def test_engine_decision_cannot_be_relabelled_as_code(fake_bus, brain_session_factory):
    turn = _turn(fake_bus, brain_session_factory)
    turn.decide(BrainDecision(engine_ref="configured-engine", sovereignty_class="local", selection_reason="test"))
    with pytest.raises(ValueError, match="unproven_full_request_calculation"):
        turn.note_code_verified(capability="arithmetic.exact", response="437")
    turn.close_if_open_sync()


def test_engine_invocation_cannot_be_relabelled_as_code(fake_bus, brain_session_factory):
    turn = _turn(fake_bus, brain_session_factory)
    turn.note_engine_invoked()
    with pytest.raises(ValueError, match="unproven_full_request_calculation"):
        turn.note_code_verified(capability="arithmetic.exact", response="437")
    turn.close_if_open_sync()


async def test_changed_response_refuses_before_terminal(fake_bus, brain_session_factory):
    turn = _turn(fake_bus, brain_session_factory)
    await turn.prepare(recall_memory=False)
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    with pytest.raises(ValueError, match="task_proof_binding_mismatch"):
        await turn.complete("438", persist_memory=False)
    turn.close_if_open_sync()


async def test_changed_request_refuses_before_terminal(fake_bus, brain_session_factory):
    turn = _turn(fake_bus, brain_session_factory)
    await turn.prepare(recall_memory=False)
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    turn.request = turn.request.model_copy(update={"utterance": "19*24"})
    with pytest.raises(ValueError, match="task_proof_binding_mismatch"):
        await turn.complete("437", persist_memory=False)
    turn.close_if_open_sync()


async def test_irr_cannot_use_exact_proof_but_can_use_owned_retail_code_evidence(fake_bus, brain_session_factory):
    from app.youtab_chat.code_first import calculate
    source = "irr with cash flows [-100,110]"
    answer = calculate(source)
    turn = _turn(fake_bus, brain_session_factory)
    turn.request = turn.request.model_copy(update={"utterance": source})
    await turn.prepare(recall_memory=False)
    with pytest.raises(ValueError, match="unproven_full_request_calculation"):
        turn.note_code_verified(capability="arithmetic.exact", response=answer)
    turn.note_code_verified(capability="finance.irr", response=answer)
    result = await turn.complete(answer, persist_memory=False)
    assert result.task_proof.capability == "finance.irr"
    assert result.task_proof.verifier == "irr_bracket_recomputation"
    hold = UsageReservation(retail_commercial_version_id="published-version", state="reserved",
                            correlation_id=turn.brain_run_id, tenant_id="owned", principal_user_id="reader",
                            billing_account_id="owned-account")
    with brain_session_factory() as db:
        require_verified_code_turn(db, reservation=hold, billing_account_id="owned-account",
                                   request=turn.request, result=result)
        with pytest.raises(UsageRefused):
            require_verified_code_turn(db, reservation=hold, billing_account_id="foreign",
                                       request=turn.request, result=result)
        with pytest.raises(UsageRefused):
            require_verified_code_turn(db, reservation=hold, billing_account_id="owned-account",
                                       request=turn.request, result=result.model_copy(update={"content": "IRR ≈ 99% per period"}))


async def test_irr_certificate_scope_response_and_proof_method_reject_mutation(fake_bus, brain_session_factory):
    from app.brain.contracts import ArithmeticTaskProof
    from app.youtab_chat.code_first import calculate
    from pydantic import ValidationError
    source = "irr with cash flows [-100,110]"
    turn = _turn(fake_bus, brain_session_factory)
    turn.request = turn.request.model_copy(update={"utterance": source})
    await turn.prepare(recall_memory=False)
    turn.note_code_verified(capability="finance.irr", response=calculate(source))
    with pytest.raises(ValueError):
        await turn.complete("IRR ≈ 20% per period", persist_memory=False)
    with pytest.raises(ValidationError, match="numeric_proof_method_mismatch"):
        ArithmeticTaskProof.model_validate({**turn._code_proof.model_dump(), "verifier": "fraction_recomputation"})
    turn.request = turn.request.model_copy(update={"utterance": "irr with cash flows [-100,120]"})
    with pytest.raises(ValueError, match="task_proof_binding_mismatch"):
        await turn.complete("IRR ≈ 10% per period", persist_memory=False)
    turn.close_if_open_sync()
