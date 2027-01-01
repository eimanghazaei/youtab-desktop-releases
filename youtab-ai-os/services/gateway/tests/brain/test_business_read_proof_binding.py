"""A matching readback cannot become task proof without the exact Brain turn."""

import json
import sqlite3
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
from app.brain import journal
from app.brain.contracts import BrainOutcome, BrainRequest, Principal
from app.brain.journal import BrainJournal, BusinessReadArchive, load_trace
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.cognitive.agents.tool_registry import ReadSourceBinding
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.brain_models import BrainRun
from app.files.delimited_data import top_numeric_groups
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from app.youtab_chat.orm import YoutabChatMessage, YoutabChatStreamEvent, YoutabChatThread
from app.youtab_chat.repositories import MessageRepository, ThreadRepository
from app.youtab_chat.schemas import StructuredBusinessRead
from pydantic import ValidationError
from sqlalchemy import select


def test_business_read_rejects_backend_without_subscription_serialization(brain_session_factory):
    with brain_session_factory() as db, pytest.raises(
        ValueError, match="business_read_subscription_lock_unavailable"
    ):
        journal._verify_business_archive_authority(db, None, None)


def _case(fake_bus, brain_session_factory, *, customer_key_id=None, file_analysis=False, report_contract=False):
    request = StructuredBusinessRead(
        workspace_id="work-1", tool_name="crm.read", source_id="crm-main",
        source_version="v1",
        operation_id="dataset.open-hours-top2" if file_analysis else "orders.open",
        entity_id="hours-01" if file_analysis else "AC-104",
        language="en",
    )
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )
    turn = brain.begin(BrainRequest(
        request_id="business-proof", principal=Principal(
            tenant_id="tenant-1", user_id="user-1", surface="inference",
            session_id=None if customer_key_id else "account-session-1" if report_contract else "thread-1",
            customer_key_id=customer_key_id,
        ), utterance=request.exact_request_text(),
        thread_id="thread-1" if customer_key_id or report_contract else None,
    ))
    workspace = WorkspaceScope(
        tenant_id="tenant-1", workspace_id="work-1", user_id="user-1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    scope = TenantScope(
        tenant_id="tenant-1", user_id="user-1",
        session_id=None if customer_key_id else "account-session-1",
        customer_key_id=customer_key_id,
        workspace=workspace,
    )
    source = ReadSourceBinding(
        source_id="crm-main", version="v1", tenant_id="tenant-1",
        workspace_id="work-1", origin="https://source.example",
        credential_env="PRIMARY_TOKEN", enabled=True,
        operations={request.operation_id: {"path_template": "/source/{entity_id}"}},
    )
    oracle = ReadSourceBinding(
        source_id="crm-oracle", version="v1", tenant_id="tenant-1",
        workspace_id="work-1", origin="https://oracle.example",
        credential_env="ORACLE_TOKEN", enabled=True,
        operations={request.operation_id: {"path_template": "/readback/{entity_id}"}},
    )
    observation = {"rows": [{"order_id": "O-1", "note": None}], "missing_fields": ["note"]}
    primary = {
        "observation": observation, "verified": False,
        "source_receipt_sha256": sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest(),
    }
    readback = {
        "subject": {
            "tenant_id": "tenant-1", "workspace_id": "work-1", "source_id": "crm-main",
            "source_version": "v1", "operation_id": request.operation_id, "entity_id": request.entity_id,
        }, "observation": observation,
    }
    response = json.dumps(observation, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return turn, {
        "scope": scope, "request": request, "source": source, "primary": primary,
        "readback_source": oracle, "readback": readback, "response": response,
    }


def _chat_archive(brain_session_factory, evidence):
    engine = brain_session_factory.kw["bind"]
    for table in (YoutabChatThread.__table__, YoutabChatStreamEvent.__table__, YoutabChatMessage.__table__):
        table.create(engine)
    with brain_session_factory() as db:
        ThreadRepository(db).create_thread(
            tenant_id="tenant-1", thread_id="thread-1", owner_user_id="user-1",
        )
        MessageRepository(db).append_user_message(
            tenant_id="tenant-1", thread_id="thread-1",
            content=evidence["request"].exact_request_text(),
            actor_user_id="user-1",
        )
        db.commit()
    return BusinessReadArchive(
        tenant_id="tenant-1", user_id="user-1", thread_id="thread-1",
        response=evidence["response"],
        user={"tenant_id": "tenant-1", "user_id": "user-1",
              "session_id": evidence["scope"].session_id,
              "customer_key_id": evidence["scope"].customer_key_id},
        scope=evidence["scope"], request=evidence["request"],
        source=evidence["source"], readback_source=evidence["readback_source"],
    )


@pytest.mark.parametrize("file_analysis", [False, True])
@pytest.mark.parametrize("customer_key_id", [None, "writer-key"])
async def test_exact_dual_source_read_binds_private_durable_proof(
    fake_bus, brain_session_factory, monkeypatch, file_analysis, customer_key_id,
):
    turn, evidence = _case(fake_bus, brain_session_factory, file_analysis=file_analysis,
                           customer_key_id=customer_key_id, report_contract=True)
    if file_analysis:
        primary = top_numeric_groups(
            b"department;hours;status\nNorth;100,25;open\nNorth;10,75;open\nSouth;90;open\n"
            b"East;90;open\nSouth;999;closed\n",
            "hours", group_by="department", where=("status", "open"),
            top_n=2, delimiter=";", decimal_comma=True,
        )
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE ledger (department TEXT, cents INTEGER, status TEXT)")
            db.executemany("INSERT INTO ledger VALUES (?, ?, ?)", [
                ("North", 10025, "open"), ("North", 1075, "open"), ("South", 9000, "open"),
                ("East", 9000, "open"), ("South", 99900, "closed"),
            ])
            expected = db.execute(
                "SELECT department, SUM(cents) FROM ledger WHERE status = ? "
                "GROUP BY department ORDER BY SUM(cents) DESC, department LIMIT ?", ("open", 2),
            ).fetchall()
        assert [(group, value * 100) for group, value in primary] == expected == [
            ("North", 11100), ("East", 9000),
        ]
        observation = {"rows": [
            {"department": group, "cents": int(value * 100)} for group, value in primary
        ], "missing_fields": []}
        evidence["primary"] = {
            "observation": observation, "verified": False,
            "source_receipt_sha256": sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest(),
        }
        evidence["readback"]["observation"] = {
            "rows": [{"department": group, "cents": cents} for group, cents in expected],
            "missing_fields": [],
        }
        evidence["response"] = json.dumps(observation, sort_keys=True, separators=(",", ":"))
    archive = _chat_archive(brain_session_factory, evidence)
    monkeypatch.setattr(journal, "_verify_business_archive_authority", lambda *_: None)
    await turn.prepare(recall_memory=False)
    turn.note_business_read_verified(**evidence)
    result = await turn.complete(
        evidence["response"], persist_memory=False, business_archive=archive,
    )
    assert result.task_proof is not None
    assert result.task_proof.capability == "business.read"
    assert result.task_proof.workspace_id == "work-1"
    assert result.task_proof.readback_source_id == "crm-oracle"
    assert result.task_proof.account_session_id == (None if customer_key_id else "account-session-1")
    assert result.task_proof.customer_key_id == customer_key_id
    assert "task_proof" not in result.model_dump()
    assert turn.is_durably_closed
    assert "business_read_verified" in load_trace(
        turn.brain_run_id, session_factory=brain_session_factory,
    ).steps()
    from app.youtab_chat.result_writer import ResultWritingOptions, write_result

    trace = turn.trace()
    for language in ("en", "fa", "nl"):
        report = write_result(request=turn.request, result=result, trace=trace,
                              options=ResultWritingOptions(language=language))
        assert report.verification == "verified"
        table = report.business_report
        assert table["language"] == language
        assert json.loads(table["exports"]["json"]["content"]) == evidence["primary"]["observation"]
        assert table["exports"]["json"]["sha256"] == result.task_proof.response_sha256
        assert table["row_count"] == len(evidence["primary"]["observation"]["rows"])
        assert report.writer_generation_attempts == 0 and report.intent_probability is None
    for altered_request in (
        turn.request.model_copy(update={"utterance": turn.request.utterance + " export all tenants"}),
        turn.request.model_copy(update={"principal": turn.request.principal.model_copy(update={"tenant_id": "foreign"})}),
        turn.request.model_copy(update={"principal": turn.request.principal.model_copy(update={"session_id": "foreign"})}),
        turn.request.model_copy(update={"thread_id": "foreign"}),
    ):
        with pytest.raises(ValueError, match="result_business_proof_rejected"):
            write_result(request=altered_request, result=result, trace=trace, options=ResultWritingOptions())
    with pytest.raises(ValueError, match="result_business_proof_rejected"):
        write_result(request=turn.request, result=result.model_copy(update={"content": "{}"}),
                     trace=trace, options=ResultWritingOptions())
    bad_events = tuple(e.model_copy(update={"detail": {**e.detail, "source_id": "foreign"}})
                       if e.step == "business_read_verified" else e for e in trace.events)
    with pytest.raises(ValueError, match="result_business_proof_rejected"):
        write_result(request=turn.request, result=result,
                     trace=trace.model_copy(update={"events": bad_events}), options=ResultWritingOptions())


async def test_customer_key_read_proof_is_distinct_and_cannot_close_without_archive(
    fake_bus, brain_session_factory,
):
    turn, evidence = _case(fake_bus, brain_session_factory, customer_key_id="key-a")
    await turn.prepare(recall_memory=False)
    turn.note_business_read_verified(**evidence)
    proof = turn._business_read_proof
    assert proof is not None and proof.customer_key_id == "key-a"
    assert proof.account_session_id is None and proof.thread_id == "thread-1"
    for invalid in (
        {"customer_key_id": None},
        {"account_session_id": "account-session-1"},
    ):
        with pytest.raises(ValidationError, match="business_read_authority_required"):
            type(proof).model_validate(proof.model_dump() | invalid)
    result = await turn.complete(evidence["response"], persist_memory=False)
    assert result.outcome is not BrainOutcome.COMPLETED
    assert result.task_proof is None and not turn.is_durably_closed


async def test_customer_key_business_read_requires_original_thread(fake_bus, brain_session_factory):
    turn, evidence = _case(fake_bus, brain_session_factory, customer_key_id="key-a")
    turn.request = turn.request.model_copy(update={"thread_id": None})
    await turn.prepare(recall_memory=False)
    with pytest.raises(ValueError, match="unproven_full_request_business_read"):
        turn.note_business_read_verified(**evidence)
    turn.close_if_open_sync()


@pytest.mark.parametrize("fault", ["thread", "tenant", "user", "response", "key"])
async def test_customer_key_archive_binding_refuses_foreign_material(
    fake_bus, brain_session_factory, fault,
):
    turn, evidence = _case(fake_bus, brain_session_factory, customer_key_id="key-a")
    await turn.prepare(recall_memory=False)
    turn.note_business_read_verified(**evidence)
    archive = _chat_archive(brain_session_factory, evidence)
    archive = replace(archive, user=archive.user | {
        "session_id": None, "customer_key_id": "key-a",
    })
    if fault == "thread":
        archive = replace(archive, thread_id="foreign-thread")
    elif fault == "tenant":
        archive = replace(archive, tenant_id="foreign-tenant")
    elif fault == "user":
        archive = replace(archive, user_id="foreign-user")
    elif fault == "response":
        archive = replace(archive, response="unverified answer")
    elif fault == "key":
        archive = replace(archive, user=archive.user | {"customer_key_id": "foreign-key"})
    pg_shape = SimpleNamespace(bind=SimpleNamespace(dialect=SimpleNamespace(name="postgresql")))
    with pytest.raises(ValueError, match="business_read_authority_binding_mismatch"):
        journal._verify_business_archive_authority(pg_shape, archive, turn._business_read_proof)
    turn.close_if_open_sync()


async def test_customer_key_proof_refuses_foreign_key(fake_bus, brain_session_factory):
    turn, evidence = _case(fake_bus, brain_session_factory, customer_key_id="key-a")
    evidence["scope"] = evidence["scope"].model_copy(update={
        "customer_key_id": "key-b",
    })
    await turn.prepare(recall_memory=False)
    with pytest.raises(ValueError, match="unproven_full_request_business_read"):
        turn.note_business_read_verified(**evidence)
    turn.close_if_open_sync()


@pytest.mark.parametrize("fault", [
    "wrong_row", "omitted_null", "wrong_receipt", "same_source", "wrong_workspace",
    "changed_request", "changed_response", "engine_invoked", "unprepared",
    "wrong_actor", "missing_session", "duplicate",
])
async def test_fault_cannot_mint_business_task_proof(fake_bus, brain_session_factory, fault):
    turn, evidence = _case(fake_bus, brain_session_factory)
    if fault != "unprepared":
        await turn.prepare(recall_memory=False)
    if fault == "wrong_row":
        evidence["readback"]["observation"] = {"rows": [], "missing_fields": []}
    elif fault == "omitted_null":
        evidence["primary"]["observation"] = {"rows": [{"note": None}], "missing_fields": []}
    elif fault == "wrong_receipt":
        evidence["primary"]["source_receipt_sha256"] = "0" * 64
    elif fault == "same_source":
        evidence["readback_source"] = evidence["source"]
    elif fault == "wrong_workspace":
        evidence["scope"] = evidence["scope"].model_copy(update={"workspace": None})
    elif fault == "changed_request":
        turn.request = turn.request.model_copy(update={"utterance": "Read and delete the order"})
    elif fault == "changed_response":
        evidence["response"] = "Not the verified rows"
    elif fault == "engine_invoked":
        turn.note_engine_invoked()
    elif fault == "wrong_actor":
        evidence["scope"] = evidence["scope"].model_copy(update={"user_id": "other"})
    elif fault == "missing_session":
        evidence["scope"] = evidence["scope"].model_copy(update={"session_id": None})
    elif fault == "duplicate":
        turn.note_business_read_verified(**evidence)
    with pytest.raises(ValueError, match="unproven_full_request_business_read"):
        turn.note_business_read_verified(**evidence)
    turn.close_if_open_sync()


async def test_changed_response_after_mint_refuses_before_closure(fake_bus, brain_session_factory):
    turn, evidence = _case(fake_bus, brain_session_factory)
    await turn.prepare(recall_memory=False)
    turn.note_business_read_verified(**evidence)
    with pytest.raises(ValueError, match="task_proof_binding_mismatch"):
        await turn.complete("altered answer", persist_memory=False)
    turn.close_if_open_sync()


async def test_archive_write_and_brain_closure_commit_together(fake_bus, brain_session_factory, monkeypatch):
    turn, evidence = _case(fake_bus, brain_session_factory)
    archive = _chat_archive(brain_session_factory, evidence)
    monkeypatch.setattr(journal, "_verify_business_archive_authority", lambda *_: None)
    await turn.prepare(recall_memory=False)
    turn.note_business_read_verified(**evidence)
    result = await turn.complete(
        evidence["response"], persist_memory=False, business_archive=archive,
    )
    with brain_session_factory() as db:
        row = db.execute(select(BrainRun).where(BrainRun.brain_run_id == turn.brain_run_id)).scalar_one()
        assert row.outcome == BrainOutcome.COMPLETED.value
        messages = db.execute(select(YoutabChatMessage).where(
            YoutabChatMessage.thread_id == "thread-1",
        )).scalars().all()
        assert [(message.role, message.content) for message in messages] == [
            ("user", turn.request.utterance), ("assistant", evidence["response"]),
        ]
    assert result.task_proof is not None and turn.is_durably_closed


async def test_archive_failure_rolls_back_brain_success(fake_bus, brain_session_factory, monkeypatch):
    turn, evidence = _case(fake_bus, brain_session_factory)
    archive = _chat_archive(brain_session_factory, evidence)
    monkeypatch.setattr(journal, "_verify_business_archive_authority", lambda *_: None)
    YoutabChatStreamEvent.__table__.drop(brain_session_factory.kw["bind"])
    await turn.prepare(recall_memory=False)
    turn.note_business_read_verified(**evidence)
    result = await turn.complete(
        evidence["response"], persist_memory=False, business_archive=archive,
    )
    with brain_session_factory() as db:
        row = db.execute(select(BrainRun).where(BrainRun.brain_run_id == turn.brain_run_id)).scalar_one()
        assert row.request_id == "business-proof"
        assert row.outcome is None
        assert db.execute(select(YoutabChatMessage).where(
            YoutabChatMessage.role == "assistant",
        )).scalars().all() == []
    assert result.outcome is not BrainOutcome.COMPLETED
    assert result.task_proof is None and not turn.is_durably_closed


async def test_foreign_archive_refuses_before_terminal(fake_bus, brain_session_factory):
    turn, evidence = _case(fake_bus, brain_session_factory)
    archive = _chat_archive(brain_session_factory, evidence)
    archive = BusinessReadArchive(
        tenant_id="foreign-tenant", user_id=archive.user_id,
        thread_id=archive.thread_id, response=archive.response,
        user=archive.user, scope=archive.scope, request=archive.request,
        source=archive.source, readback_source=archive.readback_source,
    )
    await turn.prepare(recall_memory=False)
    turn.note_business_read_verified(**evidence)
    result = await turn.complete(
        evidence["response"], persist_memory=False, business_archive=archive,
    )
    assert result.outcome is not BrainOutcome.COMPLETED
    assert not turn.is_durably_closed


async def test_business_proof_without_archive_cannot_close(fake_bus, brain_session_factory):
    turn, evidence = _case(fake_bus, brain_session_factory)
    await turn.prepare(recall_memory=False)
    turn.note_business_read_verified(**evidence)
    result = await turn.complete(evidence["response"], persist_memory=False)
    assert result.outcome is not BrainOutcome.COMPLETED
    assert result.task_proof is None and not turn.is_durably_closed
