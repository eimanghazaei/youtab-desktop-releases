"""A customer read cannot earn credit without its original and sealed archive."""

from hashlib import sha256
from types import SimpleNamespace as Row
from unittest.mock import Mock

import pytest
from app.brain.contracts import BusinessReadTaskProof
from app.brain.ledger_hashchain import event_hash, genesis_root
from app.usage.contracts import UsageRefused
from app.usage.retail_code_evidence import require_verified_code_turn


def _evidence():
    original = "Read order AC-104"
    answer = '{"rows":[{"id":"AC-104","total":"1000.00"}]}'
    digest = lambda value: sha256(value.encode()).hexdigest()
    proof = BusinessReadTaskProof(
        brain_run_id="run-1", tenant_id="tenant-1", user_id="user-1",
        thread_id="thread-1", customer_key_id="key-1", workspace_id="work-1",
        source_id="primary", source_version="v1", readback_source_id="oracle",
        readback_source_version="v1", operation_id="orders.read", entity_id="AC-104",
        request_sha256=digest(original), response_sha256=digest(answer),
        primary_receipt_sha256="a" * 64, readback_receipt_sha256="b" * 64,
    )
    details = [
        {"request_sha256": proof.request_sha256, "single_text_context": True},
        {"source_id": proof.source_id, "source_version": proof.source_version,
         "primary_receipt_sha256": proof.primary_receipt_sha256,
         "readback_receipt_sha256": proof.readback_receipt_sha256,
         "response_sha256": proof.response_sha256},
        {"outcome": "completed", "task_proof": proof.model_dump(),
         "response_sha256": proof.response_sha256},
    ]
    rows = []
    previous = genesis_root("run-1")
    for index, (step, detail) in enumerate(zip(
        ("run_opened", "business_read_verified", "run_closed"), details,
    )):
        hashed = event_hash(brain_run_id="run-1", step_index=index, step=step,
                            detail=detail, prev_hash=previous)
        rows.append(Row(step_index=index, step=step, detail=detail,
                        event_hash=hashed, prev_hash=previous, hash_version=1))
        previous = hashed
    messages = [
        Row(sequence=0, role="user", content=original, model_name=None),
        Row(sequence=1, role="assistant", content=answer, model_name="business.read"),
    ]
    run = Row(brain_run_id="run-1", request_id="request-1", tenant_id="tenant-1",
              user_id="user-1", session_id=None, thread_id="thread-1",
              surface="inference", outcome="completed", finished_at=object(),
              engine_ref=None)
    reservation = Row(retail_commercial_version_id="tariff-1", billing_account_id="tenant-1",
                      state="reserved", correlation_id="run-1", principal_user_id="user-1",
                      tenant_id="tenant-1")
    request = Row(request_id="request-1", principal=Row(tenant_id="tenant-1",
                  user_id="user-1", session_id=None, customer_key_id="key-1",
                  surface="inference"), thread_id="thread-1", utterance=original,
                  native_history=(), has_attachments=False)
    result = Row(brain_run_id="run-1", task_proof=proof, content=answer,
                 decision=None, memory_written=False)
    db = Mock()
    db.get.return_value = run
    db.scalars.side_effect = [rows, messages]
    return db, reservation, request, result, rows, messages


def _verify(evidence):
    db, reservation, request, result, _, _ = evidence
    require_verified_code_turn(db, reservation=reservation,
                               billing_account_id="tenant-1", request=request, result=result)


def test_sealed_customer_read_and_original_archive_can_settle():
    _verify(_evidence())


@pytest.mark.parametrize("damage", (
    lambda e: setattr(e[2].principal, "customer_key_id", "foreign-key"),
    lambda e: setattr(e[3], "content", "changed answer"),
    lambda e: setattr(e[4][1], "detail", {"response_sha256": "0" * 64}),
    lambda e: setattr(e[5][0], "content", "different request"),
    lambda e: setattr(e[5][1], "model_name", "unverified"),
    lambda e: setattr(e[1], "correlation_id", "other-run"),
))
def test_foreign_or_unsealed_read_cannot_settle(damage):
    evidence = _evidence()
    damage(evidence)
    with pytest.raises(UsageRefused, match="retail code proof unavailable"):
        _verify(evidence)
