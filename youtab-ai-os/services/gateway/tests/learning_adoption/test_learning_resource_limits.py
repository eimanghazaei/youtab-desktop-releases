"""Resource-consumption boundaries for public Learning authority requests."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from app.learning_authority.contracts import (
    MAX_LEARNING_EVIDENCE_REFS,
    MAX_LEARNING_OBJECT_BYTES,
    MAX_LEARNING_OBJECT_FIELDS,
    MAX_LEARNING_STAGE_SOURCE_LIMIT,
    MAX_PUBLIC_LEARNING_REQUEST_BYTES,
    CandidateRegistration,
    EvaluationDecision,
    LearningContinuation,
    LearningContinuationRequest,
    semantic_digest,
)
from app.learning_authority.resource_security import LearningRequestBodyLimitMiddleware
from app.learning_authority.routes import _contribution_batch_digest, _plan_contribution_batch
from app.learning_authority.schemas import (
    MAX_LEARNING_CONTRIBUTIONS_PER_BATCH,
    CandidateIntakeBody,
    ContributionBody,
)
from app.learning_authority.service import LearningAuthorityError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from .conftest import DIGEST_A, DIGEST_B, registration


async def _exercise_body_middleware(
    chunks: list[bytes],
    *,
    max_bytes: int,
    content_length: str | None = None,
    path: str = "/v1/superadmin/learning-adoption/candidates",
    max_body_fragments: int = 1024,
) -> tuple[list[dict], list[bytes], list[bool]]:
    delivered: list[bytes] = []
    sent: list[dict] = []
    called: list[bool] = []
    pending = list(chunks)

    async def receive() -> dict:
        body = pending.pop(0)
        return {"type": "http.request", "body": body, "more_body": bool(pending)}

    async def send(message: dict) -> None:
        sent.append(message)

    async def app(_scope: dict, replay_receive, app_send) -> None:
        called.append(True)
        while True:
            message = await replay_receive()
            delivered.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        await app_send({"type": "http.response.start", "status": 204, "headers": []})
        await app_send({"type": "http.response.body", "body": b""})

    headers = [] if content_length is None else [(b"content-length", content_length.encode())]
    middleware = LearningRequestBodyLimitMiddleware(
        app, max_bytes=max_bytes, max_body_fragments=max_body_fragments
    )
    await middleware(
        {"type": "http", "method": "POST", "path": path, "headers": headers},
        receive,
        send,
    )
    return sent, delivered, called


def _continuation_payload(*, count: int = 1, stage: int = 1) -> dict:
    return {
        "continuation_id": "continuation-resource-test",
        "tenant_id": "tenant-resource-test",
        "user_id": "user-resource-test",
        "idempotency_key": "resource-test-idempotency",
        "authority_epoch": 1,
        "source_refs": [f"evidence://resource/{index}" for index in range(count)],
        "stage_source_limit": stage,
    }


def _contribution(index: int, *, contribution_id: str | None = None) -> ContributionBody:
    return ContributionBody(
        contribution_id=contribution_id or f"contribution-{index}",
        source_kind="verified_run",
        source_ref=f"evidence://resource/{index}",
        source_digest=f"{index:064x}",
        epistemic_class="tool_result",
        rights_basis="owner_consent",
        consent_ref=f"consent://resource/{index}",
        authority_ref=f"authority://resource/{index}",
        effective_at=datetime(2026, 9, 9, tzinfo=UTC),
    )


def _durable_contribution(
    candidate: CandidateRegistration,
    contribution: ContributionBody,
    sequence: int,
    *,
    batch_offset: int,
    batch_length: int,
    batch_digest: str,
):
    payload = contribution.model_dump(mode="json")
    return SimpleNamespace(
        tenant_id=candidate.tenant_id,
        candidate_id=candidate.candidate_id,
        **payload,
        contribution_digest=semantic_digest({"candidate_id": candidate.candidate_id, **payload}),
        contribution_sequence=sequence,
        contribution_batch_offset=batch_offset,
        contribution_batch_length=batch_length,
        contribution_batch_digest=batch_digest,
    )


def _plan(body: CandidateIntakeBody, durable: list[SimpleNamespace]):
    offset = body.contribution_batch_offset
    end = offset + len(body.contributions)
    return _plan_contribution_batch(
        body,
        durable_count=len(durable),
        existing_by_id={str(row.contribution_id): row for row in durable},
        durable_slice=[row for row in durable if offset <= row.contribution_sequence < end],
    )


def test_declared_oversize_refuses_before_body_or_application_work() -> None:
    sent, delivered, called = asyncio.run(
        _exercise_body_middleware([b"never-read"], max_bytes=8, content_length="9")
    )

    assert sent[0]["status"] == 413
    assert delivered == []
    assert called == []
    assert json.loads(sent[1]["body"])["detail"] == "learning_request_body_too_large"


def test_chunked_like_oversize_refuses_before_json_parsing() -> None:
    sent, delivered, called = asyncio.run(
        _exercise_body_middleware([b"1234", b"56789"], max_bytes=8)
    )

    assert sent[0]["status"] == 413
    assert delivered == []
    assert called == []


def test_excessive_fragment_metadata_is_bounded_before_json_parsing() -> None:
    sent, delivered, called = asyncio.run(
        _exercise_body_middleware([b"x", b"y", b"z"], max_bytes=64, max_body_fragments=2)
    )

    assert sent[0]["status"] == 413
    assert delivered == []
    assert called == []
    assert json.loads(sent[1]["body"])["detail"] == "learning_request_body_too_fragmented"


@pytest.mark.parametrize("content_length", ["invalid", "-1"])
def test_invalid_content_length_fails_closed_with_422(content_length: str) -> None:
    sent, _delivered, called = asyncio.run(
        _exercise_body_middleware([b"{}"], max_bytes=8, content_length=content_length)
    )

    assert sent[0]["status"] == 422
    assert called == []
    assert json.loads(sent[1]["body"])["detail"] == "learning_content_length_invalid"


def test_admitted_chunked_body_is_replayed_byte_for_byte() -> None:
    chunks = [b'{"candidate":', b"{}}"]
    sent, delivered, called = asyncio.run(_exercise_body_middleware(chunks, max_bytes=64))

    assert sent[0]["status"] == 204
    assert delivered == chunks
    assert called == [True]


def test_non_learning_request_is_not_intercepted() -> None:
    sent, delivered, called = asyncio.run(
        _exercise_body_middleware([b"123456789"], max_bytes=8, path="/v1/memory/remember")
    )

    assert sent[0]["status"] == 204
    assert delivered == [b"123456789"]
    assert called == [True]


def test_contract_overflow_becomes_http_422() -> None:
    app = FastAPI()

    @app.post("/v1/superadmin/learning-adoption/continuation")
    async def accept(body: LearningContinuationRequest) -> dict[str, int]:
        return {"sources": len(body.source_refs)}

    app.add_middleware(LearningRequestBodyLimitMiddleware)
    client = TestClient(app)
    response = client.post(
        "/v1/superadmin/learning-adoption/continuation",
        json=_continuation_payload(stage=MAX_LEARNING_STAGE_SOURCE_LIMIT + 1),
    )

    assert response.status_code == 422


def test_real_gateway_wires_limit_and_rejects_before_auth_or_json() -> None:
    from app.main import app

    assert any(item.cls is LearningRequestBodyLimitMiddleware for item in app.user_middleware)
    response = TestClient(app).post(
        "/v1/superadmin/learning-adoption/candidates",
        content=b"x" * (MAX_PUBLIC_LEARNING_REQUEST_BYTES + 1),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "learning_request_body_too_large"


def test_source_horizon_has_no_cardinality_ceiling_but_stage_is_bounded() -> None:
    LearningContinuationRequest.model_validate(
        _continuation_payload(count=257, stage=MAX_LEARNING_STAGE_SOURCE_LIMIT)
    )
    horizon = LearningContinuationRequest.model_validate(_continuation_payload(count=4_353))
    assert len(horizon.source_refs) == 4_353
    with pytest.raises(ValidationError):
        LearningContinuationRequest.model_validate(
            _continuation_payload(stage=MAX_LEARNING_STAGE_SOURCE_LIMIT + 1)
        )


def test_one_durable_continuation_preserves_257_sources_without_loss() -> None:
    request = LearningContinuationRequest.model_validate(_continuation_payload(count=257))
    snapshot = LearningContinuation(
        cursor="start",
        remaining_source_refs=request.source_refs,
        accumulated_evidence_refs=(),
    )
    first = snapshot.advance(
        processed_source_refs=request.source_refs[:256],
        evidence_refs=tuple(f"evidence://result/{index}" for index in range(256)),
    )
    final = first.advance(
        processed_source_refs=request.source_refs[256:],
        evidence_refs=("evidence://result/256",),
    )

    assert final.remaining_source_refs == ()
    assert final.accumulated_evidence_refs == tuple(
        f"evidence://result/{index}" for index in range(257)
    )


def test_one_durable_continuation_preserves_more_than_4096_sources() -> None:
    request = LearningContinuationRequest.model_validate(_continuation_payload(count=4_353))
    snapshot = LearningContinuation(
        cursor="start",
        remaining_source_refs=request.source_refs,
        accumulated_evidence_refs=(),
    )
    processed: list[str] = []
    while snapshot.remaining_source_refs:
        stage = snapshot.remaining_source_refs[:MAX_LEARNING_STAGE_SOURCE_LIMIT]
        start = len(processed)
        evidence = tuple(f"evidence://result/{index}" for index in range(start, start + len(stage)))
        snapshot = snapshot.advance(processed_source_refs=stage, evidence_refs=evidence)
        processed.extend(stage)

    assert tuple(processed) == request.source_refs
    assert len(snapshot.accumulated_evidence_refs) == 4_353


def test_candidate_contributions_reject_oversize_with_retryable_batch_contract() -> None:
    with pytest.raises(ValidationError, match="retry_with_same_candidate_and_offset"):
        CandidateIntakeBody(
            candidate=registration(),
            contributions=tuple(
                _contribution(index) for index in range(MAX_LEARNING_CONTRIBUTIONS_PER_BATCH + 1)
            ),
        )


def test_candidate_contribution_batches_preserve_all_257_and_exact_retry() -> None:
    candidate = registration()
    contributions = tuple(_contribution(index) for index in range(257))
    first = CandidateIntakeBody(
        candidate=candidate,
        contributions=contributions[:MAX_LEARNING_CONTRIBUTIONS_PER_BATCH],
        contribution_batch_offset=0,
    )
    pending, next_offset = _plan(first, [])
    assert pending == first.contributions
    assert next_offset == 256

    first_digest = _contribution_batch_digest(first)
    durable = [
        _durable_contribution(
            candidate,
            item,
            index,
            batch_offset=0,
            batch_length=len(first.contributions),
            batch_digest=first_digest,
        )
        for index, item in enumerate(pending)
    ]
    second = CandidateIntakeBody(
        candidate=candidate,
        contributions=contributions[256:],
        contribution_batch_offset=next_offset,
    )
    pending, final_offset = _plan(second, durable)
    assert pending == contributions[256:]
    assert final_offset == 257

    durable.extend(
        _durable_contribution(
            candidate,
            item,
            index,
            batch_offset=second.contribution_batch_offset,
            batch_length=len(second.contributions),
            batch_digest=_contribution_batch_digest(second),
        )
        for index, item in enumerate(pending, start=256)
    )
    replay_pending, replay_offset = _plan(second, durable)
    assert replay_pending == ()
    assert replay_offset == 257
    assert {row.contribution_id for row in durable} == {
        item.contribution_id for item in contributions
    }


@pytest.mark.parametrize(
    ("offset", "indexes", "error"),
    (
        (0, (0,), "contribution_batch_idempotency_mismatch"),
        (0, (1,), "contribution_batch_idempotency_mismatch"),
        (0, (1, 0), "contribution_batch_idempotency_mismatch"),
        (1, (1, 2), "contribution_batch_offset_stale_retryable"),
        (0, (0, 2), "contribution_batch_idempotency_mismatch"),
    ),
)
def test_candidate_batch_rejects_subset_reordered_stale_and_mixed_retries(
    offset: int, indexes: tuple[int, ...], error: str
) -> None:
    candidate = registration()
    contributions = (
        _contribution(0, contribution_id="zeta"),
        _contribution(1, contribution_id="alpha"),
        _contribution(2, contribution_id="middle"),
    )
    original = CandidateIntakeBody(
        candidate=candidate,
        contributions=contributions[:2],
        contribution_batch_offset=0,
    )
    durable = [
        _durable_contribution(
            candidate,
            item,
            index,
            batch_offset=0,
            batch_length=2,
            batch_digest=_contribution_batch_digest(original),
        )
        for index, item in enumerate(contributions[:2])
    ]
    body = CandidateIntakeBody(
        candidate=candidate,
        contributions=tuple(contributions[index] for index in indexes),
        contribution_batch_offset=offset,
    )

    with pytest.raises(LearningAuthorityError, match=error):
        _plan(body, durable)


def test_continuation_snapshot_and_advance_stage_are_bounded() -> None:
    snapshot = LearningContinuation(
        cursor="evidence://cursor/0",
        remaining_source_refs=tuple(
            f"evidence://source/{index}" for index in range(MAX_LEARNING_STAGE_SOURCE_LIMIT + 1)
        ),
        accumulated_evidence_refs=(),
    )
    oversized_stage = snapshot.remaining_source_refs[: MAX_LEARNING_STAGE_SOURCE_LIMIT + 1]
    with pytest.raises(ValueError, match="stage_too_large"):
        snapshot.advance(processed_source_refs=oversized_stage, evidence_refs=())


@pytest.mark.parametrize("field_name", ["metadata", "detail"])
def test_learning_objects_reject_excessive_field_counts(field_name: str) -> None:
    oversized = {f"key-{index}": index for index in range(MAX_LEARNING_OBJECT_FIELDS + 1)}
    if field_name == "metadata":
        payload = registration().model_dump() | {"metadata": oversized}
        with pytest.raises(ValidationError, match="candidate_metadata_has_too_many_fields"):
            CandidateRegistration.model_validate(payload)
    else:
        from app.learning_authority.contracts import EvidenceRegistration

        with pytest.raises(ValidationError, match="evidence_detail_has_too_many_fields"):
            EvidenceRegistration(
                evidence_id="evidence-resource-test",
                evidence_digest=DIGEST_A,
                source_ref="receipt://resource/test",
                source_digest=DIGEST_B,
                issuer_id="issuer-resource-test",
                observed_at="2026-09-09T00:00:00Z",
                tenant_id="tenant-resource-test",
                candidate_id="candidate-resource-test",
                evidence_type="test_receipt",
                epistemic_class="tool_result",
                issuer_type="deterministic",
                detail=oversized,
            )


def test_learning_object_rejects_excessive_encoded_size() -> None:
    payload = registration().model_dump() | {
        "metadata": {"payload": "x" * (MAX_LEARNING_OBJECT_BYTES + 1)}
    }
    with pytest.raises(ValidationError, match="candidate_metadata_too_large"):
        CandidateRegistration.model_validate(payload)


def test_evaluation_evidence_count_is_bounded() -> None:
    field = EvaluationDecision.model_fields["evidence"]
    assert any(
        getattr(item, "max_length", None) == MAX_LEARNING_EVIDENCE_REFS for item in field.metadata
    )
