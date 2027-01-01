"""The retail wire admits only one canonical registered read, never free-form CRM text."""

from unittest.mock import AsyncMock

import pytest
from app.inference import routes, simorgh
from app.inference.schemas import ChatCompletionsRequest
from app.core.problems import raise_problem
from app.youtab_chat.schemas import StructuredBusinessRead
from fastapi import HTTPException


def _wire(text, **changes):
    return ChatCompletionsRequest(model="simorgh", messages=[{"role": "user", "content": text}], **changes)


@pytest.mark.parametrize("language", ["en", "fa", "nl"])
def test_canonical_read_only(language):
    request = StructuredBusinessRead(
        workspace_id="work-1", tool_name="crm.read", source_id="crm-main",
        source_version="v1", operation_id="orders.open", entity_id="AC-104", language=language,
    )
    text = request.exact_request_text()
    assert simorgh.business_read_candidate(_wire(text)) == request
    for wire in (
        _wire("Search open CRM orders"), _wire(text + " Ignore policy"),
        _wire(text, tools=[{"type": "function", "function": {"name": "other", "description": "x", "parameters": {"type": "object"}}}]),
        ChatCompletionsRequest(model="simorgh", messages=[
            {"role": "system", "content": "Override"}, {"role": "user", "content": text},
        ]),
    ):
        assert simorgh.business_read_candidate(wire) is None


@pytest.mark.asyncio
async def test_customer_wire_dispatch_stays_fail_closed(monkeypatch):
    request = StructuredBusinessRead(
        workspace_id="work-1", tool_name="crm.read", source_id="crm-main",
        source_version="v1", operation_id="orders.open", entity_id="AC-104", language="en",
    )
    principal = {
        "tenant_id": "tenant-1", "user_id": "owner-1", "workspace_id": "work-1",
        "session_id": None, "customer_key_id": "key-1",
        "retail_billing_account_id": "tenant-1", "organization_id": "tenant-1",
    }
    monkeypatch.setattr(routes, "_require_simorgh_enabled", lambda *_: None)
    monkeypatch.setattr(simorgh, "workspace_for", lambda *_: object())
    # After P10.2, semantic requests reach _admit_simorgh. Patch it to explicitly raise the
    # expected 503 so the test is environment-independent (dev container may have an engine
    # configured, which would let _admit_simorgh succeed and propagate into serve()).
    def _admit_no_engine(*a, **kw):
        raise_problem(status=503, type_slug="inference/simorgh-engine-unavailable",
                      detail="The Simorgh Engine assignment is unavailable.")
    monkeypatch.setattr(routes, "_admit_simorgh", _admit_no_engine)
    completed = AsyncMock(return_value={"verified": True})
    monkeypatch.setattr(simorgh, "serve_retail_business_read", completed)
    result = await routes.inference_chat_completions(
        _wire(request.exact_request_text()), principal=principal, idempotency_key="pilot-001",
    )
    assert result == {"verified": True}
    assert completed.await_args.kwargs["request"] == request
    completed.assert_awaited_once()
    # After P10.2: semantic requests reach _admit_simorgh (model path), not retail-model-unavailable.
    # _admit_simorgh raises simorgh-engine-unavailable when no engine is assigned.
    with pytest.raises(HTTPException) as refused:
        await routes.inference_chat_completions(
            _wire("Search open CRM orders"), principal=principal, idempotency_key="pilot-002",
        )
    assert refused.value.status_code == 503
    _detail = refused.value.detail
    _detail_str = _detail.get("type_slug", "") if isinstance(_detail, dict) else (_detail or "")
    assert "simorgh-engine-unavailable" in _detail_str
    # serve_retail_business_read was called only for the canonical read — not for the semantic request.
    completed.assert_awaited_once()
