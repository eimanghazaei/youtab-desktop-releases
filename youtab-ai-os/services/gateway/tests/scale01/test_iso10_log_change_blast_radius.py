"""SCALE-01 ISO-10 executable regression: removing the raw ``user_id`` from the
operational file log is confined to the log payload and does not alter identity,
authorization, ownership context, or the audit-identity trail.

This is NOT a source-text scan. It drives the REAL ``app.main.chat`` coroutine
(the exact code path whose only change is the ``write_log`` call) with the
established repo harness — heavy backends spied, the real ``require_scope``
authorization gate left in place — and asserts behaviorally that:

* the operational ``write_log`` payload carries no ``user_id`` and no PII, yet
  the turn still runs (correlation stays via the opaque request_id stamped by
  write_log itself, covered in test_log_pii.py);
* ``write_audit_log`` still receives the real ``user_id`` — the compliance/audit
  identity trail policy requires is preserved;
* the authenticated identity still propagates unchanged to every
  authorization/ownership collaborator (workspace authority, governed_chat,
  memory.store_interaction) — the log change did not strip identity from the
  real work;
* the principal identity object is not mutated by the call;
* no other user's identity appears in the operational log payload;
* the scope/authorization gate is still enforced after the change.

Scope honesty: this proves the *blast radius of the logging change* on the real
chat path. Deep real-PG cross-principal profile/row immutability under FORCE RLS
is a separate, real-backend claim owned by ISO-01/02/04 (WP-12), executed in the
CI Backend/db-role-acl jobs — it is not re-claimed here.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

_PII_KEYS = {
    "user_id",
    "org_id",
    "tenant_id",
    "email",
    "phone",
    "prompt",
    "message",
    "conversation_id",
    "session_id",
}


def _wire_real_chat_path(monkeypatch, *, principal):
    """Spy the heavy collaborators of the REAL main.chat path and capture the
    two logging sinks. Returns (captured, spies). The real require_scope gate is
    intentionally left unpatched so authorization still executes."""
    from app import main

    captured: dict = {}

    workspace = SimpleNamespace(workspace_id="workspace-A")

    def _workspace(**kwargs):
        captured["workspace_principal"] = kwargs.get("principal_user_id")
        return workspace

    governed_chat = AsyncMock(return_value={"provider": "engine-a", "message": "answer"})
    store_interaction = AsyncMock(return_value={"stored": True, "memory_id": "m-1"})

    def _audit(**kwargs):
        captured["audit"] = kwargs

    def _log(**kwargs):
        # There may be several write_log calls; keep the chat_completion one.
        if kwargs.get("event") == "chat_completion":
            captured["log"] = kwargs

    monkeypatch.setattr(main, "require_private_memory_workspace_http", _workspace)
    monkeypatch.setattr(main, "governed_chat", governed_chat)
    monkeypatch.setattr(main.memory, "store_interaction", store_interaction)
    monkeypatch.setattr(main, "write_audit_log", _audit)
    monkeypatch.setattr(main, "write_log", _log)

    return captured, SimpleNamespace(
        governed_chat=governed_chat,
        store_interaction=store_interaction,
        workspace=workspace,
        principal=principal,
    )


async def test_log_scrub_is_confined_to_the_operational_payload(monkeypatch):
    from app import main

    principal = SimpleNamespace(org_id="tenant-A", user_id="user-A", scopes="chat:write")
    captured, spies = _wire_real_chat_path(monkeypatch, principal=principal)

    result = await main.chat(main.ChatRequest(message="hi"), api_key=principal)

    # The turn actually completed via the real path.
    assert result["message"] == "answer"

    # 1) Operational log payload: chat_completion emitted, NO user_id, NO PII,
    #    and no user identity leaks anywhere in the serialized details.
    log = captured["log"]
    assert log["event"] == "chat_completion"
    details = log["details"]
    assert "user_id" not in details
    assert not (_PII_KEYS & set(details)), details
    assert "user-A" not in json.dumps(log)  # no principal id anywhere in the line

    # 2) Audit-identity trail preserved where policy requires it.
    assert captured["audit"]["user_id"] == "user-A"
    assert captured["audit"]["event_type"] == "chat_request"

    # 3) Authenticated identity still propagates unchanged to every
    #    authorization/ownership collaborator — identity was not stripped.
    assert captured["workspace_principal"] == "user-A"
    spies.governed_chat.assert_awaited_once()
    gk = spies.governed_chat.await_args.kwargs
    assert gk["tenant_id"] == "tenant-A"
    assert gk["user_id"] == "user-A"
    spies.store_interaction.assert_awaited_once()
    sk = spies.store_interaction.await_args.kwargs
    assert sk["tenant_id"] == "tenant-A"
    assert sk["user_id"] == "user-A"

    # 4) The principal identity object itself was not mutated by the call.
    assert principal.user_id == "user-A"
    assert principal.org_id == "tenant-A"


async def test_authorization_gate_still_enforced_after_the_log_change(monkeypatch):
    from app import main

    # Same real path, but a principal WITHOUT chat:write. The real require_scope
    # must still reject it — the log-payload change did not weaken authorization.
    principal = SimpleNamespace(org_id="tenant-A", user_id="user-A", scopes="read:only")
    _wire_real_chat_path(monkeypatch, principal=principal)

    with pytest.raises(HTTPException) as exc:
        await main.chat(main.ChatRequest(message="hi"), api_key=principal)
    assert exc.value.status_code == 403
