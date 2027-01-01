"""Capability 1 smoke matrix for ``app.youtab_chat.schemas``.

Multi-file reference slot on the inbound chat message. All fixtures use
``ct_`` prefix per operator discipline; no real data; no DB; Pydantic
construction only.

OWASP A03 (input validation): the 9th-file rejection + the oversize
file_id rejection prove the boundary fails closed.

OWASP A08 (software integrity): the ``schema_version`` lock test pins
the wire-protocol version on every payload.

Layer-2 boundary tests (file-size cap, cross-tenant cross-check, content-
or-files invariant) are intentionally absent here. Those land in
7.U.4 repository smoke matrices.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.youtab_chat.limits import (
    MAX_FILES_PER_MESSAGE,
    MAX_MESSAGE_CONTENT_LENGTH,
)
from app.youtab_chat.schemas import (
    SCHEMA_VERSION,
    ChatMessageIn,
    ChatMessageOut,
    FileRef,
)


# ---------------------------------------------------------------------------
# ct_* fixtures.
# ---------------------------------------------------------------------------


def _ct_file_ref(suffix: str = "1") -> FileRef:
    """Build a synthetic ct_* file reference. Never touches real data."""
    return FileRef(file_id=f"ct_file_{suffix}")


# ---------------------------------------------------------------------------
# Capability 1 — happy path + boundary + rejection matrix.
# ---------------------------------------------------------------------------


def test_ct_message_with_two_valid_file_refs_accepted() -> None:
    """Two file references attach cleanly to a content-bearing message."""
    msg = ChatMessageIn(
        content="ct_content",
        files=[_ct_file_ref("1"), _ct_file_ref("2")],
    )
    assert len(msg.files) == 2
    assert msg.files[0].file_id == "ct_file_1"
    assert msg.files[1].file_id == "ct_file_2"
    assert msg.content == "ct_content"


def test_ct_message_with_max_file_refs_accepted_boundary() -> None:
    """Exactly MAX_FILES_PER_MESSAGE references are accepted (lower bound of cap)."""
    refs = [_ct_file_ref(str(i)) for i in range(MAX_FILES_PER_MESSAGE)]
    msg = ChatMessageIn(content="ct_content", files=refs)
    assert len(msg.files) == MAX_FILES_PER_MESSAGE


def test_ct_message_with_too_many_file_refs_rejected() -> None:
    """OWASP A03: one over the cap fails closed with a clear error."""
    refs = [_ct_file_ref(str(i)) for i in range(MAX_FILES_PER_MESSAGE + 1)]
    with pytest.raises(ValidationError) as exc:
        ChatMessageIn(content="ct_content", files=refs)
    msg = str(exc.value)
    assert "files" in msg
    assert str(MAX_FILES_PER_MESSAGE) in msg


def test_ct_message_with_oversize_file_id_rejected() -> None:
    """OWASP A03: a file_id longer than the ORM PK width (64) is refused."""
    with pytest.raises(ValidationError):
        FileRef(file_id="ct_" + "x" * 100)


def test_ct_message_files_default_is_empty_list() -> None:
    """A content-only message produces files=[] (zero attachments legal)."""
    msg = ChatMessageIn(content="ct_text_only")
    assert msg.files == []
    assert msg.content == "ct_text_only"


def test_ct_message_reasoning_effort_absent_means_no_preference() -> None:
    """Absent from the payload, the field is ``None`` — not ``"none"``.

    The distinction is the whole point. This schema used to default to ``"none"``
    AND coerce every supplied level to ``"none"``, so "the caller chose nothing"
    and "the caller chose the lowest level" were indistinguishable and a client
    could not learn that its choice had been discarded. ``None`` now means no
    preference, and the runtime policy decides — see
    ``app.youtab_chat.cognition_policy``.
    """
    assert ChatMessageIn(content="ct_text").reasoning_effort is None


def test_ct_message_reasoning_effort_round_trips_every_level() -> None:
    """Every level survives validation unchanged. Owner mandate §7.

    This replaces ``..._is_pinned_to_none_for_every_level``, which asserted the
    opposite: that all four levels were accepted and silently coerced to
    ``"none"``. That coercion was a cognitive ceiling compiled into the API
    boundary — a user could ask for more deliberation and the platform would
    quietly refuse, with no way for the Owner to grant it short of a deploy.

    Cost is still governed, but where it belongs: the shipped policy default is
    still ``"none"``, so the expensive request shape is reachable only when
    somebody explicitly asks for it.
    """
    for level in ("none", "low", "medium", "high"):
        assert ChatMessageIn(content="x", reasoning_effort=level).reasoning_effort == level


def test_ct_message_reasoning_effort_accepts_explicit_null() -> None:
    """An explicit ``null`` is legal and means the same as omitting the field.

    Deployed clients send this shape; it must not become a 422.
    """
    assert ChatMessageIn(content="x", reasoning_effort=None).reasoning_effort is None


def test_ct_message_reasoning_effort_rejects_unknown_level() -> None:
    """POSITIVE CONTROL: an out-of-enum level is still refused (OWASP A03).

    The four names are the provider wire contract, not a ceiling. Lifting the
    coercion must not turn this field into free text — if this test stops
    failing, the Literal has been widened and unvalidated input reaches an
    upstream provider parameter.
    """
    with pytest.raises(ValidationError):
        ChatMessageIn(content="x", reasoning_effort="ultra")


def test_ct_message_file_only_is_legal_at_pydantic_layer() -> None:
    """File-only (content=None) is accepted here.

    The "content OR at least one file" invariant lives at the 7.U.4
    repository layer per migration 0032 docstring — Pydantic must NOT
    pre-empt it. This test pins that boundary.
    """
    msg = ChatMessageIn(content=None, files=[_ct_file_ref("only")])
    assert msg.content is None
    assert len(msg.files) == 1


def test_ct_message_empty_payload_is_legal_at_pydantic_layer() -> None:
    """An empty (content=None, files=[]) message also passes Pydantic.

    Same rationale as the file-only case: invariant lives at 7.U.4.
    """
    msg = ChatMessageIn()
    assert msg.content is None
    assert msg.files == []


def test_ct_message_content_length_capped() -> None:
    """OWASP A03: content exceeding MAX_MESSAGE_CONTENT_LENGTH is rejected."""
    too_long = "x" * (MAX_MESSAGE_CONTENT_LENGTH + 1)
    with pytest.raises(ValidationError):
        ChatMessageIn(content=too_long)


def test_ct_message_schema_version_locked() -> None:
    """OWASP A08: every inbound payload carries schema_version='1.0'."""
    msg = ChatMessageIn(content="ct_content")
    assert msg.schema_version == "1.0"
    assert SCHEMA_VERSION == "1.0"


def test_ct_chat_message_out_round_trip() -> None:
    """Outbound shape composes cleanly with a file list and assistant identity."""
    out = ChatMessageOut(
        id="ct_msg_1",
        thread_id="ct_thread_1",
        sequence=0,
        role="assistant",
        content="ct_reply",
        files=[_ct_file_ref("rb")],
        model_provider="ollama",
        model_name="qwen2.5-coder:14b",
        model_sovereignty_class="local",
    )
    assert out.schema_version == "1.0"
    assert out.role == "assistant"
    assert out.files[0].file_id == "ct_file_rb"


def test_ct_chat_message_out_user_row_has_no_model_identity() -> None:
    """User and system rows leave model_* fields unset (matching ORM nullable)."""
    user = ChatMessageOut(
        id="ct_msg_u",
        thread_id="ct_thread_1",
        sequence=1,
        role="user",
        content="ct_question",
    )
    assert user.model_provider is None
    assert user.model_name is None
    assert user.model_sovereignty_class is None


def test_ct_chat_message_in_extra_field_rejected() -> None:
    """OWASP A03: unknown fields are refused (extra='forbid')."""
    with pytest.raises(ValidationError):
        ChatMessageIn.model_validate({"content": "ct", "rogue_field": True})


def test_ct_chat_message_out_does_not_echo_tenant_id() -> None:
    """OWASP A01: tenant_id is not an output field (information-disclosure
    discipline). The Pydantic schema rejects it on construction."""
    with pytest.raises(ValidationError):
        ChatMessageOut.model_validate(
            {
                "id": "ct_msg_1",
                "thread_id": "ct_thread_1",
                "sequence": 0,
                "role": "user",
                "tenant_id": "ct_tenant_leak",
            }
        )
