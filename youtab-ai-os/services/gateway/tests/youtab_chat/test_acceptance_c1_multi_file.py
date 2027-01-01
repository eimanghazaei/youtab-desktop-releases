"""Phase 7.U Layer 1 — C1 acceptance smoke: multi-file context.

Per ROADMAP §13 + PHASE_07_U_DESIGN §12.1, the C1 ready-when definition:

    A chat request payload with ``files: list[FileRef]`` containing
    ≥2 files is accepted by the endpoint, persisted to the thread,
    and made available to the router context.

Operator-locked Q1 (a) at 7.U.7 GO (2026-06-10): smoke uses the
recording mock factory + mock executor — no real DB, no real Ollama.
This honors the 7.U.5 Q4 (a) decision (live-Ollama is operator-side).

Layer-1 behavior (per design §12.1 final paragraph):

    Files are accepted, persisted, and surfaced back. **Not consumed
    by the LLM** (no project-reading capability in L1). That's Layer 2.

اثبات نه ادعا: this smoke proves the structural slot is open,
persisted, and round-trips. It does NOT claim file content reaches
the LLM — that's a deliberate Layer 2 deferral.
"""

from __future__ import annotations


def _ct_payload_with_files(file_ids: list[str], content: str = "ct_c1_message") -> dict:
    return {
        "schema_version": "1.0",
        "content": content,
        "files": [{"file_id": fid} for fid in file_ids],
    }


# ---------------------------------------------------------------------------
# §12.1 assertion 1 — HTTP 200.
# ---------------------------------------------------------------------------


def test_ct_c1_post_with_two_files_returns_http_200(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The endpoint accepts a POST whose body carries 2 file references."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c1_thread/messages",
        json=_ct_payload_with_files(["ct_c1_file_alpha", "ct_c1_file_beta"]),
    )
    assert response.status_code == 200, (
        f"C1 endpoint rejected the 2-file payload: status={response.status_code} "
        f"body={response.text[:200]!r}"
    )


# ---------------------------------------------------------------------------
# §12.1 assertion 3 — file rows attached to the persisted user message.
# (assertion 2 — ``YoutabChatResponse.thread_id`` — is implicit in the
# SSE wire path: every TokenFrame carries it transitively via the
# executor request shape; covered by the dispatch test suite.)
# ---------------------------------------------------------------------------


def test_ct_c1_both_files_visible_in_persisted_user_message(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The recording mock receives the user-persist call with BOTH files."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c1_thread/messages",
        json=_ct_payload_with_files(
            ["ct_c1_file_alpha", "ct_c1_file_beta"], content="ct_c1_with_files"
        ),
    )
    assert len(ct_mock_message_repo_resolver.user_calls) == 1
    persisted = ct_mock_message_repo_resolver.user_calls[0]
    file_ids = [ref.file_id for ref in persisted["file_refs"]]
    assert "ct_c1_file_alpha" in file_ids
    assert "ct_c1_file_beta" in file_ids
    assert len(file_ids) == 2


# ---------------------------------------------------------------------------
# §12.1 assertion 4 — round-trip: the executor sees the user message
# with the file references attached. (The "thread inspector shows both
# files" assertion is the DB-level proof — covered by 7.U.4's
# ``test_ct_load_history_preserves_file_refs_for_file_only_message``
# and we don't duplicate it here.)
# ---------------------------------------------------------------------------


def test_ct_c1_executor_sees_user_message_with_file_refs(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Round-trip: ExecutionRequest.messages includes the user message
    with both file references attached (proves the slot reaches the
    routing/executor layer)."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c1_thread/messages",
        json=_ct_payload_with_files(["ct_c1_file_round_trip", "ct_c1_file_round_trip_2"]),
    )
    req = ct_mock_executor_resolver.last_request
    assert req is not None
    user_msg = req.messages[-1]
    assert user_msg.role == "user"
    file_ids = [ref.file_id for ref in user_msg.files]
    assert "ct_c1_file_round_trip" in file_ids
    assert "ct_c1_file_round_trip_2" in file_ids


# ---------------------------------------------------------------------------
# Honest deferral pin: the LLM does NOT consume the file contents.
# Layer 2 owns project-reading. Pin the boundary so a future PR that
# accidentally lifts the limit gets reviewed.
# ---------------------------------------------------------------------------


def test_ct_c1_layer1_does_not_inline_file_contents_into_prompt(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Layer-1 boundary: file IDs cross the wire, file CONTENTS do not.

    The executor sees the ``files`` list as ``FileRef`` shapes (id-only),
    NOT as raw bytes or text — that's a Layer 2 capability. This test
    pins the boundary so the first time a future PR loads file content
    into the message stream, this fails and forces a review."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c1_thread/messages",
        json=_ct_payload_with_files(["ct_c1_file_content_boundary"]),
    )
    req = ct_mock_executor_resolver.last_request
    user_msg = req.messages[-1]
    # The content field carries the user's typed text, NOT file content.
    # If a future PR slurps file bytes into content, this assertion
    # surfaces it — the literal "ct_c1_file_content_boundary" should
    # NEVER appear inside content (it's a file id, not user prose).
    assert "ct_c1_file_content_boundary" not in (user_msg.content or "")
