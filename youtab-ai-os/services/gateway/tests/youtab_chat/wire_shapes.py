"""Operator-curated manifest of Phase 7.U Layer 1 wire shapes.

Single source of truth for the ADD-2 schema_version invariant
(:mod:`test_schema_version_add2`). Each entry is a Pydantic model
that crosses the HTTP / SSE boundary as a request body, response
body, or streamed event frame — i.e. an embedder talking to the
``youtab_chat`` surface must serialise/deserialise it.

Operator-locked 2026-06-10 Q2 (a): **curated allowlist** — NOT
auto-discovery. Reasoning:

* Discovery by ``extra="forbid"`` over-enforces (catches internal
  configuration models like :class:`Directive` that never cross
  the wire).
* Discovery by FastAPI route introspection under-enforces (misses
  SSE-streamed shapes like :class:`TokenFrame` that aren't bound
  to a FastAPI ``response_model``).
* The curated allowlist forces every new wire shape addition to
  go through PR review — the audit trail is built in.

Pattern per entry:

* ``import_path`` — dotted path so the test can ``importlib`` it
  without hardcoding Python imports here (keeps this module a
  pure-data manifest).
* ``required_fields`` — pinned set of REQUIRED field names. Future
  PR adds a field as required → test fails → operator reviews.
  Future PR adds a field as optional → test still passes (graceful
  additive evolution per ROADMAP §13 ADD-2).
* ``rationale`` — why this shape is wire-facing (audit trail).

OWASP coverage:

* **A04 Insecure design.** Pinning required-field sets prevents
  silent contract widening that breaks embedders.
* **A08 Software/Data Integrity.** ``schema_version="1.0"`` literal
  enforcement on every wire shape — additive evolution within the
  major version; breaking changes require a URL version bump.
"""

from __future__ import annotations

from typing import NamedTuple


class WireShape(NamedTuple):
    """One curated wire-shape entry."""

    import_path: str
    """e.g. ``app.youtab_chat.schemas:ChatMessageIn``."""

    required_fields: frozenset[str]
    """Pinned set of REQUIRED field names (excluding schema_version)."""

    rationale: str
    """Why this shape is wire-facing — audit-trail comment."""


# ---------------------------------------------------------------------------
# Cap 1 — :mod:`app.youtab_chat.schemas`.
# ---------------------------------------------------------------------------


WIRE_SHAPES: tuple[WireShape, ...] = (
    WireShape(
        import_path="app.youtab_chat.schemas:ChatMessageIn",
        required_fields=frozenset(),
        rationale=(
            "POST body for /v1/youtab_chat/threads/{thread_id}/messages — "
            "the inbound user message. All fields have defaults (content "
            "nullable, files defaults to []); the 'content OR file' "
            "invariant is enforced at the 7.U.4 repository layer."
        ),
    ),
    WireShape(
        import_path="app.youtab_chat.schemas:ChatMessageOut",
        required_fields=frozenset({"id", "thread_id", "sequence", "role"}),
        rationale=(
            "Outbound shape returned by load_thread_history + embedded in "
            "ExecutionRequest.messages. Mirrors the persisted row minus "
            "tenant_id (A01 — never echoed back). model_provider/name/"
            "sovereignty_class default to None for user/system rows."
        ),
    ),
    # -----------------------------------------------------------------------
    # Cap 2 — :mod:`app.youtab_chat.executors.protocol`.
    # -----------------------------------------------------------------------
    WireShape(
        import_path="app.youtab_chat.executors.protocol:ExecutionRequest",
        required_fields=frozenset({"model_identity", "messages"}),
        rationale=(
            "Internal wire shape between the endpoint and OllamaExecutor. "
            "Technically intra-process today but Pydantic-strict + "
            "schema_version-locked so a future out-of-process executor "
            "(remote vLLM, Phase 9 inference cluster) inherits the same "
            "contract without refactor."
        ),
    ),
    WireShape(
        import_path="app.youtab_chat.executors.protocol:TokenFrame",
        required_fields=frozenset(),
        rationale=(
            "Streamed SSE event frame body (serialised via "
            "model_dump_json + wrapped in `data:` lines at "
            "endpoint.py). Each frame the embedder receives carries "
            "schema_version='1.0'."
        ),
    ),
    WireShape(
        import_path="app.youtab_chat.executors.protocol:ExecutionResult",
        required_fields=frozenset({"content", "model_identity", "finish_reason"}),
        rationale=(
            "Non-streaming execute() return shape. Layer-1 endpoint uses "
            "stream(), but the synchronous shape is the contract for "
            "future non-streaming callers (audit replay, batched eval)."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Special-case manifest entry: the SSE error frame is a plain DICT
# (operator-locked Q3 (a) 2026-06-10). ADD-2 verifies the dict-literal in
# endpoint.py source carries ``"schema_version": "1.0"`` rather than
# requiring a Pydantic model. Promotion to a model is recorded as
# backlog #230.
# ---------------------------------------------------------------------------


SSE_ERROR_FRAME_SOURCE_PIN: dict = {
    "file": "app/youtab_chat/endpoint.py",  # gateway-root-relative
    "expected_literal": '"schema_version": "1.0"',
    "rationale": (
        "Plain-dict SSE error frame at endpoint.py:~213. Path is "
        "gateway-root-relative — the test resolves it against "
        "services/gateway/ derived from __file__, NOT cwd. Operator-"
        "locked to stay a dict per Q3 (a) 2026-06-10; ADD-2 source-"
        "grep pin ensures the literal does not silently drift."
    ),
}


__all__ = ["SSE_ERROR_FRAME_SOURCE_PIN", "WIRE_SHAPES", "WireShape"]
