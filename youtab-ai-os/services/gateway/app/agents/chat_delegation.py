"""Run a chat turn as an Agent Runtime run (Chat -> Agent delegation, Phase 3).

The heavy / multi-step / agentic path. Instead of answering a turn with a single
LLM completion, the turn is handed to the Agent Runtime — which has a real tool
loop, web browsing/search and file tools — and its progress + final result are
streamed back into the same chat SSE.

Design: :class:`ChatAgentDelegationExecutor` satisfies the chat
``ExecutorProtocol`` (``execute`` / ``stream`` returning ``TokenFrame``). That is
the whole trick — the chat endpoint resolves this executor instead of the LLM one
when it decides to delegate, and EVERYTHING ELSE is reused unchanged: the usage
reservation (``GovernedExecution.prepare`` still runs, so a delegated turn is
reserved/settled exactly like a normal turn — delegation cannot bypass a tenant's
usage limits), the SSE writer, and assistant-row persistence.

Fail-safe: :func:`is_chat_delegation_available` is True only when the operator has
BOTH enabled the flag AND configured a concrete agent id. The agent id and
goal_mode are configuration, not hard-coded guesses.

Security / OWASP:
* **A01 tenant isolation** — every engine call carries the gateway-verified
  identity (``engine_delegate`` forwards ``tenant_id``/``user_id``/roles); the
  browser never supplies it. The engine-side entitlement gate
  (``_check_run_entitlement``) still runs inside ``create_run``.
* **A09 / branding** — engine events and the run record are projected through the
  SAME consumer allowlists the ``/v1/agents`` API uses (``consumer_event`` /
  ``consumer_run``) BEFORE any text enters the chat reply, so internal payload
  fields (tenant, workspace_path, provider/model override, worker pid, …) can
  never leak into a user-facing surface.
* **Agentic (OWASP Agentic AI)** — the engine-side controls are preserved:
  entitlement, idempotency, grant conservation (ADR-0045) and the data-only
  attachment evidence fence all live in ``engine_delegate.create_run`` and are
  not bypassed by this adapter. A whole-turn wall-clock deadline bounds the run.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Sequence

from app.agents import engine_delegate
from app.agents.consumer_view import consumer_event, consumer_run
from app.core.settings import get_settings
from app.youtab_chat.executors.protocol import (
    ExecutionRequest,
    ExecutionResult,
    ExecutorRuntimeError,
    TokenFrame,
)

_log = logging.getLogger("app.agents.chat_delegation")

# Branded provider/variant for the executor-error contract. No substrate name.
_PROVIDER = "youtab"
_VARIANT = "agent"

# TokenFrame.delta is capped at 4096; a single engine event/result can exceed it,
# so long text is chunked into successive frames.
_DELTA_MAX = 4096
_POLL_INTERVAL_SECONDS = 2.0
# Whole-turn output ceiling. ChatMessageOut.content is capped at 32768 chars, and
# the SSE writer persists the accumulated stream into that row, so an unbounded
# delegated report would 500 on persistence AND make every later history load of
# that oversized row fail validation. Bound the total emitted text below the
# schema cap (a small margin leaves room for any wrapping the writer adds).
_MAX_OUTPUT_CHARS = 32000
# There is no longer a reserve carved out of that ceiling for the final result.
# It existed because progress text was streamed INTO the answer and a chatty run
# could fill the budget before the answer arrived. Progress is now an ephemeral
# activity line that never enters the content, so the whole ceiling belongs to
# the result.

# --- Delegation proposal: explicit consent before an expensive run -----------
#
# An Agent Runtime run is EXPENSIVE — minutes of real tool work and tokens,
# against a live usage allowance — so a turn is never delegated silently. The
# router PROPOSES; the user decides with Send / Cancel. This is the control
# OWASP's agentic guidance asks for: no autonomous, costly, effectful action
# without explicit human authorisation.
#
# The approval travels as a SIGNED, SELF-CONTAINED token rather than a
# server-side record, for three reasons:
#
# * **No cross-worker state.** The gateway runs several workers behind a
#   blue/green pair, so a proposal held in one worker's memory would simply not
#   exist for the next request — the exact class of bug the OCR cache hit. A
#   signed token is verifiable by any worker, and needs no migration.
# * **A01 / BOLA.** The token is bound to (tenant, user, thread, task). A
#   proposal minted for user A fails verification for user B, so one user can
#   never redeem another's approval and can never learn that it existed.
# * **Bounded replay.** It carries its own expiry, and the approved run uses an
#   idempotency key derived from the token, so re-submitting the same approval
#   returns the SAME run instead of paying for a second one.
#
# Key separation: the token is signed with a key DERIVED from the JWT secret via
# HMAC over a fixed label — never the JWT secret itself. Reusing one key across
# two purposes would let a signature minted in one context be presented in the
# other; the label makes the two keys unrelated. Deriving it also means no new
# environment variable to configure, and therefore no new way for a deployment
# to come up silently unconfigured.
_PROPOSAL_LABEL = b"youtab-chat-delegation-proposal-v1"
# Long enough for a user to read the card and decide, short enough that an
# approval cannot be redeemed days later against a changed system.
_PROPOSAL_TTL_SECONDS = 900  # 15 minutes


def _proposal_key() -> bytes:
    """The proposal-signing key, derived from the JWT secret (never it directly)."""
    return hmac.new(get_settings().jwt_secret.encode(), _PROPOSAL_LABEL, hashlib.sha256).digest()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _task_digest(task: str) -> str:
    """Bind the approval to the exact task text, so the approved work cannot be
    swapped for different work while keeping a valid signature."""
    return hashlib.sha256(task.strip().encode("utf-8")).hexdigest()[:32]


def _files_digest(file_ids: Sequence[str] | None) -> str:
    """Bind the approval to the exact attachment LIST.

    An approval covers the WHOLE request. Text alone is not enough: "summarise
    this" approved over one file could otherwise be redeemed with a different
    file attached, and the agent would act on something the user never saw.

    Order is preserved rather than sorted. Sorting would have been friendlier,
    but the attachments are forwarded to the run as an ordered list and a
    consent signature should be the stricter of two readings: if the order can
    change what the agent does, then a reordered list is a different request and
    must not reuse the approval.
    """
    joined = "\u0000".join(str(f) for f in (file_ids or []) if f)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]


def make_delegation_proposal(
    *,
    tenant_id: str,
    user_id: str,
    thread_id: str,
    task: str,
    file_ids: Sequence[str] | None = None,
) -> str:
    """Mint a signed, short-lived approval token for ONE delegated task."""
    body = _b64(
        json.dumps(
            {
                "t": tenant_id,
                "u": user_id,
                "h": thread_id,
                "d": _task_digest(task),
                "f": _files_digest(file_ids),
                "x": int(time.time()) + _PROPOSAL_TTL_SECONDS,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signature = _b64(hmac.new(_proposal_key(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{signature}"


def verify_delegation_proposal(
    token: str,
    *,
    tenant_id: str,
    user_id: str,
    thread_id: str,
    task: str,
    file_ids: Sequence[str] | None = None,
) -> bool:
    """True only for an unexpired token this caller minted for THIS task.

    Fail-closed: any malformed, mis-signed, expired or mis-bound token returns
    False, and the caller then treats the turn as unapproved (it proposes again
    rather than delegating). Never raises — a bad token is a normal condition,
    not a server error.
    """
    try:
        body, _, signature = token.partition(".")
        if not body or not signature:
            return False
        expected = _b64(hmac.new(_proposal_key(), body.encode(), hashlib.sha256).digest())
        # Constant-time: a timing oracle on the signature would let a forgery be
        # built byte by byte.
        if not hmac.compare_digest(signature, expected):
            return False
        padding = "=" * (-len(body) % 4)
        claims = json.loads(base64.urlsafe_b64decode(body + padding))
        if int(claims.get("x", 0)) < int(time.time()):
            return False
        return (
            claims.get("t") == tenant_id
            and claims.get("u") == user_id
            and claims.get("h") == thread_id
            and claims.get("d") == _task_digest(task)
            and claims.get("f") == _files_digest(file_ids)
        )
    except Exception:
        # Malformed base64/JSON/int — indistinguishable from a forgery, and both
        # mean "not approved".
        return False


# The card's wording is a FIXED server-side template, never model-generated: a
# prompt-injected model must not be able to author the text of a consent prompt,
# or it could talk the user into approving work they did not ask for (OWASP
# LLM01). English is the default; a turn written in Persian script is answered in
# Persian. Transliterated Persian ("chetor") is Latin script and correctly stays
# on the English default.
_PROPOSAL_TEXT = {
    "en": (
        "This request can be handed to the Agent Runtime, which can browse the "
        "web, read your files and produce documents. It uses more of your usage "
        "allowance and takes longer than a normal reply. Send it?"
    ),
    "fa": (
        "این درخواست را می‌توان به Agent Runtime سپرد؛ می‌تواند وب را بگردد، "
        "فایل‌های شما را بخواند و سند بسازد. مصرف بیشتری دارد و بیشتر از یک پاسخ "
        "معمولی طول می‌کشد. ارسال شود؟"
    ),
}
_PROPOSAL_LABELS = {
    "en": {"send": "Send", "cancel": "Cancel"},
    "fa": {"send": "ارسال", "cancel": "انصراف"},
}
# Shown when the run outlives the turn's streaming budget. Server-authored, like
# the consent card: a model cannot put words in it. It states plainly that the
# work continues, because the previous behaviour — fail the turn, then cancel
# the run — told the user their request had failed while silently throwing away
# everything it had produced.
# The confusable-character rule (RUF001) exists to catch homoglyph attacks in
# code. Persian prose legitimately contains the letters it flags, and this is
# product copy a Persian speaker has to be able to read, so the one line that
# trips it is exempted individually rather than the rule being turned off.
_HANDOFF_TEXT = {
    "en": (
        "This is taking longer than one chat turn. The work has NOT been "
        "cancelled — it is still running, and the answer and any files will "
        "appear here as soon as it finishes. Keep this page open; you can also "
        "follow it under Agent Runtime."
    ),
    "fa": (
        "این کار از یک نوبت گفتگو طولانی‌تر شده است. کار لغو نشده "
        "و همچنان در حال اجراست؛ نتیجه و فایل‌ها به محض آماده شدن "  # noqa: RUF001
        "همین‌جا ظاهر می‌شوند. این صفحه را باز نگه دارید؛ در Agent Runtime هم "
        "قابل پیگیری است."
    ),
}
# Persian/Arabic script block. Presence of ANY such character means the user is
# writing in Persian; Latin text (including transliterated Persian) is English.
_PERSIAN_RANGE = ("؀", "ۿ")


def proposal_language(task: str) -> str:
    """``"fa"`` when the task is written in Persian script, else ``"en"``."""
    return "fa" if any(_PERSIAN_RANGE[0] <= ch <= _PERSIAN_RANGE[1] for ch in task) else "en"


def proposal_payload(*, token: str, task: str) -> dict:
    """The consent card the SSE stream emits, in the user's language.

    Carries no engine, provider or model name (ADR-0020), and no part of it is
    authored by a model.
    """
    language = proposal_language(task)
    return {
        "schema_version": "1.0",
        "approval": token,
        "language": language,
        "message": _PROPOSAL_TEXT[language],
        "actions": _PROPOSAL_LABELS[language],
    }


def proposal_idempotency_key(token: str) -> str:
    """A stable run key for an approved proposal.

    Re-submitting the same approval (double-click, retry, refresh) must return
    the run that already exists rather than start — and bill — a second one.
    Derived from the token so it is stable for that one approval and unrelated
    to any other.
    """
    return "chat-delegation-" + hashlib.sha256(token.encode()).hexdigest()[:40]


def is_chat_delegation_available() -> bool:
    """True only when delegation is BOTH enabled AND a concrete agent is set.

    Fail-safe: an unconfigured deployment (no flag, or flag on but no agent id)
    can never delegate, so nothing changes for it.
    """
    settings = get_settings()
    return bool(settings.chat_agent_delegation_enabled and settings.chat_delegation_agent.strip())


def _latest_user_text(messages: Sequence) -> str:
    """The text of the newest user-authored message — the task to delegate."""
    for message in reversed(list(messages)):
        if getattr(message, "role", None) == "user":
            return (getattr(message, "content", None) or "").strip()
    # Fall back to the last message's content if no explicit user row.
    if messages:
        return (getattr(messages[-1], "content", None) or "").strip()
    return ""


# --- One-line live activity --------------------------------------------------
#
# A delegated turn is silent for minutes while the agent works, and silence reads
# as a hung page. The engine's progress events become a SINGLE line the client
# replaces in place ("Reading example.com"), not appended text.
#
# They are deliberately NOT part of the answer any more. Streaming progress into
# the reply put the whole working trace into the stored message, so every later
# read of that conversation replayed minutes of intermediate chatter as if it
# were the answer. A live trace belongs on screen while it happens; the stored
# message should hold the result.
_ACTIVITY_MAX = 120
# A full URL carries query strings and deep paths; the host is what a person
# needs in a status line. An absolute path exposes the run's workspace layout;
# the file name is the informative part.
_URL_RE = re.compile(r"https?://([^\s/]+)\S*")
_ABS_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}")


# Some events carry no text at all. A bare "HEARTBEAT" tells a user nothing —
# it is the engine's word, not an answer to "is this still working?". Map the
# known silent kinds to something a person can act on.
_KIND_LABELS = {
    "HEARTBEAT": "Working…",
    "CLAIMED": "Starting…",
    "SPAWNED": "Starting…",
}


def _activity_line(kind: str | None, text: str) -> str | None:
    """A short, sanitised description of what the run is doing right now.

    Built only from ``consumer_event`` output (kind + plain-string payload), so
    the internal task dump can never reach it. Returns ``None`` when there is
    nothing worth showing.
    """
    line = next(
        (candidate.strip() for candidate in (text or "").splitlines() if candidate.strip()), ""
    )
    if not line:
        # No text on this event. Say that work continues — that is the whole
        # point of the line. A known silent kind gets plain wording; anything
        # else falls back to a humanised kind rather than showing nothing.
        mapped = _KIND_LABELS.get((kind or "").upper())
        if mapped:
            return mapped
        # Bounded like the text path: an event kind is engine-supplied and must
        # not be able to push an unbounded string onto a one-line status.
        humanised = (kind or "").replace("_", " ").strip()
        if not humanised:
            return None
        return humanised[: _ACTIVITY_MAX - 1] + "…" if len(humanised) > _ACTIVITY_MAX else humanised
    line = _URL_RE.sub(lambda m: m.group(1), line)
    line = _ABS_PATH_RE.sub(lambda m: m.group(0).rsplit("/", 1)[-1], line)
    line = " ".join(line.split())
    return line[: _ACTIVITY_MAX - 1] + "…" if len(line) > _ACTIVITY_MAX else line


# Artifacts a run produced (documents the agent generated). ``consumer_run``
# already projects them to an id/name/kind/size allowlist, so the engine's
# internal ``download_ref`` never reaches the client. They travel as their own
# SSE event rather than as Markdown links because downloading one requires the
# caller's bearer token — a plain link would simply 401.
_MAX_ARTIFACTS = 20


def artifact_payload(final: dict, run_id: str) -> dict | None:
    """The artifact manifest for a finished run, or ``None`` when it made none."""
    items = final.get("artifacts")
    if not isinstance(items, list) or not items:
        return None
    out = []
    for item in items[:_MAX_ARTIFACTS]:
        if not isinstance(item, dict):
            continue
        artifact_id = str(item.get("id") or "").strip()
        if not artifact_id:
            continue
        # Basename only: a name is engine-supplied and must not be able to carry
        # a path (or a traversal) into a client that builds a download filename.
        name = str(item.get("name") or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
        out.append(
            {
                "id": artifact_id,
                "name": name or artifact_id,
                "kind": item.get("kind"),
                "size": item.get("size"),
            }
        )
    if not out:
        return None
    # The gateway path, not the engine's: the client downloads through
    # /v1/agents/runs/{id}/artifacts/{artifact_id}, which re-checks that the
    # caller owns the run.
    return {"schema_version": "1.0", "run_id": run_id, "artifacts": out}


def _latest_user_file_ids(messages: Sequence) -> list[str]:
    """File ids attached to the newest user message, forwarded to the run.

    Without this the agent receives only the assembled text and never the files —
    in particular an image lives on ``image_urls`` (which the text helper
    ignores), so 'research this screenshot' would delegate without the screenshot.
    ``engine_delegate.create_run`` resolves these ids under the same tenant/user
    authority and its own attachment evidence fence.
    """
    for message in reversed(list(messages)):
        if getattr(message, "role", None) == "user":
            files = getattr(message, "files", None) or []
            return [f.file_id for f in files if getattr(f, "file_id", None)]
    return []


def _result_text(run: dict) -> str:
    """Extract the user-facing result string from a consumer-projected run."""
    result = run.get("result")
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        # Accept the common shapes without trusting arbitrary keys.
        for key in ("text", "summary", "output", "answer", "content"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


class ChatAgentDelegationExecutor:
    """Executor-protocol adapter that runs the turn as an Agent Runtime run.

    Constructed per-request because :class:`ExecutionRequest` carries no identity;
    the authenticated ``user`` dict and the chat ``session_id`` are injected here.
    """

    def __init__(
        self,
        *,
        user: dict,
        session_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        self._user = user
        self._session_id = session_id
        # Supplied by the consent gate, derived from the approval token, so that
        # re-submitting one approval returns the run it already started instead
        # of paying for a second one. None → a fresh random key per execution.
        self._idempotency_key = idempotency_key

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """Non-streaming: drain the stream and return the assembled result."""
        parts: list[str] = []
        finish = "stop"
        async for frame in self.stream(request):
            if frame.delta:
                parts.append(frame.delta)
            if frame.done and frame.finish_reason:
                finish = frame.finish_reason
        return ExecutionResult(
            content="".join(parts)[:200_000] or "(no output)",
            model_identity=request.model_identity,
            finish_reason=finish,
        )

    async def _cancel(self, run_id: str) -> None:
        """Best-effort cancel of a run Chat no longer owns (never raises)."""
        try:
            await engine_delegate.cancel_run(self._user, run_id)
            _log.warning("chat_delegation outcome=run_canceled run=%s", run_id)
        except Exception as exc:
            _log.warning("chat_delegation outcome=cancel_failed error=%s", type(exc).__name__)

    async def stream(self, request: ExecutionRequest) -> AsyncIterator[TokenFrame]:
        settings = get_settings()
        task = _latest_user_text(request.messages)
        if not task:
            raise ExecutorRuntimeError(provider=_PROVIDER, variant=_VARIANT, kind="empty_task")
        file_ids = _latest_user_file_ids(request.messages)

        # Whole-turn wall-clock budget covers creation, EVERY poll, and the final
        # fetch — not just the gaps between polls — so a slow create or a stalled
        # event request cannot exceed the stated limit.
        # Honour the configured ceiling EXACTLY. The previous max(30, …) silently
        # extended a smaller operator setting — an operator who capped costly
        # agent work at 10s still got 30s of tool effects and spend, which
        # contradicts the setting's documented meaning. Only a non-positive
        # (misconfigured) value falls back to the default.
        configured_wait = int(settings.chat_delegation_max_wait_seconds)
        if configured_wait <= 0:
            configured_wait = 300
        deadline = asyncio.get_event_loop().time() + configured_wait

        def _remaining() -> float:
            return deadline - asyncio.get_event_loop().time()

        # One idempotency key for the whole creation, retained so a create whose
        # RESPONSE is lost (timeout/disconnect after the engine accepted the run)
        # can be reconciled: a second create_run with the same key returns the
        # already-accepted run, giving us its id so the finally can cancel it
        # rather than leaving it running.
        idem = self._idempotency_key or uuid.uuid4().hex

        async def _create() -> dict:
            return await engine_delegate.create_run(
                self._user,
                agent=settings.chat_delegation_agent.strip(),
                task=task,
                idempotency_key=idem,
                goal_mode=settings.chat_delegation_goal_mode,
                session_id=self._session_id,
                # Forward the current turn's files so the agent can see
                # images/documents the assembled text cannot carry.
                attachments=file_ids or None,
                # The run's own ceiling, enforced by the engine. This is the
                # cost control; the stream budget below is only how long chat
                # watches. Before this was passed nothing bounded the run at
                # all, which is precisely why the stream budget had to double
                # as one by cancelling.
                max_runtime_seconds=max(1, int(settings.chat_delegation_run_max_seconds)),
            )

        run_id = ""
        terminal = False
        # Set when the turn stops watching a run that is still going. The run is
        # bounded by its own ceiling and belongs to the user, so it must survive
        # this turn instead of being cancelled with its output thrown away.
        handed_off = False
        try:
            try:
                run = await asyncio.wait_for(_create(), timeout=max(1.0, _remaining()))
            except ExecutorRuntimeError:
                raise
            except Exception as exc:
                # A create failure fails the turn. We deliberately do NOT re-issue
                # create_run to recover a possibly-accepted-but-timed-out run: the
                # gateway leaves the idempotency row PENDING when the first call
                # does not finalize, so a same-key retry is rejected
                # (IDEMPOTENCY_REQUEST_PENDING) and cannot return the id anyway.
                # Recovering/cancelling such an orphan needs the reservation/runtime
                # identity and is folded into the Phase-3 delegation redesign;
                # delegation is default-off.
                _log.warning("chat_delegation outcome=create_failed error=%s", type(exc).__name__)
                raise ExecutorRuntimeError(
                    provider=_PROVIDER, variant=_VARIANT, kind="delegation_create_failed"
                ) from exc

            # An idempotent replay ADOPTS a run that already exists — it did not
            # create one. Adopting it would be wrong twice over: the user would
            # be charged a second reserved turn for work that is not being
            # redone, and this stream's `finally` would cancel a run the FIRST,
            # still-active turn is depending on, killing it mid-flight. Refuse
            # instead. The approval was already spent, and saying so is both
            # cheaper and truthful.
            if run.get(engine_delegate.IDEMPOTENT_REPLAY_KEY):
                terminal = True  # adopted, not created — must not be cancelled
                _log.warning("chat_delegation outcome=approval_already_used")
                raise ExecutorRuntimeError(
                    provider=_PROVIDER, variant=_VARIANT, kind="delegation_already_sent"
                )

            run_id = str(run.get("id") or run.get("run_id") or "")
            if not run_id:
                terminal = True  # nothing was created, so nothing to cancel
                raise ExecutorRuntimeError(
                    provider=_PROVIDER, variant=_VARIANT, kind="delegation_no_run_id"
                )

            cursor = 0
            status = "running"
            # Total emitted chars, and a chunked emitter that enforces the
            # whole-turn output ceiling so the persisted assistant row cannot
            # exceed ChatMessageOut's cap. Once the ceiling is hit, further text is
            # dropped (a report that long is already truncated by the schema).
            emitted = 0

            def _emit(text: str, ceiling: int = _MAX_OUTPUT_CHARS):
                nonlocal emitted
                room = ceiling - emitted
                if room <= 0 or not text:
                    return
                piece = text[:room]
                emitted += len(piece)
                for i in range(0, len(piece), _DELTA_MAX):
                    yield TokenFrame(delta=piece[i : i + _DELTA_MAX])

            # The last event payload we streamed, to dedup the final result against
            # the EXACT terminal answer event (not any suffix of the whole stream).
            last_event_text = ""
            # The line currently on screen, so an unchanged status is not resent.
            last_activity = ""
            while not terminal:
                if _remaining() <= 0:
                    # The turn's budget expired, NOT the run's. This used to
                    # raise, which failed the turn and then cancelled the run in
                    # the `finally` — so a job that needed 6m34s was killed at
                    # 5m00s and everything it had produced was discarded. The
                    # user was told it failed; the files simply never existed.
                    #
                    # The run now carries its own ceiling (max_runtime_seconds
                    # above), so letting go of it is bounded rather than open
                    # ended, and it stays visible and downloadable under the
                    # same (tenant, user) that owns it. Hand its identity to the
                    # client and close the turn honestly instead.
                    _log.info("chat_delegation outcome=handed_off run=%s", run_id)
                    handed_off = True
                    for frame in _emit(_HANDOFF_TEXT[proposal_language(task)]):
                        yield frame
                    yield TokenFrame(
                        pending_run={
                            "schema_version": "1.0",
                            "run_id": run_id,
                            "status": str(status or "running"),
                        }
                    )
                    yield TokenFrame(done=True, finish_reason="stop")
                    return
                try:
                    batch = await asyncio.wait_for(
                        engine_delegate.get_events(self._user, run_id, after=cursor, limit=500),
                        timeout=max(1.0, _remaining()),
                    )
                except ExecutorRuntimeError:
                    raise
                except Exception as exc:
                    _log.warning("chat_delegation outcome=poll_failed error=%s", type(exc).__name__)
                    raise ExecutorRuntimeError(
                        provider=_PROVIDER, variant=_VARIANT, kind="delegation_poll_failed"
                    ) from exc
                # Project EACH event through the consumer allowlist before any of
                # it can reach the chat reply (drops internal dict payloads).
                for raw in batch.get("events", []) or []:
                    safe = consumer_event(raw)
                    text = safe.get("payload")
                    if isinstance(text, str) and text:
                        # Retained ONLY as the fallback answer for a run that
                        # completes without a result payload — progress itself is
                        # no longer part of the reply.
                        last_event_text = text
                    activity = _activity_line(
                        safe.get("kind"), text if isinstance(text, str) else ""
                    )
                    if activity and activity != last_activity:
                        last_activity = activity
                        yield TokenFrame(activity=activity)
                cursor = int(batch.get("cursor", cursor) or cursor)
                status = str(batch.get("status") or status)
                if bool(batch.get("terminal")):
                    terminal = True  # the run ended on its own; no cancel needed
                else:
                    await asyncio.sleep(min(_POLL_INTERVAL_SECONDS, max(0.0, _remaining())))

            if str(status).lower() != "completed":
                # Only 'completed' is a real success. Anything else that reached a
                # terminal state — failed, canceled, expired, error, or an unknown
                # future status — must NOT be persisted as a successful answer (the
                # SSE writer persists on done=True without checking finish_reason).
                # Allowlisting success rather than enumerating failures means a new
                # terminal status such as 'expired' cannot slip through as an answer.
                _log.warning(
                    "chat_delegation outcome=run_not_completed run=%s status=%s", run_id, status
                )
                raise ExecutorRuntimeError(
                    provider=_PROVIDER, variant=_VARIANT, kind="delegation_run_failed"
                )

            try:
                final = consumer_run(
                    await asyncio.wait_for(
                        engine_delegate.get_run(self._user, run_id),
                        timeout=max(1.0, _remaining()),
                    )
                )
            except Exception as exc:
                # The run completed but its result could not be read. Surfacing
                # the streamed progress as the answer would hide that, so fail.
                _log.warning("chat_delegation outcome=get_run_failed error=%s", type(exc).__name__)
                raise ExecutorRuntimeError(
                    provider=_PROVIDER, variant=_VARIANT, kind="delegation_result_unavailable"
                ) from exc

            result_text = _result_text(final)
            if not result_text and last_event_text.strip():
                # The run completed but carried no result payload. Progress no
                # longer streams into the answer, so without this the user would be
                # left with an empty reply after minutes of work. This also retires
                # the old dedup against the terminal progress event: nothing
                # streams into the answer any more, so there is nothing for the
                # result to duplicate.
                result_text = last_event_text
            manifest = artifact_payload(final, run_id)
            if manifest:
                # Named in the ANSWER so the stored transcript records what the run
                # produced. The downloadable manifest rides its own event and
                # cannot be persisted: Layer-1 chat storage is text-only.
                names = ", ".join(item["name"] for item in manifest["artifacts"])
                separator = "\n\n" if result_text else ""
                result_text = f"{result_text}{separator}Files produced: {names}"
            if result_text:
                for frame in _emit(result_text):
                    yield frame
            if manifest:
                yield TokenFrame(artifacts=manifest)
            yield TokenFrame(done=True, finish_reason="stop")
        finally:
            # Deadline hit, a poll error, or the SSE consumer disconnected
            # (GeneratorExit on aclose): the run may still be executing tools and
            # incurring cost/effects under Chat's name. Cancel it, best-effort.
            if run_id and not terminal and not handed_off:
                await self._cancel(run_id)


__all__ = ["ChatAgentDelegationExecutor", "is_chat_delegation_available"]
