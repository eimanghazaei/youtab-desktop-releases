"""Contract tests — structural-only attachment diagnostics.

Every degradation path in ``attachments.py`` is silent by construction: it
returns the messages unchanged or substitutes a short note, so a user seeing
"the model ignored my file" cannot tell whether

  * the client never sent file_ids,
  * the file store was unreachable,
  * the row was not visible to this (tenant, user),
  * extraction produced no text, or
  * the content was truncated past a budget.

These tests pin that each of those emits a DISTINCT, machine-greppable outcome,
and — because the whole point is to make production debuggable without a new
data-exposure surface — that the emitted records carry no file content,
no prompt text, and no filenames (OWASP A09).
"""

from __future__ import annotations

import logging

import pytest
from app.core.brand_lint import find_brand_leaks
from app.youtab_chat.attachments import resolve_message_attachments
from app.youtab_chat.schemas import ChatMessageOut, FileRef

_SENSITIVE_BODY = "SUPERSECRETCONTENTthatmustneverbelogged"
_SENSITIVE_FILENAME = "my-confidential-quarterly-report.pdf"


def _msg(files=(), content="hello"):
    return ChatMessageOut(
        id="m1",
        thread_id="t1",
        sequence=1,
        role="user",
        content=content,
        files=list(files),
    )


def _outcomes(caplog):
    """Extract the outcome= token from every attachment_diag record."""
    out = []
    for rec in caplog.records:
        msg = rec.getMessage()
        if "attachment_diag" not in msg:
            continue
        for tok in msg.split():
            if tok.startswith("outcome="):
                out.append(tok.split("=", 1)[1])
    return out


def test_ct_no_file_refs_is_reported_distinctly(caplog):
    """The 'client never sent file_ids' case — a different bug, different repo."""
    with caplog.at_level(logging.INFO):
        result = resolve_message_attachments([_msg()], tenant_id="t", user_id="u")
    assert len(result) == 1
    assert "no_file_refs" in _outcomes(caplog)


def test_ct_session_unavailable_is_reported_not_silent(monkeypatch, caplog):
    """Silent path #1: file store unreachable -> messages returned unchanged."""
    import app.youtab_chat.attachments as mod
    from sqlalchemy.exc import SQLAlchemyError

    def _boom():
        raise SQLAlchemyError("no db")

    monkeypatch.setattr(mod, "SessionLocal", _boom)
    with caplog.at_level(logging.INFO):
        result = resolve_message_attachments(
            [_msg(files=[FileRef(file_id="f1")])], tenant_id="t", user_id="u"
        )
    # Behaviour is unchanged — degrade, never 500 the chat request.
    assert result[0].content == "hello"
    # ...but it is no longer invisible.
    assert "session_unavailable" in _outcomes(caplog)


def test_ct_row_not_visible_is_reported(monkeypatch, caplog):
    """A forged/foreign/absent file_id must be attributable to lookup, not extraction."""
    import app.youtab_chat.attachments as mod

    class _Session:
        def execute(self, *a, **k):
            class _R:
                def first(self):
                    return None

            return _R()

        def close(self):
            pass

    monkeypatch.setattr(mod, "SessionLocal", lambda: _Session())
    with caplog.at_level(logging.INFO):
        resolve_message_attachments(
            [_msg(files=[FileRef(file_id="f1")])], tenant_id="t", user_id="u"
        )
    assert "row_not_visible" in _outcomes(caplog)


def test_ct_diagnostics_never_log_content_or_filename(monkeypatch, caplog):
    """A09: the diagnostic must not become a new data-exposure surface."""
    import app.youtab_chat.attachments as mod

    class _Session:
        def execute(self, *a, **k):
            class _R:
                def first(self):
                    return (_SENSITIVE_FILENAME, "application/pdf", "unused/storage/path.pdf", 123)

            return _R()

        def close(self):
            pass

    monkeypatch.setattr(mod, "SessionLocal", lambda: _Session())
    monkeypatch.setattr(
        mod,
        "extract_attachment",
        lambda **kw: type("E", (), {"text": _SENSITIVE_BODY, "image_data_url": None})(),
    )
    with caplog.at_level(logging.INFO):
        resolve_message_attachments(
            [_msg(files=[FileRef(file_id="f1")], content="my private question")],
            tenant_id="t",
            user_id="u",
        )
    blob = "\n".join(r.getMessage() for r in caplog.records if "attachment_diag" in r.getMessage())
    assert blob, "expected diagnostics to be emitted"
    assert _SENSITIVE_BODY not in blob, "file content leaked into the log"
    assert _SENSITIVE_FILENAME not in blob, "filename leaked into the log"
    assert "my private question" not in blob, "prompt text leaked into the log"
    # It must still be useful: the length is what proves survival.
    assert f"text_chars={len(_SENSITIVE_BODY)}" in blob
    # And it must not leak a substrate name either (ADR-0020 L1).
    assert find_brand_leaks(blob) == []


def test_ct_payload_shape_is_measured_at_the_wire():
    """The last hop: what the executor actually assembles, counts only."""
    from app.youtab_chat.executors.ollama import OllamaExecutor

    records = []

    class _Cap(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("app.youtab_chat.executors.openai_compat")
    handler = _Cap()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        OllamaExecutor._log_payload_shape(
            [
                {"role": "user", "content": "abcd"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "xy"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    ],
                },
            ]
        )
    finally:
        logger.removeHandler(handler)

    line = next(r for r in records if "stage=payload" in r)
    assert "messages=2" in line
    assert "text_chars=6" in line  # 4 + 2, image url NOT counted as text
    assert "image_parts=1" in line
    # The data URL itself must never be echoed.
    assert "base64" not in line


def test_ct_diagnostics_survive_an_unconfigured_root_logger(monkeypatch):
    """The regression that made v1 of this diagnostic useless in production.

    The gateway installs no logging config and runs bare uvicorn, so the root
    logger sits at WARNING with Python's handler-of-last-resort. Anything below
    WARNING is discarded before it reaches stderr — the lines existed in the
    source and produced an empty `docker logs | grep` against a real failure.

    Pins that every attachment_diag emission is at a level that actually
    escapes that setup, so a future edit back to log.info() fails here rather
    than silently during the next incident.
    """
    import app.youtab_chat.attachments as mod

    emitted: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            emitted.append(record)

    handler = _Capture(level=logging.NOTSET)
    for name in ("app.youtab_chat.attachments", "app.youtab_chat.executors.openai_compat"):
        logger = logging.getLogger(name)
        logger.addHandler(handler)
        logger.setLevel(logging.NOTSET)  # inherit, exactly as production does

    monkeypatch.setattr(mod, "SessionLocal", lambda: (_ for _ in ()).throw(Exception("x")))
    try:
        # A turn with no refs — the outcome most likely to be the root cause,
        # and the one that was invisible at INFO.
        resolve_message_attachments([_msg()], tenant_id="t", user_id="u")
    finally:
        for name in ("app.youtab_chat.attachments", "app.youtab_chat.executors.openai_compat"):
            logging.getLogger(name).removeHandler(handler)

    diag = [r for r in emitted if "attachment_diag" in r.getMessage()]
    assert diag, "no attachment_diag record emitted at all"
    below = [r for r in diag if r.levelno < logging.WARNING]
    assert not below, (
        "these attachment_diag records are below WARNING and would be dropped "
        f"in production: {[r.getMessage() for r in below]}"
    )


@pytest.mark.parametrize(
    "outcome",
    [
        "no_file_refs",
        "session_unavailable",
        "row_not_visible",
        "db_error_mid_resolution",
        "refs_present_but_no_content",
        "text_truncated",
        "image_dropped_over_cap",
        "resolved",
    ],
)
def test_ct_every_outcome_token_is_declared_in_source(outcome):
    """Guards the grep contract: ops greps these tokens, so they must exist."""
    import pathlib

    import app.youtab_chat.attachments as mod

    src = pathlib.Path(mod.__file__).read_text(encoding="utf-8")
    assert f"outcome={outcome}" in src
