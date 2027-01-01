"""Contract tests — the current message's attachments always win the budget.

The production bug this pins: ``resolve_message_attachments`` allocated the
image and text budgets walking the conversation FORWARDS, so in a long-running
thread the oldest attachments consumed the whole cap and the file the user had
just uploaded was evicted. The model answered as if no file had been attached,
while the resolver's own summary still read ``outcome=resolved images=6`` — the
totals looked healthy precisely because the wrong six survived.

Real production evidence (2026-07-26): a thread with 10 image refs logged four
``image_dropped_over_cap`` lines, and every one of them was at the END of the
traversal — i.e. the newest attachments, including the one being asked about.

The invariant: attachments belonging to ``messages[-1]`` (the message being
answered) are never dropped in favour of anything older.
"""

from __future__ import annotations

import logging

import pytest
from app.youtab_chat.attachments import _MAX_IMAGES, _MAX_TOTAL_TEXT_CHARS
from app.youtab_chat.schemas import ChatMessageOut, FileRef


def _msg(seq, file_ids, content="q"):
    return ChatMessageOut(
        id=f"m{seq}",
        thread_id="t1",
        sequence=seq,
        role="user",
        content=content,
        files=[FileRef(file_id=f) for f in file_ids],
    )


@pytest.fixture
def resolver(monkeypatch):
    """Wire a fake file store so every file_id resolves deterministically."""
    import app.youtab_chat.attachments as mod

    class _Session:
        def execute(self, _q, params):
            fid = params["file_id"]

            class _R:
                def first(self):
                    return (f"{fid}.png", "image/png", f"/nonexistent/{fid}", 100)

            return _R()

        def close(self):
            pass

    monkeypatch.setattr(mod, "SessionLocal", lambda: _Session())
    return mod


def _as_image(monkeypatch, mod):
    monkeypatch.setattr(
        mod,
        "extract_attachment",
        lambda **kw: type(
            "E",
            (),
            {
                "text": f"note for {kw['filename']}",
                "image_data_url": f"data:image/png;base64,{kw['filename']}",
            },
        )(),
    )


def test_ct_current_message_image_survives_a_saturated_history(resolver, monkeypatch):
    """The exact production scenario: history already exceeds the image cap."""
    _as_image(monkeypatch, resolver)
    history = [_msg(i, [f"old-{i}"]) for i in range(_MAX_IMAGES + 3)]
    current = _msg(99, ["FRESH-UPLOAD"])

    out = resolver.resolve_message_attachments([*history, current], tenant_id="t", user_id="u")

    kept = [u for m in out for u in getattr(m, "image_urls", [])]
    assert len(kept) <= _MAX_IMAGES, "cap must still be respected"
    assert any(
        "FRESH-UPLOAD" in u for u in kept
    ), "the just-uploaded image was evicted by older history — this is the bug"
    # And it must be attached to the current message, not smeared elsewhere.
    assert any("FRESH-UPLOAD" in u for u in getattr(out[-1], "image_urls", []))


def test_ct_multiple_current_images_all_survive(resolver, monkeypatch):
    """A current message with several attachments keeps all of them (to the cap)."""
    _as_image(monkeypatch, resolver)
    history = [_msg(i, [f"old-{i}"]) for i in range(10)]
    current = _msg(99, [f"NEW-{i}" for i in range(3)])

    out = resolver.resolve_message_attachments([*history, current], tenant_id="t", user_id="u")
    current_kept = getattr(out[-1], "image_urls", [])
    assert len(current_kept) == 3, "all current-message images should fit under the cap"


def test_ct_history_is_what_gets_dropped(resolver, monkeypatch, caplog):
    """Eviction must be attributable, and never touch the current message."""
    _as_image(monkeypatch, resolver)
    history = [_msg(i, [f"old-{i}"]) for i in range(_MAX_IMAGES + 4)]
    current = _msg(99, ["FRESH-UPLOAD"])

    with caplog.at_level(logging.WARNING):
        resolver.resolve_message_attachments([*history, current], tenant_id="t", user_id="u")

    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "outcome=image_dropped_over_cap" in blob
    assert "dropped_from_current_message=0" in blob, "a current-message image was evicted"
    # The escalation line must NOT fire — it marks a broken invariant.
    assert "current_message_image_evicted" not in blob
    # Dropped ids must all be historical.
    assert "FRESH-UPLOAD" not in blob.split("dropped_ids=")[-1]


def test_ct_current_message_text_survives_a_saturated_history(resolver, monkeypatch):
    """Same invariant for the text budget — a fresh PDF must not be starved."""
    big = "H" * (_MAX_TOTAL_TEXT_CHARS // 2)

    def _extract(**kw):
        name = kw["filename"]
        body = "FRESHDOC-BODY" if name.startswith("FRESH") else big
        return type("E", (), {"text": body, "image_data_url": None})()

    monkeypatch.setattr(resolver, "extract_attachment", _extract)

    history = [_msg(i, [f"old-{i}"]) for i in range(6)]  # ~3x the text budget
    current = _msg(99, ["FRESH-DOC"])

    out = resolver.resolve_message_attachments([*history, current], tenant_id="t", user_id="u")
    assert "FRESHDOC-BODY" in (
        out[-1].content or ""
    ), "the current message's document text was starved by older attachments"


def test_ct_short_conversation_is_unchanged(resolver, monkeypatch):
    """No behaviour change when nothing is near a cap — guards over-correction."""
    _as_image(monkeypatch, resolver)
    out = resolver.resolve_message_attachments(
        [_msg(1, ["a"]), _msg(2, ["b"])], tenant_id="t", user_id="u"
    )
    assert len(getattr(out[0], "image_urls", [])) == 1
    assert len(getattr(out[1], "image_urls", [])) == 1
