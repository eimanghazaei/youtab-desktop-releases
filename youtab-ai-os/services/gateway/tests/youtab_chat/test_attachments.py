"""Tests for attachment-content resolution into the model context.

Guards the fix for "the model never sees an uploaded file": the executor's
prompt builder reads ``message.content`` only, so file_id references must be
resolved to actual text and injected into content. Pure/stubbed — no real DB,
no executor; SessionLocal is monkeypatched. The resolver reads the host
``file_records`` table via a parameterised query (no host-model import, to keep
the youtab_chat module-boundary allowlist intact).
"""

from __future__ import annotations

from app.files.content_extraction import ExtractedContent, is_archive, scanned_pdf_note
from app.youtab_chat import attachments
from app.youtab_chat.schemas import ChatMessageOut, FileRef


def _msg(content, files=()):
    return ChatMessageOut(
        id="m1",
        thread_id="t1",
        sequence=0,
        role="user",
        content=content,
        files=list(files),
    )


class _StubResult:
    def __init__(self, row):
        self._row = row

    def first(self):
        return self._row


class _StubSession:
    """Row = (filename, content_type, storage_path, size_bytes) or None."""

    def __init__(self, row):
        self._row = row
        self.calls: list[dict] = []

    def execute(self, query, params=None):
        self.calls.append(params or {})
        return _StubResult(self._row)

    def close(self):
        pass


class _StubContextSession(_StubSession):
    """``classify_attachment_kinds`` opens the session as a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _write_real_zip(path):
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        z.writestr("app.py", "print('hi')")


def _write_real_tar(path):
    import io
    import tarfile

    data = b"print('hi')"
    with tarfile.open(path, "w") as t:
        info = tarfile.TarInfo(name="app.py")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))


def test_is_archive_requires_valid_structure(tmp_path):
    # A real zip (central directory intact) is an archive.
    real_zip = tmp_path / "real.zip"
    _write_real_zip(real_zip)
    assert is_archive("application/zip", "real.zip", storage_path=str(real_zip))

    # A real tar (checksum intact) is an archive.
    real_tar = tmp_path / "real.tar"
    _write_real_tar(real_tar)
    assert is_archive("application/x-tar", "real.tar", storage_path=str(real_tar))

    # A renamed text file must NOT count, even with a spoofed MIME.
    fake = tmp_path / "fake.zip"
    fake.write_text("just text, not a zip")
    assert not is_archive("application/zip", "fake.zip", storage_path=str(fake))

    # A fake magic prefix with no central directory is not a valid zip.
    bogus = tmp_path / "bogus.zip"
    bogus.write_bytes(b"PK\x03\x04" + b"\x00" * 100)
    assert not is_archive("application/zip", "bogus.zip", storage_path=str(bogus))

    # No readable path -> fail closed.
    assert not is_archive("application/zip", "x.zip")
    assert not is_archive(None, None)


def test_is_archive_rejects_compressed_tar(tmp_path):
    """A gzip/bzip2/xz tar must not be opened: it fails closed to document."""
    import gzip

    raw_tar = tmp_path / "raw.tar"
    _write_real_tar(raw_tar)
    # Rename a gzip-compressed tar to a plain .tar name to spoof the hint.
    gz = tmp_path / "bundle.tar"
    with open(raw_tar, "rb") as src, gzip.open(gz, "wb") as dst:
        dst.write(src.read())
    assert not is_archive("application/x-tar", "bundle.tar", storage_path=str(gz))


def test_classify_attachment_kinds_flags_archive_not_document(monkeypatch, tmp_path):
    z = tmp_path / "proj.zip"
    _write_real_zip(z)
    row = ("proj.zip", "application/zip", str(z), 100)
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubContextSession(row))

    has_image, has_document, has_archive = attachments.classify_attachment_kinds(
        ["f1"], tenant_id="t", user_id="u"
    )
    assert (has_image, has_document, has_archive) == (False, False, True)


def test_classify_attachment_kinds_renamed_text_is_document_not_archive(monkeypatch, tmp_path):
    """The cost-control gate: a .zip name is not enough to reach Alpha."""
    f = tmp_path / "notes.zip"
    f.write_text("hello, not really a zip")
    row = ("notes.zip", "application/zip", str(f), 21)
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubContextSession(row))

    has_image, has_document, has_archive = attachments.classify_attachment_kinds(
        ["f1"], tenant_id="t", user_id="u"
    )
    assert (has_image, has_document, has_archive) == (False, True, False)


def test_resolves_text_file_into_message_content(tmp_path, monkeypatch):
    p = tmp_path / "secret.txt"
    p.write_text("UNIQUE-FACT-42 lives here")
    row = ("secret.txt", "text/plain", str(p), 25)
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubSession(row))

    out = attachments.resolve_message_attachments(
        [_msg("what does the file say?", [FileRef(file_id="f1")])],
        tenant_id="_t",
        user_id="u",
    )
    content = out[0].content
    assert "UNIQUE-FACT-42 lives here" in content  # file bytes reached the prompt
    assert "what does the file say?" in content  # original text preserved
    assert "secret.txt" in content  # file announced by name


def test_message_without_files_never_touches_db(monkeypatch):
    def _boom():
        raise AssertionError("SessionLocal opened for a message with no files")

    monkeypatch.setattr(attachments, "SessionLocal", _boom)

    out = attachments.resolve_message_attachments([_msg("hello", [])], tenant_id="_t", user_id="u")
    assert out[0].content == "hello"


def test_foreign_or_missing_file_is_not_leaked(monkeypatch):
    # Query returns None (file not owned by this tenant/user) → a note, no bytes.
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubSession(None))
    out = attachments.resolve_message_attachments(
        [_msg("read it", [FileRef(file_id="foreign")])],
        tenant_id="_t",
        user_id="u",
    )
    assert "not found or not accessible" in out[0].content


def test_query_is_scoped_to_tenant_and_owner(tmp_path, monkeypatch):
    """The file lookup must bind BOTH tenant_id AND user_id (A01 scoping)."""
    p = tmp_path / "d.txt"
    p.write_text("x")
    session = _StubSession(("d.txt", "text/plain", str(p), 1))
    monkeypatch.setattr(attachments, "SessionLocal", lambda: session)

    attachments.resolve_message_attachments(
        [_msg("q", [FileRef(file_id="f1")])],
        tenant_id="_t",
        user_id="u",
    )
    assert session.calls, "query was not executed"
    params = session.calls[0]
    assert params.get("tenant_id") == "_t"
    assert params.get("user_id") == "u"
    assert params.get("file_id") == "f1"


def test_image_is_carried_as_vision_data_url(tmp_path, monkeypatch):
    """An image attachment is carried to the model as a ``data:`` URL on
    ``image_urls`` (for a vision executor), and announced by name in content —
    NOT decoded into the text prompt."""
    p = tmp_path / "pic.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nrealish-bytes")
    row = ("pic.png", "image/png", str(p), 20)
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubSession(row))
    out = attachments.resolve_message_attachments(
        [_msg("what's in the image?", [FileRef(file_id="img")])],
        tenant_id="_t",
        user_id="u",
    )
    assert len(out[0].image_urls) == 1
    assert out[0].image_urls[0].startswith("data:image/png;base64,")
    assert "pic.png" in out[0].content  # announced by name
    assert "what's in the image?" in out[0].content  # user text preserved


def test_image_urls_default_empty_for_text_only_message(tmp_path, monkeypatch):
    """A text attachment leaves ``image_urls`` empty (plain executor path)."""
    p = tmp_path / "notes.txt"
    p.write_text("just text")
    monkeypatch.setattr(
        attachments, "SessionLocal", lambda: _StubSession(("notes.txt", "text/plain", str(p), 9))
    )
    out = attachments.resolve_message_attachments(
        [_msg("summarize", [FileRef(file_id="f1")])], tenant_id="_t", user_id="u"
    )
    assert out[0].image_urls == []
    assert "just text" in out[0].content


def test_db_error_degrades_to_unchanged_messages(monkeypatch):
    """A file-store DB error (e.g. the ``file_records`` table not present in a
    given deployment/test context) must NOT turn the chat request into a 500.

    The resolver falls back to the id-only Layer-1 behavior: messages are
    returned unchanged, with no note injected and no exception raised. Guards
    the regression where the resolver's query crashed the mock-DB acceptance
    smoke (``no such table: file_records``)."""
    from sqlalchemy.exc import SQLAlchemyError

    class _BoomSession:
        def execute(self, *args, **kwargs):
            raise SQLAlchemyError("no such table: file_records")

        def close(self):
            pass

    monkeypatch.setattr(attachments, "SessionLocal", lambda: _BoomSession())
    out = attachments.resolve_message_attachments(
        [_msg("what does the file say?", [FileRef(file_id="f1")])],
        tenant_id="_t",
        user_id="u",
    )
    assert out[0].content == "what does the file say?"  # unchanged, no crash


# ---------------------------------------------------------------------------
# OCR fallback injection (2026-09-29). When the document-understanding service
# is configured, a scanned/image-only file is read into text via MinerU and that
# text is injected into content. The seams (is_ocr_configured / ocr_markdown)
# are stubbed so these tests never touch the network or the real service.
# ---------------------------------------------------------------------------


def _stub_ocr(monkeypatch, *, configured, extracted, ocr_text):
    """Stub the OCR seams and content extraction for one file."""
    monkeypatch.setattr(attachments, "is_ocr_configured", lambda: configured)
    monkeypatch.setattr(attachments, "extract_attachment", lambda **_k: extracted)
    calls = {"n": 0}

    def _ocr(**_k):
        calls["n"] += 1
        return ocr_text

    monkeypatch.setattr(attachments, "ocr_markdown", _ocr)
    return calls


def test_scanned_pdf_is_ocred_into_content_when_configured(tmp_path, monkeypatch):
    row = ("scan.pdf", "application/pdf", str(tmp_path / "scan.pdf"), 1234)
    (tmp_path / "scan.pdf").write_bytes(b"%PDF-1.4 scanned")
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubSession(row))
    calls = _stub_ocr(
        monkeypatch,
        configured=True,
        extracted=ExtractedContent(text=scanned_pdf_note("scan.pdf")),
        ocr_text="OCR_TABLE_ROWS",
    )
    out = attachments.resolve_message_attachments(
        [_msg("read the invoice", [FileRef(file_id="f1")])], tenant_id="_t", user_id="u"
    )
    assert calls["n"] == 1
    assert "OCR_TABLE_ROWS" in out[0].content
    assert "no extractable text" not in out[0].content  # the note was replaced


def test_image_ocr_text_added_but_vision_data_url_preserved(tmp_path, monkeypatch):
    """Non-degradation: OCR text is ADDED; the image data-URL still reaches a
    vision executor so multimodality is not reduced (ADR capability gate)."""
    row = ("chart.png", "image/png", str(tmp_path / "chart.png"), 999)
    (tmp_path / "chart.png").write_bytes(b"\x89PNG realish")
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubSession(row))
    _stub_ocr(
        monkeypatch,
        configured=True,
        extracted=ExtractedContent(
            text="[Image attached: chart.png]", image_data_url="data:image/png;base64,AAA"
        ),
        ocr_text="CHART_OCR_TEXT",
    )
    out = attachments.resolve_message_attachments(
        [_msg("explain this chart", [FileRef(file_id="img")])], tenant_id="_t", user_id="u"
    )
    assert "CHART_OCR_TEXT" in out[0].content
    assert list(out[0].image_urls) == ["data:image/png;base64,AAA"]


def test_no_ocr_when_unconfigured(tmp_path, monkeypatch):
    row = ("scan.pdf", "application/pdf", str(tmp_path / "scan.pdf"), 1234)
    (tmp_path / "scan.pdf").write_bytes(b"%PDF-1.4 scanned")
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubSession(row))
    calls = _stub_ocr(
        monkeypatch,
        configured=False,
        extracted=ExtractedContent(text=scanned_pdf_note("scan.pdf")),
        ocr_text="SHOULD_NOT_APPEAR",
    )
    out = attachments.resolve_message_attachments(
        [_msg("read it", [FileRef(file_id="f1")])], tenant_id="_t", user_id="u"
    )
    assert calls["n"] == 0
    assert "SHOULD_NOT_APPEAR" not in out[0].content
    assert "no extractable text" in out[0].content  # legacy note preserved


def test_native_text_file_is_not_ocred(tmp_path, monkeypatch):
    """A text-bearing file already has a text layer — OCR must not run."""
    row = (
        "notes.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        str(tmp_path / "notes.docx"),
        500,
    )
    (tmp_path / "notes.docx").write_bytes(b"PK docx")
    monkeypatch.setattr(attachments, "SessionLocal", lambda: _StubSession(row))
    calls = _stub_ocr(
        monkeypatch,
        configured=True,
        extracted=ExtractedContent(text="real docx text"),
        ocr_text="SHOULD_NOT_APPEAR",
    )
    out = attachments.resolve_message_attachments(
        [_msg("summarize", [FileRef(file_id="f1")])], tenant_id="_t", user_id="u"
    )
    assert calls["n"] == 0
    assert "real docx text" in out[0].content
