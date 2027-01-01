"""Voicemail transcript → PDF / HTML rendering."""

from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader

from app.voice.pdf import build_voicemail_html, build_voicemail_pdf


def _report():
    return {
        "call_id": "c1",
        "from_number": "+1555",
        "to_number": "+3197",
        "started_at": "2026-08-14T00:00:00+00:00",
        "disposition": "completed",
        "duration_seconds": 42,
        "turns": [
            {
                "callee": "Hello, I want to talk to Eiman Ghazaei",
                "agent": "Eiman is busy now, I help you.",
            }
        ],
    }


def test_build_voicemail_pdf_is_a_valid_pdf():
    pdf = build_voicemail_pdf(_report())
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 100


def test_build_voicemail_pdf_contains_transcript():
    pdf = build_voicemail_pdf(_report())
    reader = PdfReader(BytesIO(pdf))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Eiman is busy now, I help you." in text
    assert "I want to talk to Eiman Ghazaei" in text


def test_build_voicemail_pdf_escapes_markup():
    report = _report()
    report["turns"] = [{"callee": "<script>alert(1)</script>", "agent": "a & b < c > d"}]
    pdf = build_voicemail_pdf(report)  # must not raise on unescaped markup
    assert pdf.startswith(b"%PDF")


def test_build_voicemail_html_escapes_markup():
    report = _report()
    report["turns"] = [{"callee": "<script>alert(1)</script>", "agent": "hello"}]
    html = build_voicemail_html(report)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_build_voicemail_html_falls_back_to_transcription():
    report = _report()
    report["turns"] = []
    report["transcription"] = "a plain transcript"
    html = build_voicemail_html(report)
    assert "a plain transcript" in html
