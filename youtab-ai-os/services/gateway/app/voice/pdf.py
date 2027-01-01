"""Voicemail transcript → PDF / HTML.

Pure text layout with reportlab. Every field is XML-escaped before it reaches
reportlab's mini-HTML, so a transcript containing ``<``, ``>`` or ``&`` cannot
break the document or inject markup (OWASP A03).
"""

from __future__ import annotations

from html import escape
from io import BytesIO
from typing import Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _line(text: Any) -> str:
    return escape(str(text or ""))


def build_voicemail_pdf(report: dict[str, Any]) -> bytes:
    """Render a conversation report as a PDF of the transcript turns."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="Youtab Voicemail",
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Youtab AI — Voicemail", styles["Title"]),
        Paragraph(
            f"From {_line(report.get('from_number'))} · "
            f"To {_line(report.get('to_number'))} · "
            f"{_line(report.get('started_at'))}",
            styles["Normal"],
        ),
        Paragraph(
            f"Disposition: {_line(report.get('disposition'))} · "
            f"Duration: {_line(report.get('duration_seconds'))}s",
            styles["Normal"],
        ),
        Spacer(1, 0.25 * inch),
    ]

    turns = report.get("turns") or []
    if turns:
        for turn in turns:
            caller = (turn.get("callee") or "").strip()
            agent = (turn.get("agent") or "").strip()
            if caller:
                story.append(Paragraph(f"<b>Caller:</b> {_line(caller)}", styles["Normal"]))
            if agent:
                story.append(Paragraph(f"<b>Agent:</b> {_line(agent)}", styles["Normal"]))
            story.append(Spacer(1, 8))
    else:
        transcript = report.get("transcription") or report.get("summary") or "(no transcript)"
        story.append(Paragraph(_line(transcript), styles["Normal"]))

    doc.build(story)
    return buf.getvalue()


def build_voicemail_html(report: dict[str, Any]) -> str:
    """Render the same report as a minimal HTML email body."""
    rows: list[str] = [
        "<h2>Youtab AI — Voicemail</h2>",
        (
            f"<p><strong>From:</strong> {_line(report.get('from_number'))} · "
            f"<strong>To:</strong> {_line(report.get('to_number'))} · "
            f"{_line(report.get('started_at'))}</p>"
        ),
    ]
    turns = report.get("turns") or []
    if turns:
        rows.append("<hr/>")
        for turn in turns:
            caller = (turn.get("callee") or "").strip()
            agent = (turn.get("agent") or "").strip()
            if caller:
                rows.append(f"<p><strong>Caller:</strong> {_line(caller)}</p>")
            if agent:
                rows.append(f"<p><strong>Agent:</strong> {_line(agent)}</p>")
    else:
        transcript = report.get("transcription") or report.get("summary") or "(no transcript)"
        rows.append(f"<p>{_line(transcript)}</p>")
    rows.append("<p style='color:#888;font-size:12px'>A PDF of this transcript is attached.</p>")
    return "\n".join(rows)
