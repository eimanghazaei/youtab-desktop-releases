"""Pure R4 XLSX/PDF renderers, reused by the existing verified result writer.

No filesystem mutation, authority minting, network or tool execution. Native
export writes remain subject to the canonical effect/approval/sandbox gates.
"""
from __future__ import annotations

import io
import os
import re
import unicodedata
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

PDF_MAX_ROWS = 5000
_PLAIN_NUMBER = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?$")

class RenderRefused(ValueError):
    """The selected format cannot preserve the bounded supplied data."""

def cell_text(value: Any) -> str:
    """The exact text of one cell (same in every format)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, Decimal)):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _render_xlsx(t: dict) -> bytes:
    import xlsxwriter
    buf = io.BytesIO()
    book = xlsxwriter.Workbook(buf, {"in_memory": True, "strings_to_numbers": False,
                                     "strings_to_formulas": False, "strings_to_urls": False})
    created = datetime.fromisoformat(t["exported_at"].replace("Z", "+00:00")).replace(tzinfo=None)
    book.set_properties({"title": t["title"], "creator": "Simorgh", "created": created,
                         "comments": f"lang={t['lang']} kind={t['kind']} exported_at={t['exported_at']}"})
    sheet = book.add_worksheet("data")
    if t["lang"] == "fa":
        sheet.right_to_left()
    bold = book.add_format({"bold": True})
    for c, h in enumerate(t["headers"]):
        sheet.write_string(0, c, h, bold)
    for r, row in enumerate(t["rows"], start=1):
        for c, v in enumerate(row):
            if v is None:
                sheet.write_blank(r, c, None)
            else:
                sheet.write_string(r, c, cell_text(v))
    for c in range(len(t["headers"])):
        width = max([len(t["headers"][c])] + [len(cell_text(r[c])) for r in t["rows"][:500]])
        sheet.set_column(c, c, min(max(width + 2, 8), 60))
    book.close()
    return buf.getvalue()


# --------------------------------------------------------------------------- Persian shaping
# (isolated, final, initial, medial); right-joining letters have only the first two
_FORMS = {
    "\u0621": ("\ufe80",), "\u0622": ("\ufe81", "\ufe82"), "\u0623": ("\ufe83", "\ufe84"),
    "\u0624": ("\ufe85", "\ufe86"), "\u0625": ("\ufe87", "\ufe88"), "\u0626": ("\ufe89", "\ufe8a", "\ufe8b", "\ufe8c"),
    "\u0627": ("\ufe8d", "\ufe8e"), "\u0628": ("\ufe8f", "\ufe90", "\ufe91", "\ufe92"), "\u0629": ("\ufe93", "\ufe94"),
    "\u062a": ("\ufe95", "\ufe96", "\ufe97", "\ufe98"), "\u062b": ("\ufe99", "\ufe9a", "\ufe9b", "\ufe9c"),
    "\u062c": ("\ufe9d", "\ufe9e", "\ufe9f", "\ufea0"), "\u062d": ("\ufea1", "\ufea2", "\ufea3", "\ufea4"),
    "\u062e": ("\ufea5", "\ufea6", "\ufea7", "\ufea8"), "\u062f": ("\ufea9", "\ufeaa"), "\u0630": ("\ufeab", "\ufeac"),
    "\u0631": ("\ufead", "\ufeae"), "\u0632": ("\ufeaf", "\ufeb0"), "\u0633": ("\ufeb1", "\ufeb2", "\ufeb3", "\ufeb4"),
    "\u0634": ("\ufeb5", "\ufeb6", "\ufeb7", "\ufeb8"), "\u0635": ("\ufeb9", "\ufeba", "\ufebb", "\ufebc"),
    "\u0636": ("\ufebd", "\ufebe", "\ufebf", "\ufec0"), "\u0637": ("\ufec1", "\ufec2", "\ufec3", "\ufec4"),
    "\u0638": ("\ufec5", "\ufec6", "\ufec7", "\ufec8"), "\u0639": ("\ufec9", "\ufeca", "\ufecb", "\ufecc"),
    "\u063a": ("\ufecd", "\ufece", "\ufecf", "\ufed0"), "\u0641": ("\ufed1", "\ufed2", "\ufed3", "\ufed4"),
    "\u0642": ("\ufed5", "\ufed6", "\ufed7", "\ufed8"), "\u0643": ("\ufed9", "\ufeda", "\ufedb", "\ufedc"),
    "\u0644": ("\ufedd", "\ufede", "\ufedf", "\ufee0"), "\u0645": ("\ufee1", "\ufee2", "\ufee3", "\ufee4"),
    "\u0646": ("\ufee5", "\ufee6", "\ufee7", "\ufee8"), "\u0647": ("\ufee9", "\ufeea", "\ufeeb", "\ufeec"),
    "\u0648": ("\ufeed", "\ufeee"), "\u0649": ("\ufeef", "\ufef0"), "\u064a": ("\ufef1", "\ufef2", "\ufef3", "\ufef4"),
    "\u067e": ("\ufb56", "\ufb57", "\ufb58", "\ufb59"), "\u0686": ("\ufb7a", "\ufb7b", "\ufb7c", "\ufb7d"),
    "\u0698": ("\ufb8a", "\ufb8b"), "\u06a9": ("\ufb8e", "\ufb8f", "\ufb90", "\ufb91"),
    "\u06af": ("\ufb92", "\ufb93", "\ufb94", "\ufb95"), "\u06cc": ("\ufbfc", "\ufbfd", "\ufbfe", "\ufbff"),
}
_LAM_ALEF = {"\u0622": ("\ufef5", "\ufef6"), "\u0623": ("\ufef7", "\ufef8"),
             "\u0625": ("\ufef9", "\ufefa"), "\u0627": ("\ufefb", "\ufefc")}
_TATWEEL = "\u0640"
_ZWNJ = "\u200c"


def _transparent(ch: str) -> bool:
    return unicodedata.category(ch) == "Mn"


def _dual(ch: str) -> bool:
    return ch == _TATWEEL or len(_FORMS.get(ch, ())) == 4


def _joins(ch: str | None) -> bool:
    return ch is not None and (ch == _TATWEEL or len(_FORMS.get(ch, ())) >= 2)


def shape_rtl(text: str) -> str:
    """Logical-order text with Arabic-script letters replaced by their contextual presentation
    forms (lam-alef ligatures included). ZWNJ breaks the join and is dropped."""
    chars = list(text)
    n = len(chars)

    def neighbour(i: int, step: int) -> str | None:
        j = i + step
        while 0 <= j < n and _transparent(chars[j]):
            j += step
        return chars[j] if 0 <= j < n else None

    out: list[str] = []
    i = 0
    while i < n:
        ch = chars[i]
        if ch == _ZWNJ:
            i += 1
            continue
        forms = _FORMS.get(ch)
        if not forms:
            out.append(ch)
            i += 1
            continue
        prev = neighbour(i, -1)
        prev_joins = prev is not None and _dual(prev)
        nxt = neighbour(i, +1)
        if ch == "\u0644" and nxt in _LAM_ALEF:
            out.append(_LAM_ALEF[nxt][1 if prev_joins else 0])
            j = i + 1
            while j < n and _transparent(chars[j]):
                out.append(chars[j])
                j += 1
            i = j + 1
            continue
        next_joins = len(forms) == 4 and _joins(nxt)
        if len(forms) == 1:
            out.append(forms[0])
        elif prev_joins and next_joins:
            out.append(forms[3])
        elif prev_joins:
            out.append(forms[1])
        elif next_joins:
            out.append(forms[2])
        else:
            out.append(forms[0])
        i += 1
    return "".join(out)


def _strong(ch: str) -> str | None:
    """'R', 'L', 'N' (digits, laid out left to right) or None (neutral). Arabic-Indic / Persian
    digits are N; their decimal / thousands / percent signs (U+066A-066C) are number separators."""
    if ch.isdigit():
        return "N"
    o = ord(ch)
    if 0x066A <= o <= 0x066C:
        return None
    if 0x0590 <= o <= 0x08FF or 0xFB1D <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
        return "R"
    if ch.isalpha():
        return "L"
    return None


_MIRROR = str.maketrans("()[]{}<>«»", ")(][}{><»«")
_NUM_SEP = set(".,:/-\u066b\u066c%\u066a+")


def visual(text: str, rtl: bool | None = None) -> str:
    """One line in visual (left-to-right drawing) order. ``rtl`` = base direction; None takes the
    first strong letter. Runs of Latin letters / digits keep their order; Arabic-script runs are
    reversed and mirrored. A neutral sits with its neighbours when both sides agree, else with the base."""
    shaped = shape_rtl(text)
    if rtl is None:
        first = next((_strong(c) for c in shaped if _strong(c) in ("R", "L")), "L")
        rtl = first == "R"
    if not any(_strong(c) == "R" for c in shaped) and not rtl:
        return shaped
    kinds = [_strong(c) for c in shaped]
    n = len(shaped)
    levels: list[str] = []          # 'r' or 'l' per char
    for i, k in enumerate(kinds):
        if k == "R":
            levels.append("r")
        elif k in ("L", "N"):
            levels.append("l")
        else:
            prev = next((kinds[j] for j in range(i - 1, -1, -1) if kinds[j]), None)
            nxt = next((kinds[j] for j in range(i + 1, n) if kinds[j]), None)
            ltr_prev, ltr_next = prev in ("L", "N"), nxt in ("L", "N")
            if prev == "N" and nxt == "N" and shaped[i] in _NUM_SEP:
                levels.append("l")
            elif shaped[i] in "-+" and i + 1 < n and kinds[i + 1] == "N":      # a sign stays with its number
                levels.append("l")
            elif shaped[i] in "%\u066a" and i > 0 and kinds[i - 1] == "N":
                levels.append("l")
            elif ltr_prev and ltr_next:
                levels.append("l")
            elif prev == "R" and nxt == "R":
                levels.append("r")
            else:
                levels.append("r" if rtl else "l")
    runs: list[tuple[str, str]] = []
    for ch, lv in zip(shaped, levels):
        if runs and runs[-1][0] == lv:
            runs[-1] = (lv, runs[-1][1] + ch)
        else:
            runs.append((lv, ch))
    pieces = [(lv, s[::-1].translate(_MIRROR) if lv == "r" else s) for lv, s in runs]
    if rtl:
        pieces.reverse()
    return "".join(s for _, s in pieces)


# --------------------------------------------------------------------------- PDF
_FONT_CANDIDATES = (
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "tahoma.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeui.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arial.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
)
_PROBE = "".join(f for forms in _FORMS.values() for f in forms) + "".join(f for p in _LAM_ALEF.values() for f in p) \
    + "\u06f0\u06f9\u066b\u066c"
_font_name: str | None = None


def _font() -> str:
    """Register the first OS/repo TTF that has every presentation form used (no download)."""
    global _font_name
    if _font_name:
        return _font_name
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    extra = os.environ.get("SIMORGH_EXPORT_FONT")
    for path in ((extra,) if extra else ()) + _FONT_CANDIDATES:
        if not path or not Path(path).is_file():
            continue
        try:
            font = TTFont("SimorghExport", path)
        except Exception:  # noqa: BLE001 - unreadable font, try the next
            continue
        cmap = font.face.charToGlyph
        if all(ord(c) in cmap for c in _PROBE):
            pdfmetrics.registerFont(font)
            _font_name = "SimorghExport"
            return _font_name
    raise RenderRefused("export_pdf_font_unavailable")


def _wrap(text: str, width: float, font: str, size: float) -> list[str]:
    from reportlab.pdfbase.pdfmetrics import stringWidth
    lines: list[str] = []
    for para in text.split("\n"):
        line = ""
        for character in para:
            cand = line + character
            if line and stringWidth(shape_rtl(cand), font, size) > width:
                lines.append(line)
                line = character
            else:
                line = cand
        lines.append(line)
    return lines


def _render_pdf(t: dict) -> bytes:
    if len(t["rows"]) > PDF_MAX_ROWS:
        raise RenderRefused("export_pdf_too_many_rows")
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.platypus import SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.platypus.flowables import Flowable

    font, size = _font(), 8.5
    fa = t["lang"] == "fa"
    to_fa = (lambda s: s)
    if fa:
        _to_fa = lambda s: s.translate(str.maketrans("0123456789.,%", "۰۱۲۳۴۵۶۷۸۹٫٬٪"))
        to_fa = _to_fa
    ncol = len(t["headers"])
    page = landscape(A4) if ncol > 5 else A4
    avail = page[0] - 24 * mm

    def show(v: Any) -> str:
        text = cell_text(v)
        return text  # Exact source digits in every language; no rounding/conversion.

    body = [[show(v) for v in row] for row in t["rows"]]
    natural = [max([stringWidth(shape_rtl(t["headers"][c]), font, size + 0.5)]
                   + [stringWidth(shape_rtl(r[c]), font, size) for r in body[:300]]) + 8 for c in range(ncol)]
    total = sum(natural) or 1.0
    widths = [w if total <= avail else max(avail * w / total, 14 * mm) for w in natural]

    def cell(text: str, c: int) -> str:
        return "\n".join(visual(line, rtl=True if fa else None) for line in _wrap(text, widths[c] - 8, font, size))

    data = [[cell(h, c) for c, h in enumerate(t["headers"])]] + [[cell(v, c) for c, v in enumerate(r)] for r in body]
    if fa:
        data = [list(reversed(r)) for r in data]
        widths = list(reversed(widths))
    style = [("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), size),
             ("ALIGN", (0, 0), (-1, -1), "RIGHT" if fa else "LEFT"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee"))]
    for c in range(ncol):            # numbers right-aligned in either direction
        if body and all(_PLAIN_NUMBER.match(cell_text(r[c]) or "x") or r[c] in (None, "") for r in t["rows"]):
            cc = (ncol - 1 - c) if fa else c
            style.append(("ALIGN", (cc, 1), (cc, -1), "RIGHT"))

    class Line(Flowable):
        def __init__(self, text: str, fsize: float):
            super().__init__()
            self.text, self.fsize = text, fsize

        def wrap(self, aw, ah):
            self.aw = aw
            return aw, self.fsize * 1.5

        def draw(self):
            self.canv.setFont(font, self.fsize)
            line = visual(self.text, rtl=True if fa else None)
            if fa:
                self.canv.drawRightString(self.aw, 0, line)
            else:
                self.canv.drawString(0, 0, line)

    meta = (f"{'تاریخ خروجی' if fa else 'Exported at'}: {t['exported_at']}   "
            f"{'سطرها' if fa else 'Rows'}: {to_fa(str(len(t['rows']))) if fa else len(t['rows'])}")
    story = [Line(t["title"], 13), Line(meta, 8), Spacer(1, 4 * mm),
             Table(data, colWidths=widths, repeatRows=1, style=TableStyle(style))]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=page, leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm,
                            bottomMargin=12 * mm, title=t["title"], author="", creator="Simorgh",
                            subject=f"exported_at={t['exported_at']}", invariant=1)
    doc.build(story)
    return buf.getvalue()


def render_binary(fmt: str, table: dict) -> tuple[bytes, str]:
    """Return file bytes only. No path, URL, credentials or effect authority.

    Wide PDF tables become explicit row/field/value records so every source
    cell fits the page instead of silently overflowing beyond the paper edge.
    """
    if fmt not in ("xlsx", "pdf"):
        raise RenderRefused("export_format_unsupported")
    headers, rows = table["headers"], table["rows"]
    if not headers or len(headers) > 100 or len(rows) > 500:
        raise RenderRefused("export_table_bound_exceeded")
    if any(len(row) != len(headers) for row in rows):
        raise RenderRefused("export_row_width_mismatch")
    cells = [cell_text(v) for row in [headers, *rows] for v in row]
    if any(len(value) > 32767 or any(ord(c) < 32 and c not in "\t\n\r" for c in value)
           for value in cells):
        raise RenderRefused("export_cell_not_representable")
    layout = "grid"
    if fmt == "pdf":
        if sum(map(len, cells)) > 100000 or any(len(value) > 4096 for value in cells):
            raise RenderRefused("export_pdf_text_bound_exceeded")
        # A PDF number is display text; retain ASCII source digits in every
        # language, alongside its exact JSON/XLSX value, for audit readback.
        if len(headers) > 8:
            record_rows = [[str(i + 1), h, row[c]] for i, row in enumerate(rows)
                           for c, h in enumerate(headers)]
            if len(record_rows) > PDF_MAX_ROWS:
                raise RenderRefused("export_pdf_too_many_rows")
            table = {**table, "headers": ["row", "field", "value"], "rows": record_rows}
            layout = "record_fields"
    data = (_render_xlsx if fmt == "xlsx" else _render_pdf)(table)
    if len(data) > 2 * 1024 * 1024:
        raise RenderRefused("export_file_byte_bound_exceeded")
    return data, layout
