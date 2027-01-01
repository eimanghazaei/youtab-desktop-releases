"""Extract model-ready content from an uploaded file.

Turns a stored upload into either (a) text to inject into the prompt, or
(b) a base64 ``data:`` image URL for a vision-capable executor — so the
model actually reads the file, across formats and languages:

* **Images** (jpg/png/gif/webp/bmp/tiff…) → a ``data:`` URL carried to a
  vision model. Oversized photos are downscaled (Pillow) so inference stays
  within latency/size limits; the bytes themselves are never decoded into
  the text prompt.
* **PDF** → text via :mod:`pypdf` (pure-Python; text-bearing PDFs).
* **DOCX / XLSX / PPTX** → text via the stdlib (Office files are ZIP-of-XML);
  no third-party dependency.
* **Plain text / code / markup** → UTF-8 (BOM-tolerant) decode. Unicode
  throughout, so non-English content is preserved verbatim.

This module lives OUTSIDE ``app/youtab_chat/`` on purpose: it imports heavier
libraries (Pillow, pypdf) and stdlib modules (base64, zipfile, xml) that the
operator-locked youtab_chat module-boundary allowlist does not permit. The
chat layer consumes it through the single ``ALLOWED_APP_SUBSTRATE`` entry
``app.files.content_extraction``.

Every extractor is best-effort and defensive: a read/parse failure returns a
short human-readable note, never a stack trace, path, or partial bytes.
"""

from __future__ import annotations

import base64
import io
import re
from decimal import Decimal, InvalidOperation
import os
import struct
import tarfile
import zipfile
from dataclasses import dataclass

# Office files are user-uploaded (untrusted) XML — parse with defusedxml so a
# malicious DOCX/XLSX cannot trigger entity-expansion / XXE (billion-laughs).
from defusedxml.ElementTree import fromstring as _xml_fromstring

from app.files.delimited_data import decode_delimited

# Per-file cap on injected TEXT so one attachment cannot blow the context
# window. The caller applies a separate cross-attachment total budget.
MAX_TEXT_CHARS: int = 20000

# Images larger than this (encoded bytes) are downscaled before carriage so a
# multi-MB phone photo does not balloon the request or stall vision inference.
_IMAGE_MAX_BYTES: int = 3_000_000
MAX_MODEL_IMAGE_BYTES = _IMAGE_MAX_BYTES  # Shared inline-carriage bound; keep existing resize policy.
_IMAGE_MAX_EDGE: int = 1536  # px; longest edge after downscale

_TEXT_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/json",
        "application/xml",
        "application/yaml",
        "application/x-yaml",
        "application/javascript",
        "application/x-ndjson",
        "application/sql",
        "application/csv",
        "application/toml",
    }
)
_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".tsv",
        ".json",
        ".xml",
        ".yaml",
        ".yml",
        ".log",
        ".ini",
        ".toml",
        ".cfg",
        ".conf",
        ".env",
        ".sql",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".html",
        ".htm",
        ".css",
        ".sh",
        ".rb",
        ".go",
        ".rs",
        ".java",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".rst",
    }
)
_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
)

# Office Open XML content types → the ZIP member(s) that hold the text.
_DOCX_CT = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_XLSX_CT = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_PPTX_CT = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


@dataclass(frozen=True)
class ExtractedContent:
    """Result of turning one stored file into model-ready content.

    Exactly one of ``text`` / ``image_data_url`` carries the substance;
    ``text`` may also hold a short note (e.g. an announcement for an image,
    or an "unreadable" message) alongside or instead of the payload.
    """

    text: str | None = None
    image_data_url: str | None = None


def _ext(filename: str | None) -> str:
    return os.path.splitext(filename or "")[1].lower()


def _norm_ct(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def is_text_like(content_type: str | None, filename: str | None) -> bool:
    ct = _norm_ct(content_type)
    if ct.startswith("text/"):
        return True
    if ct in _TEXT_CONTENT_TYPES:
        return True
    return _ext(filename) in _TEXT_EXTENSIONS


def is_image(content_type: str | None, filename: str | None) -> bool:
    return _norm_ct(content_type).startswith("image/") or _ext(filename) in _IMAGE_EXTENSIONS


# Archive bundles are the owner's "huge work" signal: a zip/tar project routes
# to the top of the ladder, not to the document engine. Only formats that can
# be validated WITHOUT decompressing the payload count — zip (central
# directory read) and UNCOMPRESSED tar (header read). Compressed tar
# (.tar.gz/.tgz/bzip2/xz) is deliberately rejected: bounded streaming
# decompression is not implemented, so it fails closed to "document" rather
# than opening a decompression-bomb vector on the routing path.
_ARCHIVE_EXTENSIONS: frozenset[str] = frozenset({".zip", ".tar"})
_ARCHIVE_MIME_PREFIXES: tuple[str, ...] = (
    "application/zip",
    "application/x-zip",
    "application/x-tar",
)
# Stored (compressed) size ceiling, member-count ceiling, and declared
# uncompressed-total ceiling. A chat "project bundle" that exceeds these is
# not validated as an archive (it fails closed to "document").
_ARCHIVE_MAX_COMPRESSED_BYTES: int = 20 * 1024 * 1024
_ARCHIVE_MAX_MEMBERS: int = 10_000
_ARCHIVE_MAX_UNCOMPRESSED_BYTES: int = 100 * 1024 * 1024


def _zip_eocd(path: str) -> tuple[int, int] | None:
    """Return ``(total_entry_count, central_dir_size)`` from the ZIP EOCD.

    ``zipfile.ZipFile`` parses the whole central directory and constructs every
    ``ZipInfo`` before the caller can inspect the count, so a 20 MiB zip of
    hundreds of thousands of tiny entries would allocate them all first. The
    EOCD (``PK\\x05\\x06``) records the total entry count and the central
    directory size without touching any entry, so the caps are enforced up
    front. Returns ``None`` when the EOCD cannot be read cheaply (truncated or
    missing) — the caller then falls back to the post-construction caps.
    """
    try:
        size = os.path.getsize(path)
        if size < 22:
            return None
        with open(path, "rb") as handle:
            # EOCD is the last 22 bytes, preceded by a <=64 KiB comment.
            handle.seek(max(0, size - 22 - 65536))
            tail = handle.read(22 + 65536)
        idx = tail.rfind(b"PK\x05\x06")
        if idx == -1:
            return None
        eocd = tail[idx : idx + 22]
        if len(eocd) < 22:
            return None
        total = struct.unpack("<H", eocd[10:12])[0]
        cd_size = struct.unpack("<I", eocd[12:16])[0]
        return total, cd_size
    except (OSError, struct.error):
        return None


#: Minimum size of one central-directory record (46 fixed bytes, zero-length
#: name/extra/comment). ``central_dir_size`` is therefore a hard lower bound on
#: the record count, so a forged EOCD entry count cannot hide a huge directory.
_ZIP_CD_RECORD_MIN_BYTES: int = 46


def is_archive(
    content_type: str | None,
    filename: str | None,
    *,
    storage_path: str | None = None,
) -> bool:
    """True when the attachment is a STRUCTURALLY VALID, BOUNDED zip/tar project.

    Filename/MIME are only a hint: a user can rename a text file to ``x.zip``
    or spoof the MIME, and that must not be allowed to buy the premium tier.
    The stdlib parsers are the authority, but never in a way that decompresses
    the payload: the ZIP central directory is read (``infolist``, no member
    decompression) and only an UNCOMPRESSED tar is opened (``r:`` mode, so a
    gzip/bzip2/xz stream is refused before anything is decompressed). Stored
    size, member count and declared uncompressed total are all capped. Without
    a readable path the call fails closed toward "not an archive".
    """
    name = (filename or "").lower()
    hinted = any(name.endswith(ext) for ext in _ARCHIVE_EXTENSIONS) or _norm_ct(
        content_type
    ).startswith(_ARCHIVE_MIME_PREFIXES)
    if not hinted or not storage_path:
        return False

    try:
        stored = os.path.getsize(storage_path)
    except OSError:
        return False
    if stored > _ARCHIVE_MAX_COMPRESSED_BYTES:
        return False

    # Enforce the member cap BEFORE constructing ZipFile, which otherwise
    # allocates a ZipInfo for every central-directory entry first. The EOCD
    # entry count is checked, and the central-directory size is a hard lower
    # bound on the record count, so a forged entry count cannot hide a huge
    # directory behind a small number.
    eocd = _zip_eocd(storage_path)
    if eocd is not None:
        total, cd_size = eocd
        if total > _ARCHIVE_MAX_MEMBERS:
            return False
        if cd_size > _ARCHIVE_MAX_MEMBERS * _ZIP_CD_RECORD_MIN_BYTES:
            return False

    try:
        with zipfile.ZipFile(storage_path) as zf:
            infos = zf.infolist()
            if not infos or len(infos) > _ARCHIVE_MAX_MEMBERS:
                return False
            return sum(info.file_size for info in infos) <= _ARCHIVE_MAX_UNCOMPRESSED_BYTES
    except (zipfile.BadZipFile, OSError):
        pass

    try:
        # ``r:`` is uncompressed-only: a compressed tar raises before any
        # member data is decompressed, so a gzip/bzip2/xz bomb cannot run here.
        # Iterate one header at a time and stop at the cap, rather than
        # building the whole member list first.
        with tarfile.open(storage_path, "r:") as tf:
            count = 0
            total = 0
            for member in tf:
                count += 1
                if count > _ARCHIVE_MAX_MEMBERS:
                    return False
                total += getattr(member, "size", 0)
                if total > _ARCHIVE_MAX_UNCOMPRESSED_BYTES:
                    return False
            return count > 0
    except (tarfile.TarError, OSError):
        return False


def _cap(text: str) -> str:
    if len(text) > MAX_TEXT_CHARS:
        return text[:MAX_TEXT_CHARS] + "\n…[truncated]"
    return text


def _decode_text(path: str, *, delimited: bool = False) -> str:
    with open(path, "rb") as handle:
        raw = handle.read(MAX_TEXT_CHARS * 4 + 16)
    if delimited:
        # A capped prefix may end in the middle of a UTF-8 character.
        if len(raw) < MAX_TEXT_CHARS * 4 + 16:
            return _cap(decode_delimited(raw))
    # utf-8-sig strips a BOM if present; "replace" keeps non-UTF-8 bytes from
    # raising. Unicode end-to-end → every language survives.
    return _cap(raw.decode("utf-8-sig", "replace"))


def _xml_localnames_text(
    xml_bytes: bytes, localnames: set[str], *, block: set[str] | None = None
) -> str:
    """Concatenate text from elements whose (namespace-stripped) tag is in
    ``localnames``; emit a newline for each element whose local tag is in
    ``block`` (paragraph/row separators). Namespace-agnostic on purpose —
    Office XML namespaces vary by producer.
    """
    block = block or set()
    root = _xml_fromstring(xml_bytes)
    out: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag in localnames and elem.text:
            out.append(elem.text)
        elif tag in block:
            out.append("\n")
    return "".join(out)


def _extract_docx(path: str) -> str:
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml")
    # w:t = text runs; w:p = paragraph boundary; w:tab/w:br handled as spaces.
    return _cap(_xml_localnames_text(xml, {"t"}, block={"p", "br", "tab"}))


def _extract_pptx(path: str) -> str:
    parts: list[str] = []
    with zipfile.ZipFile(path) as zf:
        slides = sorted(
            n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")
        )
        for name in slides:
            parts.append(_xml_localnames_text(zf.read(name), {"t"}, block={"p"}))
            parts.append("\n")
    return _cap("".join(parts))


def _extract_xlsx(path: str) -> str:
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        # Most cell text lives in the shared-strings table.
        if "xl/sharedStrings.xml" in names:
            shared = _xml_localnames_text(zf.read("xl/sharedStrings.xml"), {"t"}, block={"si"})
        else:
            shared = ""
        # Inline strings / numbers live in the sheets themselves.
        sheet_text: list[str] = []
        for name in sorted(
            n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        ):
            sheet_text.append(_xml_localnames_text(zf.read(name), {"t", "v"}, block={"row"}))
    combined = (shared + "\n" + "\n".join(sheet_text)).strip()
    return _cap(combined)


def spreadsheet_rows(raw: bytes, sheet_name: str | None, *, list_sheets=False, header_only=False,
                     project_keys: tuple[int, ...] = (), skipped_errors=None) -> list[list[str]]:
    """Read bounded cached XLSX cells, following R4's shared/inline-string reader."""
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if (len(entries) > 1000 or len({entry.filename for entry in entries}) != len(entries)
                or sum(entry.file_size for entry in entries) > 25 * 1024 * 1024):
            raise ValueError("spreadsheet expansion exceeds limit")
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = _xml_fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.itertext()) for node in root.findall(namespace + "si")]
        workbook = _xml_fromstring(archive.read("xl/workbook.xml"))
        relationships = _xml_fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {node.attrib["Id"]: node.attrib["Target"] for node in relationships
                   if node.attrib.get("TargetMode") != "External"}
        sheets = workbook.findall(namespace + "sheets/" + namespace + "sheet")
        if list_sheets:
            return [[node.attrib["name"]] for node in sheets if node.get("state","visible") == "visible"]
        selected = [node for node in sheets if sheet_name is None or node.attrib["name"] == sheet_name]
        if len(selected) != 1:
            raise ValueError("select exactly one spreadsheet sheet")
        relationship = selected[0].attrib[
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        ]
        target = targets[relationship]
        member = target.lstrip("/") if target.startswith("/") else "xl/" + target
        if not re.fullmatch(r"xl/worksheets/[A-Za-z0-9._-]+\.xml", member):
            raise ValueError("invalid worksheet relationship")
        root = _xml_fromstring(archive.read(member))
        if root.find(namespace + "mergeCells") is not None:
            raise ValueError("merged table cells require explicit resolution")
        nodes = root.findall(namespace + "sheetData/" + namespace + "row")
        if header_only:
            nodes = nodes[:1]
        errors = [c.findtext(namespace + "v") for node in nodes for c in node.findall(namespace + "c") if c.get("t") == "e"]
        if errors and not project_keys:
            kind = "name" if all(value == "#NAME?" for value in errors) else "cell"
            raise ValueError(f"xlsx_{kind}_errors_{len(errors)}")
        rows = []
        for node in nodes:
            if len(rows) >= 50001:
                raise ValueError("too many spreadsheet rows")
            cells = {}
            for cell in node.findall(namespace + "c"):
                reference = re.fullmatch(r"([A-Z]+)[1-9][0-9]*", cell.attrib.get("r", ""))
                if reference is None:
                    raise ValueError("invalid cell reference")
                index = 0
                for letter in reference[1]:
                    index = index * 26 + ord(letter) - 64
                if index > 100 or index in cells:
                    raise ValueError("invalid spreadsheet width")
                if project_keys and index - 1 not in project_keys:
                    if cell.get("t") == "e" and skipped_errors is not None:
                        skipped_errors[index] = skipped_errors.get(index, 0) + 1
                    cells[index] = ""
                    continue
                if cell.get("t") == "e":
                    raise ValueError("xlsx_cell_errors_in_key")
                value = cell.find(namespace + "v")
                if cell.find(namespace + "f") is not None and value is None:
                    raise ValueError("formula has no cached value")
                kind = cell.attrib.get("t")
                if kind == "inlineStr":
                    text = "".join(child.text or "" for child in cell.findall(
                        namespace + "is//" + namespace + "t"))
                elif kind == "s" and value is not None:
                    text = shared[int(value.text)]
                elif kind in (None, "n", "str"):
                    text = value.text if value is not None and value.text is not None else ""
                else:
                    raise ValueError("unsupported spreadsheet cell")
                cells[index] = text
            rows.append([cells.get(i + 1, "") for i in project_keys] if project_keys else
                        [cells.get(index, "") for index in range(1, max(cells, default=0) + 1)])
        return rows


def legacy_spreadsheet_rows(raw: bytes, sheet_name: str | None, *, list_sheets=False) -> list[list[str]]:
    """R4's xlrd value reader on an in-memory XLS snapshot."""
    try:
        import xlrd
    except ImportError:
        raise ValueError("legacy Excel reader dependency unavailable") from None
    book = xlrd.open_workbook(file_contents=raw, on_demand=True, ragged_rows=True)
    try:
        if list_sheets:
            return [[name] for name in book.sheet_names()]
        names = [name for name in book.sheet_names() if sheet_name is None or name == sheet_name]
        if len(names) != 1:
            raise ValueError("select exactly one spreadsheet sheet")
        sheet = book.sheet_by_name(names[0])
        if sheet.nrows > 50001 or sheet.ncols > 100:
            raise ValueError("legacy spreadsheet exceeds limits")
        rows = []
        for index in range(sheet.nrows):
            row = []
            for cell in sheet.row(index):
                if cell.ctype == xlrd.XL_CELL_ERROR:
                    raise ValueError("legacy spreadsheet error cell")
                if cell.ctype == xlrd.XL_CELL_DATE:
                    value = xlrd.xldate_as_datetime(cell.value, book.datemode).isoformat()
                elif cell.ctype == xlrd.XL_CELL_NUMBER:
                    value = str(int(cell.value)) if cell.value.is_integer() else repr(cell.value)
                elif cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                    value = ""
                else:
                    value = str(cell.value)
                row.append(value)
            rows.append(row)
        return rows
    finally:
        book.release_resources()


def _extract_pdf(path: str) -> str | None:
    try:
        from pypdf import PdfReader
    except Exception:
        return None  # dependency missing — caller emits a graceful note
    reader = PdfReader(path)
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
        if sum(len(p) for p in pages) > MAX_TEXT_CHARS:
            break
    return _cap("\n".join(pages).strip())


def _downscale_image(raw: bytes) -> tuple[bytes, str] | None:
    """Return ``(bytes, mime)`` for a downscaled copy, or ``None`` if Pillow
    is unavailable or the image cannot be processed (caller keeps the raw)."""
    try:
        import io

        from PIL import Image

        img = Image.open(io.BytesIO(raw))
        img.thumbnail((_IMAGE_MAX_EDGE, _IMAGE_MAX_EDGE))
        buf = io.BytesIO()
        fmt = "PNG" if img.mode in ("RGBA", "P", "LA") else "JPEG"
        img.convert("RGB" if fmt == "JPEG" else img.mode).save(buf, format=fmt)
        return buf.getvalue(), ("image/png" if fmt == "PNG" else "image/jpeg")
    except Exception:
        return None


def _image_data_url(path: str, content_type: str | None, filename: str | None) -> str | None:
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        mime = _norm_ct(content_type)
        if not mime.startswith("image/"):
            ext = _ext(filename).lstrip(".")
            mime = f"image/{'jpeg' if ext == 'jpg' else (ext or 'png')}"
        # Downscale oversized images so the request stays small and vision
        # inference stays fast. Best-effort: on any failure, carry raw bytes.
        if len(raw) > _IMAGE_MAX_BYTES:
            downscaled = _downscale_image(raw)
            if downscaled is not None:
                raw, mime = downscaled
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception:
        return None


def scanned_pdf_note(filename: str) -> str:
    """The exact diagnostic emitted for a PDF that carries no extractable text
    layer (typically a scan / image-only PDF).

    Exposed as a function so a caller that wants to route such PDFs to OCR can
    match against this instead of duplicating the prose — which would silently
    desync if the wording here changed.
    """
    return f"[PDF {filename!r} attached — no extractable text (it may be a scanned/image-only PDF)]"


def read_stored_bytes(storage_path: str | None, *, max_bytes: int) -> bytes | None:
    """Return the raw bytes of a stored upload, or ``None`` if unreadable or
    larger than ``max_bytes``.

    Used by callers that must hand the *original* file to an external extractor
    (e.g. OCR), where the downscaled ``data:`` URL from ``_image_data_url`` would
    lose the fidelity small text and dense tables need. Bounded so a large upload
    cannot be slurped whole into memory. Best-effort like the rest of this
    module: any error yields ``None``, never an exception or a leaked path.
    """
    try:
        if not storage_path or not os.path.exists(storage_path):
            return None
        if os.path.getsize(storage_path) > max_bytes:
            return None
        with open(storage_path, "rb") as handle:
            return handle.read()
    except Exception:
        return None


def extract_attachment(
    *,
    filename: str,
    content_type: str | None,
    storage_path: str | None,
    size_bytes: int,
) -> ExtractedContent:
    """Return model-ready content for one stored upload.

    Never raises: any unreadable/unsupported file yields a short note in
    ``text`` so the model at least knows an attachment exists.
    """
    try:
        if not storage_path or not os.path.exists(storage_path):
            return ExtractedContent(text=f"[attachment {filename!r}: not found on server]")

        if is_image(content_type, filename):
            url = _image_data_url(storage_path, content_type, filename)
            if url is not None:
                return ExtractedContent(
                    text=f"[Image attached: {filename} — shown to the model below]",
                    image_data_url=url,
                )
            return ExtractedContent(text=f"[image {filename!r}: could not be read]")

        ct = _norm_ct(content_type)
        ext = _ext(filename)

        if ct == "application/pdf" or ext == ".pdf":
            text = _extract_pdf(storage_path)
            if text is None:
                return ExtractedContent(
                    text=f"[PDF {filename!r} attached, but server-side PDF text extraction is unavailable]"
                )
            if not text.strip():
                return ExtractedContent(text=scanned_pdf_note(filename))
            return ExtractedContent(text=text)

        if ct == _DOCX_CT or ext == ".docx":
            return ExtractedContent(text=_extract_docx(storage_path))
        if ct == _XLSX_CT or ext == ".xlsx":
            return ExtractedContent(text=_extract_xlsx(storage_path))
        if ct == _PPTX_CT or ext == ".pptx":
            return ExtractedContent(text=_extract_pptx(storage_path))

        if is_text_like(content_type, filename):
            return ExtractedContent(
                text=_decode_text(storage_path, delimited=ext in {".csv", ".tsv"} or ct in {"text/csv", "application/csv"})
            )

        return ExtractedContent(
            text=f"[attachment {filename!r} ({content_type}, {size_bytes} bytes) — "
            "content is not a supported text/image format and could not be extracted]"
        )
    except Exception:
        return ExtractedContent(text=f"[attachment {filename!r}: could not be read]")


_INVOICE_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٬٫", "01234567890123456789,.")
_INVOICE_START = re.compile(r"(?im)^[ \t]*(?:tax\s+)?(?:invoice|factuur|فاکتور|صورت\s*حساب|صورتحساب)\b(?!\s*(?:date|datum))")
_INVOICE_DATE = r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})"
_INVOICE_AMOUNT = r"([A-Z]{3}|[$€£])?[ \t]*(-?\d[\d.,]*)(?![\d.,%])[ \t]*([A-Z]{3}|ریال|تومان)?"
_INVOICE_FIELDS = {
    "number": re.compile(r"(?:invoice\s*(?:no\.?|number|#)|factuur\s*(?:nummer|nr\.?|#)|شماره\s*(?:فاکتور|صورت\s*حساب|صورتحساب)?)\s*[:#]?\s*([A-Za-z0-9][\w\-/]*)", re.I),
    "issued": re.compile(r"(?:invoice\s+date|factuur\s*datum|issue(?:d)?\s+date|^\s*date|تاریخ\s*(?:صدور|فاکتور)?)\s*[:]?\s*" + _INVOICE_DATE, re.I | re.M),
    "due": re.compile(r"(?:due\s*date|vervaldatum|due|payment\s+due|سررسید|تاریخ\s*سررسید)\s*[:]?\s*" + _INVOICE_DATE, re.I),
    "customer": re.compile(r"(?:bill(?:ed)?\s+to|customer|klant|client|sold\s+to|خریدار|مشتری)\s*[:]\s*([^\n]{1,80})", re.I),
    "subtotal": re.compile(r"(?:sub\s*-?\s*total|subtotaal|جمع\s*(?:قبل\s*از\s*مالیات|جزء))\s*[:]?\s*" + _INVOICE_AMOUNT, re.I),
    "tax": re.compile(r"^[ \t]*(?:vat\b|btw\b|tax\b|مالیات(?:\s*بر\s*ارزش\s*افزوده)?|ارزش\s*افزوده)(?:[ \t]*\(?\d+(?:\.\d+)?[ \t]*%\)?)?[ \t]*[:]?[ \t]*" + _INVOICE_AMOUNT, re.I | re.M),
    "total": re.compile(r"(?:grand\s+total|\btotaal\b|total\s+due|amount\s+due|(?<![\w-])(?<!sub)(?<!sub )total|جمع\s*کل|مبلغ\s*کل|مبلغ\s*قابل\s*پرداخت)\s*[:]?\s*" + _INVOICE_AMOUNT, re.I),
}
_INVOICE_HEADER = ["invoice", "customer", "issued", "due", "subtotal", "tax", "total", "currency", "check",
                   "issuer", "recipient", "issuer_role", "recipient_role", "party_status", "party_evidence", "document_count"]


def _invoice_parties(text: str, *, single_document: bool) -> dict:
    """Resolve document roles from labels and bounded address/registration blocks.

    Printed names, billing accounts and contact people remain distinct. Neither
    a merchant dictionary nor a card/domain lookup supplies a missing identity.
    """
    lines=text.splitlines()
    result={"document_type":"unknown","issuer":None,"recipient":None,
            "issuer_role":"unknown","recipient_role":"unknown","status":"unknown",
            "own_organization":"unconfirmed","evidence":{},"other_parties":[],"missing_fields":{}}
    if not single_document:
        result["status"]="multiple_document_rows"
        return result
    legal=r"(?:Limited|Ltd\.?|LLC|Inc\.?|PBC|GmbH(?:\s*&\s*Co\.?\s*(?:EH\s*)?KG)?|B\.?V\.?|N\.?V\.?|PLC|e\.?\s*K\.?)"
    title=r"(?:Mr\.?|Mrs\.?|Ms\.?|Dhr\.?|Mevr\.?|آقای?|خانم)\s+"
    street=r"(?:\b[^\W\d]*(?:straat|strat|strasse|straße|street|road|laan|weg|kade|plein|str\.?|st\.?)\s*\d{1,5}|^\s*\d{1,5}\s+[A-Za-z])"
    def clean(value):
        value=re.sub(r"\s+\(?@[\w.-]+\)?\s*$","",value.replace("\x00"," ")).strip(" |\t")
        value=re.sub(r"\s+"," ",value)
        for pattern,replacement in ((r"\bB\.?V\.?$","B.V."),(r"\be\.?\s*K\.?$","e.K.")):
            value=re.sub(pattern,replacement,value,flags=re.I)
        return value
    def valid(value):
        return (1<=len(value)<=160 and any(c.isalpha() for c in value)
                and not re.search(r"(?i)https?://|\b(?:invoice|subtotal|total|vat|tax|payment|date|address)\b\s*[:#]",value))
    def evidence(index,quote,method):return {"line":index+1,"quote":quote[:240],"method":method}
    candidates={"issuer":[],"recipient":[]}
    def add(side,value,index,quote,method):
        value=clean(value)
        if valid(value):candidates[side].append((value,evidence(index,quote,method)))
    def other(value,role,index,quote,method):
        value=clean(value)
        if valid(value):result["other_parties"].append({"name":value,"role":role,"evidence":evidence(index,quote,method)})
    kinds=[]
    for index,line in enumerate(lines[:40]):
        value=line.strip().casefold()
        if value in {"refund","refund receipt","terugbetaling","terugbetalingsbewijs","بازپرداخت","سند بازپرداخت"}:kinds.append(("refund",index))
        elif re.fullmatch(r"(?:credit\s+note|creditfactuur|بستانکار|یادداشت\s+اعتباری)(?:\s*[:#].*)?",value):kinds.append(("credit_note",index))
        elif value in {"receipt","payment receipt","ontvangstbewijs","رسید","رسید پرداخت"}:kinds.append(("receipt",index))
        elif re.match(r"^(?:tax\s+)?(?:invoice|factuur|فاکتور|صورتحساب|صورت\s*حساب)(?:\s*(?:number|no\.?|nummer|nr\.?|شماره|[:#])|$)",value):kinds.append(("invoice",index))
    kind=next((k for k in ("refund","credit_note","receipt","invoice") if any(v==k for v,_ in kinds)),"unknown")
    if kind!="unknown":
        index=next(i for k,i in kinds if k==kind)
        result["evidence"]["document_type"]=evidence(index,lines[index],"explicit_document_heading")
    account=next(((i,re.match(r"\s*Account billed\s*:?\s+(.{1,160})$",line,re.I)) for i,line in enumerate(lines[:40]) if re.match(r"\s*Account billed\b",line,re.I)),None)
    if kind=="unknown" and account and account[1] and re.search(r"(?im)^\s*Charged to\b",text) and re.search(r"(?im)^\s*Transaction ID\b",text):
        kind="receipt";result["evidence"]["document_type"]=evidence(account[0],lines[account[0]],"billed_account_and_charge_receipt")
    pos=bool(re.search(r"(?i)\b(?:Mastercard|Kartenzahlung|kaart|contactloze betaling|Kundenbeleg|Kaarthouder)\b",text))
    if kind=="unknown" and pos and re.search(r"(?i)\b(?:totaal|total|gesamt|summe|bon|beleg)\b",text):
        kind="receipt";index=next((i for i,v in enumerate(lines) if re.search(r"(?i)Mastercard|Kartenzahlung|kaart|Kundenbeleg",v)),0)
        result["evidence"]["document_type"]=evidence(index,lines[index],"point_of_sale_receipt_markers")
    agreement=next(((i,re.fullmatch(r"\s*Overzicht van (?:jouw|uw) overeenkomst met (.{1,80})\s*",line,re.I)) for i,line in enumerate(lines[:20]) if re.fullmatch(r"\s*Overzicht van (?:jouw|uw) overeenkomst met (.{1,80})\s*",line,re.I)),None)
    if agreement:
        kind="purchase_financing_agreement";index,match=agreement
        add("issuer",match.group(1),index,lines[index],"named_agreement_provider")
        result["evidence"]["document_type"]=evidence(index,lines[index],"explicit_agreement_heading")
        buyers=[(i,m.group(1)) for i,line in enumerate(lines[:100]) if (m:=re.fullmatch(r"\s*Naam koper\s*:\s*(.{1,120})",line,re.I))]
        if buyers:
            index,name=buyers[0];add("recipient",name,index,lines[index],"purchase_buyer_label")
            for i,name in buyers[1:]:other(name,"account_holder_as_printed",i,lines[i],"separate_account_verification_block")
        for i,line in enumerate(lines[:100]):
            match=re.fullmatch(r"\s*Je hebt de aankoop gedaan bij (.{1,120}):\s*",line,re.I)
            if match:other(match.group(1),"supplier",i,line,"explicit_purchase_supplier")
    result["document_type"]=kind
    if kind=="unknown" and re.search(r"(?im)^Status:\s*DRAFT\s*/\s*proposal",text) and "Governance Checkpoint" in text and re.search(r"ADR-\d{4}",text):
        index=next(i for i,v in enumerate(lines) if re.match(r"Status:\s*DRAFT",v))
        result.update(document_type="internal_policy_draft",status="non_transaction_document",issuer_role="not_applicable",recipient_role="not_applicable")
        result["evidence"]["document_type"]=evidence(index,lines[index],"draft_governance_document_not_a_transaction")
        result["missing_fields"]={"issuer":"No transaction issuer stated","recipient":"No transaction recipient stated"}
        return result
    patterns={"issuer":r"(?:from|seller|supplier|issued\s+by|issuer|leverancier|verkoper|afzender|فروشنده|صادرکننده)",
              "recipient":r"(?:bill(?:ed)?\s+to|sold\s+to|customer|recipient|organization|klant|afnemer|factuuradres|خریدار|مشتری|گیرنده)"}
    if account and account[1]:add("recipient",account[1].group(1),account[0],lines[account[0]],"explicit_billed_account_not_legal_identity")
    for index,line in enumerate(lines[:80]):
        cells=line.split("|")
        for column,cell in enumerate(cells):
            for side,pattern in patterns.items():
                match=re.fullmatch(r"\s*"+pattern+r"(?:\s*:\s*(.{1,160})|\s*)",cell,re.I)
                if not match:continue
                if match.group(1):add(side,match.group(1),index,line,"explicit_label");continue
                following=[]
                for j,v in enumerate(lines[index+1:index+4],index+1):
                    parts=v.split("|");value=parts[column].strip() if column<len(parts) else ""
                    if value:following.append((j,value))
                if following:
                    j,value=following[0]
                    corporate=next(((k,v) for k,v in following[:2] if re.fullmatch(r".{1,120}\b"+legal,v,re.I)),None)
                    if side=="recipient" and corporate and corporate[0]!=j:
                        other(value,"billing_contact",j,lines[j],"contact_in_billing_block");j,value=corporate
                    add(side,value,index,line+"\n"+value,"explicit_label_next_line")
    # Header identity anchored by street/registration, not a required Ltd suffix.
    postal=[]
    for index,line in enumerate(lines[:30]):
        if not re.search(street,line,re.I) or index==0:continue
        previous=index-1;value=lines[previous].split("|")[0].strip()
        if not value or any(c.isdecimal() for c in value) or re.search(r"(?i)\b(?:bank|invoice|date|total|filiaal|subtotal|postadres)\b",value):continue
        if not valid(clean(value)):continue
        if re.match(title,value,re.I) and previous and re.fullmatch(r".{1,120}\b"+legal,clean(lines[previous-1]),re.I):
            other(value,"billing_contact",previous,lines[previous],"titled_contact_below_billed_company");previous-=1;value=lines[previous]
        postal.append((previous,value))
    if not candidates["recipient"] and kind in {"invoice","receipt","refund","credit_note"} and not pos:
        if postal:
            index,value=postal[0]
            # A postal addressee before the document heading, or immediately
            # below a separate sender/address line, is the billed party.
            heading=next((i for k,i in kinds if k==kind),len(lines))
            sender_inline=bool(lines and re.search(street,lines[0],re.I))
            if index<heading or sender_inline and index<=5:add("recipient",value,index,lines[index],"distinct_billing_postal_block")
    if not candidates["recipient"] and kind=="invoice":
        # Mirrored sold-to/ship-to columns identify the same customer without
        # combining the contact person's name with the legal company name.
        for index,line in enumerate(lines[:25]):
            cells=[clean(c) for c in line.split("|") if c.strip()]
            if len(cells)==2 and cells[0]==cells[1] and re.fullmatch(r".{1,120}\b"+legal,cells[0],re.I):
                add("recipient",cells[0],index,line,"matching_invoice_address_columns")
                if index:
                    contact=lines[index-1].split("|")[0].strip()
                    if valid(contact):other(contact,"billing_contact",index-1,lines[index-1],"invoice_contact_above_billed_company")
    if not candidates["issuer"]:
        stop=min((item[1]["line"]-1 for item in candidates["recipient"]),default=30)
        for index,line in enumerate(lines[:min(stop,30)]):
            value=clean(line.split("|")[0])
            match=re.fullmatch(r"(.{1,120}?\b"+legal+r")(?:\s*[,•|]\s+.{1,160})?",value,re.I)
            if match:add("issuer",match.group(1),index,line,"unique_legal_entity_heading")
        if not candidates["issuer"]:
            for index,value in postal:
                if index<stop and not re.match(title,value,re.I):add("issuer",value,index,lines[index],"sender_name_above_postal_address")
    if not candidates["issuer"] and kind!="unknown":
        for index,line in enumerate(lines[:80]):
            value=clean(line.split("|")[0])
            if re.fullmatch(r".{1,120}\b"+legal,value,re.I) and index+1<len(lines) and re.search(street,lines[index+1],re.I):
                if not any(value==v for v,_ in candidates["recipient"]):add("issuer",value,index,line,"registered_sender_footer_address")
            if re.match(r"\s*KvK\s+(?:nummer\s*)?\d",line,re.I) and index and valid(clean(lines[index-1])):
                add("issuer",lines[index-1],index-1,lines[index-1]+"\n"+line,"supplier_registration_block")
    if not candidates["issuer"] and lines and kind=="invoice":
        match=re.match(r"(.{1,100}?)\s+"+street,lines[0],re.I)
        if match:add("issuer",match.group(1),0,lines[0],"sender_name_and_inline_street")
    for side,items in candidates.items():
        names={value.casefold() for value,_ in items}
        if len(names)==1:result[side]=items[0][0];result["evidence"][side]=items[0][1]
        elif len(names)>1:result["status"]="conflicting_party_labels"
    if result["issuer"] and result["recipient"] and result["issuer"].casefold()==result["recipient"].casefold():
        result.update(issuer=None,recipient=None,status="same_party_ambiguous")
        return result
    roles={"invoice":("supplier","customer"),"receipt":("payee","payer"),"credit_note":("credit_issuer","credit_recipient"),"refund":("refund_issuer","refund_recipient"),"purchase_financing_agreement":("payment_provider","buyer")}
    if kind in roles:
        for side,role in zip(("issuer","recipient"),roles[kind],strict=True):
            if result[side]:result[side+"_role"]=role
    if result["status"]=="unknown":
        if all(result[s] for s in patterns) and kind in roles:result["status"]="identified_document_roles_only"
        elif kind=="receipt" and pos and result["issuer"] and not candidates["recipient"]:
            result.update(status="identified_issuer_unnamed_payer",recipient_role="payer")
            result["missing_fields"]["recipient"]="Named payer not stated in extracted point-of-sale receipt;maskedcard is not a name"
    return result


def _invoice_money(m) -> tuple[str | None, str | None]:
    if not m:
        return None, None
    cur = m.group(1) or m.group(3)
    raw = m.group(2)
    sign="-" if raw.startswith("-") else ""
    unsigned=raw.lstrip("-")
    if len(unsigned)>32:return None,None
    if "," in unsigned and "." in unsigned:
        decimal_sep="," if unsigned.rfind(",")>unsigned.rfind(".") else "."
        group_sep="." if decimal_sep=="," else ","
        whole,fraction=unsigned.rsplit(decimal_sep,1)
        groups=whole.split(group_sep)
        if not 1<=len(fraction)<=4 or not fraction.isdecimal() or not 1<=len(groups[0])<=3 or any(len(g)!=3 or not g.isdecimal() for g in groups[1:]):
            return None,None
        raw=sign+"".join(groups)+"."+fraction
    elif "," in unsigned or "." in unsigned:
        separator="," if "," in unsigned else ".";parts=unsigned.split(separator)
        if len(parts)==2:
            # One separator followed by three digits has two valid locale
            # interpretations. Refuse rather than silently multiplying money.
            if len(parts[1])==3 or not 1<=len(parts[1])<=4:return None,None
            raw=sign+parts[0]+"."+parts[1]
        elif 1<=len(parts[0])<=3 and all(len(g)==3 and g.isdecimal() for g in parts[1:]):
            raw=sign+"".join(parts)
        else:return None,None
    if not re.fullmatch(r"-?\d{1,16}(?:\.\d{1,4})?",raw):return None,None
    try:
        Decimal(raw)
    except InvalidOperation:
        return None, None
    return raw, cur


def _invoice_tax(block: str) -> tuple[str | None,str | None]:
    """Only a charge on a tax-labelled line, never an excluding-tax total/ID."""
    label=re.compile(r"^[ \t]*(?:vat\b|btw\b|tax\b|مالیات|ارزش\s*افزوده)",re.I)
    amount=re.compile(_INVOICE_AMOUNT,re.I)
    candidates=[]
    for line in block.replace("\x00"," ").splitlines():
        match=label.match(line)
        if not match or len(line)>240:continue
        body=line[match.end():].strip()
        if re.search(r"(?i)\b(?:id|identifier|registration|number|reverse\s+charge)\b",body):continue
        found=[m for m in amount.finditer(body) if m.end()==len(body.rstrip())]
        if not found:continue
        final=found[-1]
        if re.search(r"(?i)\b(?:on|over|از)\b",body):
            # VAT-country(rate on BASE) CHARGE: require two explicitly
            # currency-marked amounts; a single base is not a tax amount.
            marked=[m for m in amount.finditer(body) if m.group(1) or m.group(3)]
            if len(marked)<2:continue
        value,currency=_invoice_money(final)
        if value is None:continue
        if currency is None and not any(s in final.group(2) for s in (".",",")) and Decimal(value)!=0:
            # Bare integer VAT:... may be a registration identifier.
            continue
        candidates.append((value,currency))
    return candidates[0] if len(candidates)==1 else (None,None)


def _invoice_text_rows(text: str) -> list[list]:
    source_text=text or ""
    text = source_text.translate(_INVOICE_DIGITS)
    starts = [m.start() for m in _INVOICE_START.finditer(text)] or [0]
    blocks = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]
    rows = []
    for block in blocks:
        number = _INVOICE_FIELDS["number"].search(block)
        total, cur = _invoice_money(_INVOICE_FIELDS["total"].search(block))
        if not number and total is None:
            continue
        sub, cur2 = _invoice_money(_INVOICE_FIELDS["subtotal"].search(block))
        tax, cur3 = _invoice_tax(block)
        equivalent={"€":"EUR","£":"GBP","ریال":"IRR","تومان":"IRT"}
        currencies={equivalent.get(c,c) for c in (cur,cur2,cur3) if c}
        if total is not None and sub is not None and tax is not None:
            check = "currency_mismatch" if len(currencies)>1 else "ok" if Decimal(sub) + Decimal(tax) == Decimal(total) else "mismatch"
        else:
            check = "incomplete"
        get = lambda k: (_INVOICE_FIELDS[k].search(block).group(1).strip() if _INVOICE_FIELDS[k].search(block) else None)  # noqa: E731
        rows.append([number.group(1) if number else None, get("customer"), get("issued"), get("due"),
                     sub, tax, total, cur or cur2 or cur3, check])
    if not rows:
        raise ValueError("no readable invoice in this PDF (a scanned PDF needs OCR first)")
    import json
    parties=_invoice_parties(source_text,single_document=len(rows)==1)
    for row in rows:
        row.extend([parties["issuer"],parties["recipient"],parties["issuer_role"],parties["recipient_role"],
                    parties["status"],json.dumps(parties,ensure_ascii=False,sort_keys=True),"1"])
    return [_INVOICE_HEADER] + rows


def document_party_rows(text: str, *, markdown: bool = False, provenance: dict | None = None) -> list[list[str]]:
    """The same role projection for native text or a pinned derived parse."""
    import json
    if len(text)>200000:raise ValueError("document text exceeds limit")
    if markdown:
        from html.parser import HTMLParser
        class DocumentText(HTMLParser):
            def __init__(self):super().__init__(convert_charrefs=True);self.parts=[];self.hidden=0
            def handle_starttag(self,tag,attrs):
                if tag in {"script","style"}:self.hidden+=1
                if tag in {"tr","p","div","br"}:self.parts.append("\n")
            def handle_endtag(self,tag):
                if tag in {"script","style"}:self.hidden=max(0,self.hidden-1)
                if tag in {"td","th"}:self.parts.append(" | ")
                if tag in {"tr","p","div"}:self.parts.append("\n")
            def handle_data(self,data):
                if not self.hidden:self.parts.append(data)
        parser=DocumentText();parser.feed(text);text="".join(parser.parts)
        normalized=[]
        for line in text.splitlines():
            value=re.sub(r"^\s*#{1,6}\s+","",line)
            value=re.sub(r"\*\*([^*]+)\*\*",r"\1",value).strip().strip("|").strip()
            if not value or re.fullmatch(r"[|:\- ]+",value) or re.match(r"!\[.*\]\(",value):continue
            normalized.append(value)
        text="\n".join(normalized)
    identifiers={m.group(1) for m in _INVOICE_FIELDS["number"].finditer(text.translate(_INVOICE_DIGITS))}
    parties=_invoice_parties(text,single_document=len(identifiers)<=1)
    if provenance:
        parties["extraction_provenance"]={**provenance,"evidence_line_basis":"normalized_derived_document_text"}
    return [_INVOICE_HEADER[9:],[parties["issuer"] or "",parties["recipient"] or "",parties["issuer_role"],
            parties["recipient_role"],parties["status"],json.dumps(parties,ensure_ascii=False,sort_keys=True),"1"]]


def invoice_pdf_rows(raw: bytes, sheet: str | None = None) -> list[list[str]]:
    if sheet not in {None,"document_parties"}:
        raise ValueError("unknown PDF table")
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(raw))
    if reader.is_encrypted or len(reader.pages) > 100:
        raise ValueError("unsupported PDF bounds")
    pages = []
    length = 0
    for page in reader.pages:
        text = page.extract_text() or ""
        length += len(text)
        if length > 200000:
            raise ValueError("PDF text exceeds limit")
        pages.append(text)
    if not any(text.strip() for text in pages):
        pages = [_scanned_invoice_text(raw)]
    text="\n".join(pages)
    if sheet=="document_parties":
        # One PDF source record, not an asserted invoice/payment count. This
        # view has no fabricated financial values and never feeds fitting.
        return document_party_rows(text)
    rows = _invoice_text_rows(text)
    return [["" if cell is None else str(cell) for cell in row] for row in rows]


def pdf_payment_evidence(raw: bytes) -> dict:
    """Read only labelled cash evidence. An invoice total alone is never a payment."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            return {"status": "encrypted"}
        if not 1 <= len(reader.pages) <= 20:
            return {"status": "page_limit"}
        pages = []
        size = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            size += len(text)
            if size > 200000:
                return {"status": "text_limit"}
            pages.append(text)
    except (PdfReadError, ValueError, RecursionError, OSError):
        return {"status": "unreadable"}
    text = "\n".join(pages).replace("\x00", "").replace("\u00a0", " ").translate(_INVOICE_DIGITS)
    if not text.strip():
        return {"status": "scan_requires_payment_evidence"}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    parties = _invoice_parties(text, single_document=True)
    issuer = parties.get("issuer") if parties.get("issuer_role") in {"supplier", "payee", "refund_issuer", "credit_issuer"} else None
    if not issuer:
        # Receipt issuer printed before the payer block, with a matching brand handle.
        for line in lines[:14]:
            brand = re.fullmatch(r"([A-Za-z][A-Za-z .,&'-]{1,70})\s+@([A-Za-z0-9_-]+)", line)
            if brand and re.sub(r"[^a-z0-9]", "", brand[1].casefold()).startswith(brand[2].casefold()):
                issuer = brand[1].strip()
                break
    currencies = {"€": "EUR", "£": "GBP"}
    explicit_dollars = set(re.findall(r"\b(?:USD|CAD|AUD|NZD)\b", text))
    if len(explicit_dollars) == 1:
        currencies["$"] = next(iter(explicit_dollars))

    def capture(pattern):
        found = {}
        for index, line in enumerate(lines, 1):
            match = re.fullmatch(pattern, line, re.I)
            if not match:
                continue
            value, currency = _invoice_money(match)
            if value is not None and currency is not None and Decimal(value) >= 0:
                found[(Decimal(value), currencies.get(currency, currency.upper()))] = index
        if len(found) != 1:
            return None
        (value, currency), index = next(iter(found.items()))
        return value, currency, index

    # Process refund/credit headings first. Some refund documents also repeat
    # the original purchase's "Amount paid"; it is not a second payment.
    refunded = capture(_INVOICE_AMOUNT + r"\s+refunded on\s+.+")
    if refunded or parties.get("document_type") in {"refund", "credit_note"}:
        if not refunded:
            return {"status": "credit_or_refund_without_cash_evidence"}
        amount, currency, index = refunded
        return {"status": "refund_issued", "amount": str(amount), "currency": currency,
                "issuer": issuer, "evidence_line": index, "tax_status": "refund_tax_unallocated"}

    paid = capture(r"Amount paid\s+[:]?\s*" + _INVOICE_AMOUNT)
    if paid:
        dated_paid = capture(_INVOICE_AMOUNT + r"\s+paid on\s+.+")
        if not dated_paid or dated_paid[:2] != paid[:2]:
            return {"status": "payment_amount_not_confirmed"}
    elif any(re.search(r"^Paid in full on\b|^U hebt betaald per\b", line, re.I) for line in lines):
        paid = capture(r"(?:Total in EUR\s+\.*\s*|Totaalprijs \(incl\. btw\)\s+)" + _INVOICE_AMOUNT)
    elif any(re.match(r"^Charged to\s+(?:MasterCard|Visa|American Express)", line, re.I) for line in lines):
        paid = capture(r"Total\s+" + _INVOICE_AMOUNT + r"\*?")
    placement = "paid_receipt"
    if not paid and "Direct betaald bij bestelling" in lines and re.search(r"\bin3\b", text, re.I):
        index = lines.index("Direct betaald bij bestelling")
        if index > 0 and lines[index - 1] == "Deel 1":
            candidates = []
            for offset, line in enumerate(lines[index + 1:index + 5], index + 2):
                if re.match(r"^Deel [2-9]", line):
                    break
                match = re.fullmatch(_INVOICE_AMOUNT, line, re.I)
                amount, currency = _invoice_money(match)
                if amount and currency:
                    candidates.append((Decimal(amount), currencies.get(currency, currency), offset))
            if len(candidates) == 1:
                paid = candidates[0]
                issuer = "in3"
                placement = "paid_first_installment"
    if not paid:
        return {"status": "payment_not_proven"}
    amount, currency, index = paid
    if amount <= 0:
        return {"status": "payment_not_proven"}

    tax, tax_currency = _invoice_tax(text)
    total = capture(r"(?:Total\s+|Totaalprijs \(incl\. btw\)\s+)" + _INVOICE_AMOUNT + r"\*?")
    # An explicit discount/credit or partial settlement does not allocate VAT.
    if tax is not None and (not total or total[:2] != (amount, currency)
                            or tax_currency and currencies.get(tax_currency, tax_currency.upper()) != currency):
        tax = None
    if tax is None and total and total[:2] == (amount, currency) and re.search(r"(?m)^U hebt betaald per\b", text):
        dutch_tax = re.search(r"(?m)^Btw-bedrag Btw-tarief\s*\n(\d+,\d{2})\s+(\d+,\d{2})\s+\d+,\d{2}\s*%", text)
        if dutch_tax:
            net, vat = (Decimal(value.replace(",", ".")) for value in dutch_tax.groups())
            if net + vat == amount:
                tax = str(vat)
    reverse = bool(re.search(r"\breverse charge\b", text, re.I))
    if tax is not None and not 0 <= Decimal(tax) <= amount:
        tax = None
    tax_status = "documented_supplier_tax" if tax is not None else "not_allocated_or_not_stated"
    if reverse and tax is None:
        tax_status = "reverse_charge_no_supplier_tax_inferred"
    return {"status": placement, "amount": str(amount), "currency": currency, "issuer": issuer,
            "tax": tax, "tax_status": tax_status, "evidence_line": index}


def _scanned_invoice_text(raw: bytes) -> str:
    """R4's confidence-gated invoice OCR, with an explicit operator binary."""
    command = os.environ.get("YOUTAB_TESSERACT_CMD", "")
    if not command or not os.path.isfile(command):
        raise ValueError("invoice OCR executable unavailable")
    try:
        import pypdfium2 as pdfium
        import pytesseract
    except ImportError:
        raise ValueError("invoice OCR dependencies unavailable") from None
    pytesseract.pytesseract.tesseract_cmd = command
    document = pdfium.PdfDocument(raw)
    texts, confidences = [], []
    try:
        if len(document) > 10:
            raise ValueError("scanned invoice page limit exceeded")
        for index in range(len(document)):
            page = document[index]
            try:
                width, height = page.get_size()
                if width * height * 4 > 20000000:
                    raise ValueError("invoice OCR image exceeds limits")
                bitmap = page.render(scale=2)
                try:
                    image = bitmap.to_pil()
                    try:
                        data = pytesseract.image_to_data(
                            image, lang="fas+eng", output_type=pytesseract.Output.DICT, timeout=15,
                        )
                    finally:
                        image.close()
                finally:
                    bitmap.close()
            finally:
                page.close()
            words = []
            previous_line = None
            for position, (word, confidence) in enumerate(zip(data["text"], data["conf"], strict=True)):
                if word.strip() and float(confidence) >= 0:
                    line = tuple(data[key][position] for key in ("block_num", "par_num", "line_num"))
                    if previous_line is not None and line != previous_line:
                        words.append("\n")
                    words.append(word)
                    previous_line = line
                    confidences.append(float(confidence))
            texts.append(" ".join(words))
    finally:
        document.close()
    if len(confidences) < 6 or sum(confidences) / len(confidences) < 45:
        raise ValueError("invoice OCR confidence insufficient")
    text = "\n".join(texts)
    if len(text) > 200000:
        raise ValueError("invoice OCR text exceeds limits")
    return text


__all__ = [
    "MAX_TEXT_CHARS",
    "ExtractedContent",
    "extract_attachment",
    "is_archive",
    "is_image",
    "is_text_like",
    "read_stored_bytes",
    "scanned_pdf_note",
]


def local_work_text(raw, data_format):
    if data_format == "image":
        from PIL import Image
        import pytesseract
        command = os.environ.get("YOUTAB_TESSERACT_CMD", "")
        if not command or not os.path.isfile(command):
            raise ValueError("work_local_ocr_unavailable")
        with Image.open(io.BytesIO(raw), formats=("JPEG","PNG","WEBP")) as image:
            if image.width * image.height > 12000000 or getattr(image, "n_frames", 1) != 1:
                raise ValueError("work_image_bounds")
            pytesseract.pytesseract.tesseract_cmd = command
            value = pytesseract.image_to_string(image, lang="fas+eng", timeout=15)
    elif data_format == "text":
        value = raw.decode("utf-8-sig")
    else:
        value = document_source_text(raw, data_format=data_format)
    if not value.strip() or len(value) > 200000 or "\0" in value:
        raise ValueError("work_unreadable_document")
    return value


def document_source_text(raw: bytes, *, data_format: str, sheet: str | None=None, delimiter: str=",") -> str:
    """Canonical native text for RAG/readback; reuse bounded existing readers.

    Offsets refer to this projection, not to bytes inside an Office container.
    No SQL executes, no formula is evaluated, and no truncated result is accepted.
    """
    import json
    from app.files.delimited_data import MAX_FILE_BYTES
    if len(raw)>MAX_FILE_BYTES:raise ValueError("document bytes exceed limit")
    if data_format=="docx":
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries=archive.infolist()
            if (len(entries)>1000 or len({v.filename for v in entries})!=len(entries)
                    or sum(v.file_size for v in entries)>25*1024*1024):
                raise ValueError("document expansion exceeds limit")
            value=_xml_localnames_text(archive.read("word/document.xml"),{"t"},block={"p","br","tab"})
    elif data_format=="pdf":
        from pypdf import PdfReader
        reader=PdfReader(io.BytesIO(raw))
        if reader.is_encrypted or len(reader.pages)>100:raise ValueError("unsupported PDF bounds")
        value="\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        from app.files.delimited_data import _table_rows
        rows=list(_table_rows(raw,delimiter,data_format,sheet))
        if not rows or len(rows)>10001 or any(len(row)>100 for row in rows):
            raise ValueError("document table bounds")
        value=json.dumps(rows,ensure_ascii=False,separators=(",",":"))
    if not value.strip() or len(value)>200000:raise ValueError("document text bounds")
    return value
