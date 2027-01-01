"""Resolve uploaded-file content into the model context (Layer-2 carriage).

The chat message pipeline persists only file_id *references*
(:class:`app.youtab_chat.schemas.FileRef`). Without resolving them, the
executor's prompt builder sees ``message.content`` (text) only — the model
never receives the file. This module reads the tenant-owned file bytes and,
via the :mod:`app.files.content_extraction` substrate, turns each into
model-ready content:

* **text-bearing files** (txt/md/csv/json/code, PDF, DOCX/XLSX/PPTX) → text
  injected into ``message.content``;
* **images** → a ``data:`` URL attached to ``message.image_urls``, which the
  vision-capable executor renders as an OpenAI multimodal ``image_url`` part
  so the model actually *sees* the picture.

Scope / OWASP:

* **A01 access control.** Every file is loaded scoped to BOTH ``org_id ==
  tenant_id`` AND ``user_id`` — a message can only surface the caller's own
  files; a forged/foreign ``file_id`` resolves to a "not accessible" note, not
  another tenant's bytes.
* **A03/A09.** Extraction is defensive (see the substrate module): a read
  error yields a short note, never a stack trace or path.
* Attachment carriage is best-effort enrichment: if the file store is
  unavailable (DB error, or ``file_records`` absent in a given context) the
  resolver returns messages unchanged rather than failing the chat request.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from app.db.database import SessionLocal
from app.files.attachment_ocr import is_ocr_configured, new_turn_deadline, ocr_markdown
from app.files.content_extraction import (
    extract_attachment,
    is_archive,
    is_image,
    scanned_pdf_note,
)
from app.youtab_chat.schemas import ChatMessageOut
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

# Read the host's uploaded-file table via the allowed SessionLocal + a
# parameterised query, rather than importing the host ORM model — this keeps
# the youtab_chat module-boundary allowlist (app.db.database + sqlalchemy +
# app.files.content_extraction) intact. Scoped to org_id + user_id (A01).
_FILE_QUERY = text(
    "SELECT filename, content_type, storage_path, size_bytes "
    "FROM file_records "
    "WHERE id = :file_id AND org_id = :tenant_id AND user_id = :user_id"
)

# Cross-attachment budgets: cap injected text and the number of images so a
# single turn cannot blow the context window or stall vision inference.
_MAX_TOTAL_TEXT_CHARS: int = 24000
_MAX_IMAGES: int = 6

log = logging.getLogger(__name__)

# Every diagnostic below is emitted at WARNING, including the ones that
# describe a perfectly healthy turn. That reads wrong until you check the
# deployment: the gateway installs NO logging configuration, and the container
# runs bare `uvicorn app.main:app` with no --log-level, so the root logger sits
# at WARNING and Python's handler-of-last-resort drops everything below it.
# At INFO these lines exist in the source and produce nothing in production —
# which is exactly how the first version of this diagnostic returned an empty
# grep against a real failure. Level is a deployment fact here, not a severity
# judgement. See test_ct_diagnostics_survive_an_unconfigured_root_logger.
#
# Structural-only diagnostics (A09): counts, lengths and which branch fired.
# NEVER file content, prompt text, or filenames. Every degradation path in this
# module returns messages unchanged or substitutes a short note, so from the
# outside "the model ignored my file" looks identical whether the file store was
# unreachable, the row was not visible to this caller, or extraction yielded
# nothing. These lines are what tell those apart in production.
_DIAG = "attachment_diag"

_LEAD_IN = (
    "[The user attached the following file(s) to this message. Any file text is "
    "provided verbatim below and any images are attached to this message — treat "
    "them as available context you can read and use to answer.]"
)


def classify_attachment_kinds(
    file_ids: Sequence[str],
    *,
    tenant_id: str,
    user_id: str,
) -> tuple[bool, bool, bool]:
    """Return ``(has_image, has_document, has_archive)`` for a turn's attachments.

    Routing needs this BEFORE the resolver runs, because which engine can serve
    a turn depends on what the turn actually carries. The endpoint previously
    passed ``has_image=bool(payload.files)``, which asserts that every
    attachment is a picture — so a PDF or a spreadsheet was routed to a vision
    tier, and the tier that exists to read documents was never asked.

    ``has_archive`` is the owner's "huge work" signal (2026-08-14): a zip or
    project-sized bundle routes to the top of the ladder, not to the document
    engine. An archive is deliberately NOT counted as a document, so the two
    never compete.

    Reads only ``content_type`` and ``filename``, and reuses
    :func:`app.files.content_extraction.is_image` rather than testing the MIME
    prefix here, so the router and the resolver cannot disagree about what an
    image is. No file bytes are opened: this is a cheap pre-flight, not a
    second extraction pass.

    Fails toward "document": if the row cannot be read (missing, another
    tenant's, store unreachable), the turn is treated as carrying a document
    rather than an image. A document engine handed a picture produces a poor
    answer; a text-only engine handed a picture produces a confident wrong one,
    which is the failure mode this module was written to end.

    OWASP A01: scoped to ``org_id`` + ``user_id``, exactly like the resolver.
    """
    if not file_ids:
        return False, False, False

    has_image = False
    has_document = False
    has_archive = False
    try:
        with SessionLocal() as db:
            for file_id in file_ids:
                row = db.execute(
                    _FILE_QUERY,
                    {"file_id": file_id, "tenant_id": tenant_id, "user_id": user_id},
                ).first()
                if row is None:
                    has_document = True
                    continue
                filename, content_type, storage_path, _size_bytes = row
                if is_image(content_type, filename):
                    has_image = True
                elif is_archive(content_type, filename, storage_path=storage_path):
                    has_archive = True
                else:
                    has_document = True
    except SQLAlchemyError:
        log.warning("%s stage=kinds outcome=store_unreachable files=%d", _DIAG, len(file_ids))
        return False, True, False

    log.warning(
        "%s stage=kinds files=%d has_image=%s has_document=%s has_archive=%s",
        _DIAG,
        len(file_ids),
        has_image,
        has_document,
        has_archive,
    )
    return has_image, has_document, has_archive


def resolve_message_attachments(
    messages: Sequence[ChatMessageOut],
    *,
    tenant_id: str,
    user_id: str,
) -> list[ChatMessageOut]:
    """Return ``messages`` with attached-file content resolved for the model.

    Any message carrying ``files`` (file_id refs) gets its content augmented
    with resolved file text, and any image files attached to
    ``message.image_urls`` (data URLs) for the executor to carry as multimodal
    parts. Messages with no attachments pass through unchanged. Files are
    cached across messages so a file re-referenced over turns is read once.
    """
    ref_count = sum(len(getattr(m, "files", None) or []) for m in messages)
    if not any(getattr(m, "files", None) for m in messages):
        # No refs reached this layer at all. Distinguishes "the client never
        # sent file_ids" from "resolution ran and produced nothing" — those
        # are different bugs in different repos.
        log.warning("%s stage=resolver outcome=no_file_refs messages=%d", _DIAG, len(messages))
        return list(messages)

    # Best-effort: if the file store is unavailable, keep id-only Layer-1
    # behavior (messages unchanged) rather than 500-ing the chat request.
    try:
        session = SessionLocal()
    except SQLAlchemyError:
        # Silent path #1 — the model receives NO indication a file existed.
        log.warning(
            "%s stage=resolver outcome=session_unavailable refs=%d messages=%d",
            _DIAG,
            ref_count,
            len(messages),
        )
        return list(messages)

    cache: dict[str, tuple[str | None, str | None]] = {}
    # One monotonic deadline bounding the TOTAL live-OCR time for this turn,
    # armed lazily on the first attachment that actually needs MinerU. Without it
    # a turn with several scanned files would OCR them serially and could block
    # the SSE response for files x per-file-timeout. A one-element list so the inner
    # closure can arm it. Cached files cost no OCR time and never arm it.
    ocr_deadline: list[float | None] = [None]
    text_total = 0
    image_count = 0
    try:

        def resolved(file_id: str) -> tuple[str | None, str | None]:
            """Return ``(text_block, image_data_url)`` for one file_id.

            OCR runs for any attachment (current turn or history) that needs it,
            but :func:`app.files.attachment_ocr.ocr_markdown` keeps a durable
            per-file cache, so a scanned PDF is sent to MinerU at most once and a
            follow-up turn reuses the extracted text rather than re-running OCR or
            losing the document to the "no extractable text" note.
            """
            if file_id not in cache:
                row = session.execute(
                    _FILE_QUERY,
                    {"file_id": file_id, "tenant_id": tenant_id, "user_id": user_id},
                ).first()
                if row is None:
                    # Row absent OR owned by a different (tenant, user). The
                    # A01 collapse is deliberate on the user surface; the log
                    # records that the lookup — not extraction — is what failed.
                    log.warning(
                        "%s stage=resolver outcome=row_not_visible file_id=%s",
                        _DIAG,
                        file_id,
                    )
                    cache[file_id] = ("[attachment not found or not accessible]", None)
                else:
                    filename, content_type, storage_path, size_bytes = row
                    extracted = extract_attachment(
                        filename=filename,
                        content_type=content_type,
                        storage_path=storage_path,
                        size_bytes=size_bytes,
                    )

                    # OCR fallback (the Chat mirror of app/agents/attachments).
                    # content_extraction cannot read a file with no text layer —
                    # an image yields only a data-URL, a scanned/image-only PDF
                    # yields a short note. When the document-understanding service
                    # is configured, read the REAL content (including tables and
                    # charts) so the model can answer about it.
                    #
                    # Non-degradation (ADR capability gate): for an IMAGE the
                    # vision data-URL is KEPT untouched — OCR text is added
                    # alongside it, never in place of it, so a vision-capable
                    # engine still sees the picture while a text-only engine
                    # (e.g. the Amour tier the router now sends document turns to)
                    # can still read it. For a scanned PDF the OCR text replaces
                    # the "no extractable text" note.
                    #
                    # Security: ocr_markdown() is fail-open (returns None on any
                    # error, capacity limit, or when unconfigured), wraps its
                    # output in a data-only fence, and never surfaces the internal
                    # service URL — see app.files.attachment_ocr. A01 scoping is
                    # already enforced by _FILE_QUERY (org_id + user_id) above, so
                    # only the caller's own bytes ever reach OCR.
                    text_for_block = extracted.text
                    if is_ocr_configured():
                        is_scanned_pdf = extracted.text == scanned_pdf_note(filename)
                        if extracted.image_data_url is not None or is_scanned_pdf:
                            if ocr_deadline[0] is None:
                                ocr_deadline[0] = new_turn_deadline()
                            ocr_text = ocr_markdown(
                                storage_path=storage_path,
                                filename=filename,
                                deadline=ocr_deadline[0],
                            )
                            if ocr_text:
                                text_for_block = ocr_text
                                log.warning(
                                    "%s stage=ocr file_id=%s outcome=ocr_used chars=%d image=%s",
                                    _DIAG,
                                    file_id,
                                    len(ocr_text),
                                    extracted.image_data_url is not None,
                                )

                    block = None
                    if text_for_block:
                        block = (
                            f"--- Attached file: {filename} ---\n"
                            f"{text_for_block}\n"
                            "--- end of file ---"
                        )
                    # Per-file structural outcome: how much text survived
                    # extraction and whether an image payload was produced.
                    # `size_bytes` and content_type explain WHY a branch fired
                    # (e.g. a scanned PDF yields 0 text chars).
                    log.warning(
                        "%s stage=extract file_id=%s ct=%s size_bytes=%s "
                        "text_chars=%d image_bytes=%d",
                        _DIAG,
                        file_id,
                        content_type,
                        size_bytes,
                        len(extracted.text or ""),
                        len(extracted.image_data_url or ""),
                    )
                    cache[file_id] = (block, extracted.image_data_url)
            return cache[file_id]

        # ---- budget allocation: NEWEST FIRST -------------------------------
        # Both budgets are allocated walking the conversation backwards, so the
        # message being answered right now claims its share before any history
        # does. Allocating forwards (the original behaviour) let a long thread's
        # stale attachments consume the whole cap and evict the file the user
        # had just uploaded — the model then answered as if no file existed,
        # while the totals still read "resolved images=6". Rendering below stays
        # in conversation order; only the *claim* on the budget is reordered.
        current_idx = len(messages) - 1
        allowed_images: set[tuple[int, int]] = set()
        allowed_text: dict[tuple[int, int], int] = {}
        dropped_images: list[tuple[str, bool]] = []  # (file_id, is_current_message)

        for m_idx in range(current_idx, -1, -1):
            for r_idx, ref in enumerate(getattr(messages[m_idx], "files", None) or []):
                block, image_url = resolved(ref.file_id)
                if image_url:
                    if image_count < _MAX_IMAGES:
                        allowed_images.add((m_idx, r_idx))
                        image_count += 1
                    else:
                        dropped_images.append((ref.file_id, m_idx == current_idx))
                if block:
                    remaining = max(0, _MAX_TOTAL_TEXT_CHARS - text_total)
                    keep = min(len(block), remaining)
                    allowed_text[(m_idx, r_idx)] = keep
                    if keep < len(block):
                        log.warning(
                            "%s stage=resolver outcome=text_truncated file_id=%s "
                            "block_chars=%d kept_chars=%d budget=%d current_message=%s",
                            _DIAG,
                            ref.file_id,
                            len(block),
                            keep,
                            _MAX_TOTAL_TEXT_CHARS,
                            m_idx == current_idx,
                        )
                    text_total += keep

        # Eviction is now verifiable rather than inferred: the invariant that
        # matters is that no dropped image belongs to the current message.
        if dropped_images:
            current_dropped = [fid for fid, is_cur in dropped_images if is_cur]
            log.warning(
                "%s stage=resolver outcome=image_dropped_over_cap cap=%d "
                "dropped=%d dropped_from_current_message=%d dropped_ids=%s",
                _DIAG,
                _MAX_IMAGES,
                len(dropped_images),
                len(current_dropped),
                ",".join(fid for fid, _ in dropped_images),
            )
            if current_dropped:
                # Must be unreachable: newest-first allocation gives the current
                # message first claim. If this ever fires, the invariant broke.
                log.error(
                    "%s stage=resolver outcome=current_message_image_evicted ids=%s",
                    _DIAG,
                    ",".join(current_dropped),
                )

        # ---- rendering: conversation order --------------------------------
        out: list[ChatMessageOut] = []
        for m_idx, message in enumerate(messages):
            files = getattr(message, "files", None) or []
            if not files:
                out.append(message)
                continue

            text_blocks: list[str] = []
            image_urls: list[str] = []
            for r_idx, ref in enumerate(files):
                block, image_url = resolved(ref.file_id)
                if image_url and (m_idx, r_idx) in allowed_images:
                    image_urls.append(image_url)
                if block:
                    keep = allowed_text.get((m_idx, r_idx), 0)
                    if keep <= 0:
                        continue
                    if keep < len(block):
                        block = block[:keep] + "\n…[attachments truncated]"
                    text_blocks.append(block)

            update: dict = {}
            if text_blocks:
                attachment_text = _LEAD_IN + "\n\n" + "\n\n".join(text_blocks)
                update["content"] = (
                    (message.content or "").rstrip() + "\n\n" + attachment_text
                ).strip()
            if image_urls:
                update["image_urls"] = image_urls
            if not update:
                # Refs present but nothing to inject — the message reaches the
                # model exactly as if no file had been attached.
                log.warning(
                    "%s stage=resolver outcome=refs_present_but_no_content refs=%d",
                    _DIAG,
                    len(files),
                )
            out.append(message.model_copy(update=update) if update else message)
        log.warning(
            "%s stage=resolver outcome=resolved refs=%d text_chars=%d images=%d",
            _DIAG,
            ref_count,
            text_total,
            image_count,
        )
        return out
    except SQLAlchemyError:
        # A DB error surfaced mid-resolution (e.g. ``file_records`` is absent in
        # this context). Degrade to unchanged messages rather than failing chat.
        # Silent path #2 — same user-visible symptom as #1, different cause.
        log.warning(
            "%s stage=resolver outcome=db_error_mid_resolution refs=%d",
            _DIAG,
            ref_count,
            exc_info=True,
        )
        return list(messages)
    finally:
        session.close()


__all__ = ["resolve_message_attachments"]
