"""Extract Markdown from an image or scanned document via MinerU.

The gateway's own :mod:`app.files.content_extraction` reads *text-bearing*
files (text PDFs, Office, plain text) with no network and no model. It cannot
read an **image** or a **scanned (image-only) PDF** — there is no text layer to
decode. MinerU is a self-hosted document-understanding service (OCR + layout +
table reconstruction) reached only on the operator's private network; this
module is the thin, synchronous client that turns such a file into Markdown so
its real content — including tables — reaches the Agent.

Privacy: source bytes are uploaded to the authenticated private Tasks API.
Temporary processor artifacts have an explicit retention window; canonical
source and evidence remain in existing owned storage. Public peers are refused,
DNS is pinned, and redirects and environment proxies are disabled.

Security: the returned Markdown is derived from an untrusted user file, so the
caller treats it as untrusted evidence (it flows through the same data-only JSON
evidence fence as any other attachment text). This client never surfaces the
target URL or the raw upstream error to the caller path, and cannot be steered
by user input (tier/format/URL are fixed operator configuration, not request
fields).
"""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
import logging
import re
import time

import httpx

_log = logging.getLogger("app.files.mineru_client")

# "basic" is the official CPU OCR/formula/table tier. Standard VLM exceeded
# the observed CPU deadline; this is an explicit deployment profile, not fallback.
# Fixed here, never request-selectable, so an attachment cannot elect a
# heavier/costlier tier. ocr_mode "auto" lets MinerU choose text-layer vs OCR
# per page (a scanned page gets OCR; a text page is read directly).
_TIER = "basic"
_OCR_MODE = "auto"
_POLL_INTERVAL_SECONDS = 1.5
_TERMINAL = frozenset({"completed", "partial", "failed", "canceled"})

# Cap on any single HTTP call, independent of the whole-job budget: OCR happens
# server-side between polls, so no individual request should need long. This
# stops one hung create/poll/content call from consuming the entire budget.
_MAX_REQUEST_SECONDS = 30
# Bytes per output char to bound the streamed body read before truncation
# (UTF-8 is at most 4 bytes/char); plus a small margin.
_CONTENT_BYTES_PER_CHAR = 4
# MinerU-returned ids are interpolated into follow-up URLs. They come from the
# internal service (not user input), but validate them defensively so a
# malformed/compromised response cannot redirect the request to another path.
_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class MineruExtractionError(Exception):
    """MinerU could not turn the file into text (unreachable, timed out,
    upstream failure, or empty result).

    Carries a short stable ``code`` so the caller can refuse the attachment
    without leaking any upstream detail.
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _private_service_base(api_url: str):
    """Pin the operator's private processor; no second DNS lookup or proxy."""
    from app.security.outbound_url import pin_local_inference_url, UnsafeOutboundURLError
    try:
        return pin_local_inference_url(api_url,allowed_origins=api_url.rstrip("/"))
    except UnsafeOutboundURLError as exc:
        raise MineruExtractionError("mineru_private_origin_required",
            "A private document service is required.") from exc


def _service_headers() -> dict[str,str]:
    headers={"Accept-Encoding":"identity"}
    key=os.environ.get("MINERU_API_KEY","")
    path=os.environ.get("MINERU_API_KEY_FILE","")
    if path:
        try:
            with open(path,encoding="utf-8") as handle:key=handle.read(4097).strip()
        except OSError as exc:raise MineruExtractionError("mineru_credentials_unavailable","Document service credentials unavailable.") from exc
    if len(key)>4096 or "\n" in key or "\r" in key:
        raise MineruExtractionError("mineru_credentials_invalid","Document service credentials invalid.")
    if key:headers["Authorization"]="Bearer "+key
    return headers


def extract_markdown(*,data: bytes,filename: str,api_url: str,timeout_seconds: float,max_chars: int,receipt: dict | None = None) -> str:
    """Use the official local Tasks API; retrieved text remains untrusted data.

    Upload/download paths are constructed from validated IDs on ONE origin.
    Returned URLs can never redirect customer bytes or credentials elsewhere.
    The service runs offline; public model provisioning is a separate operation.
    """
    if timeout_seconds<=0:raise MineruExtractionError("mineru_timeout","Document understanding timed out.")
    target=_private_service_base(api_url)
    base=target.connect_url.rstrip("/")
    configured_base=api_url.rstrip("/")
    name=filename.replace("\\","/").rsplit("/",1)[-1]
    if not name or len(name)>1024 or ":" in name or any(ord(c)<32 for c in name) or not data:
        raise MineruExtractionError("mineru_invalid_input","Document input invalid.")
    deadline=time.monotonic()+timeout_seconds
    payload={"files":[{"file_name":name,"bytes":len(data),"sha256sum":hashlib.sha256(data).hexdigest()}],
             "tier":_TIER,"ocr_mode":_OCR_MODE,"output_formats":["default"]}
    def preserve_tls_identity(outbound):
        outbound.extensions["sni_hostname"]=target.sni_hostname
    headers=_service_headers();headers["Host"]=target.host_header
    try:
        with httpx.Client(timeout=_MAX_REQUEST_SECONDS,trust_env=False,follow_redirects=False,
                          limits=httpx.Limits(max_keepalive_connections=0),headers=headers,
                          event_hooks={"request":[preserve_tls_identity]}) as client:
            created=client.post(base+"/v1/tasks",json=payload,timeout=_remaining_timeout(deadline));created.raise_for_status();task=created.json()
            task_id=task.get("task_id")
            def safe_id(value):return isinstance(value,str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}",value)
            if not safe_id(task_id):raise MineruExtractionError("mineru_no_job","Document understanding did not start.")
            files=task.get("files")
            if not isinstance(files,list) or len(files)!=1 or not safe_id(files[0].get("file_id")):
                raise MineruExtractionError("mineru_no_output","Document understanding returned invalid file references.")
            file_id=files[0]["file_id"]
            if receipt is not None:
                # Preserve accepted IDs before a slow parse: a transport failure
                # must not erase the only recovery/cancellation reference.
                receipt.update(task_id=task_id,file_id=file_id,status="accepted",
                    source_sha256=hashlib.sha256(data).hexdigest())
            if files[0].get("status")=="waiting-file":
                expected=f"{base}/v1/tasks/{task_id}/uploads/{file_id}"
                if files[0].get("upload",{}).get("url")!=f"{configured_base}/v1/tasks/{task_id}/uploads/{file_id}":
                    raise MineruExtractionError("mineru_upload_origin_mismatch","Document upload destination refused.")
                uploaded=client.put(expected,content=data,timeout=_remaining_timeout(deadline));uploaded.raise_for_status()
            while True:
                polled=client.get(f"{base}/v1/tasks/{task_id}",timeout=_remaining_timeout(deadline));polled.raise_for_status();task=polled.json()
                if task.get("task_id")!=task_id:raise MineruExtractionError("mineru_no_job","Document task reference mismatch.")
                files=task.get("files")
                if not isinstance(files,list) or len(files)!=1 or files[0].get("file_id")!=file_id:
                    raise MineruExtractionError("mineru_no_output","Document result reference mismatch.")
                status=task.get("status")
                if status in _TERMINAL:break
                if status not in {"waiting-file","pending","running"}:
                    raise MineruExtractionError("mineru_failed","Document task state invalid.")
                time.sleep(min(_POLL_INTERVAL_SECONDS,_remaining_timeout(deadline)/2))
            if status!="completed" or files[0].get("status")!="completed" or files[0].get("error"):
                raise MineruExtractionError("mineru_failed","Document understanding did not complete.")
            if files[0].get("parse",{}).get("tier")!=_TIER:
                raise MineruExtractionError("mineru_tier_mismatch","Document quality tier mismatch.")
            cap=max(12_000_000,max_chars*_CONTENT_BYTES_PER_CHAR+1024)
            chunks=[];size=0
            with client.stream("GET",f"{base}/v1/files/{file_id}/content",timeout=_remaining_timeout(deadline)) as response:
                response.raise_for_status()
                for chunk in response.iter_raw():
                    _check_deadline(deadline);size+=len(chunk)
                    if size>cap:raise MineruExtractionError("mineru_output_too_large","Document output exceeds bounds.")
                    chunks.append(chunk)
            with zipfile.ZipFile(io.BytesIO(b"".join(chunks))) as archive:
                entries=archive.infolist()
                if len(entries)>2000 or any(i.filename.startswith(("/","\\")) or ".." in i.filename.replace("\\","/").split("/") for i in entries):
                    raise MineruExtractionError("mineru_invalid_output","Document output archive invalid.")
                markdown=[i for i in entries if i.filename=="markdown.md"]
                if len(markdown)!=1 or markdown[0].file_size>max_chars*_CONTENT_BYTES_PER_CHAR+1024:
                    raise MineruExtractionError("mineru_output_too_large","Document text exceeds bounds.")
                text=archive.read(markdown[0]).decode("utf-8")
    except MineruExtractionError:raise
    except httpx.TimeoutException as exc:
        raise MineruExtractionError("mineru_timeout","Document understanding timed out.") from exc
    except httpx.HTTPError as exc:
        _log.warning("MinerU request failed: %s",type(exc).__name__)
        raise MineruExtractionError("mineru_unavailable","Document understanding service is unavailable.") from exc
    except (ValueError,TypeError,KeyError,zipfile.BadZipFile,UnicodeError) as exc:
        raise MineruExtractionError("mineru_invalid_output","Document understanding returned invalid output.") from exc
    if not text.strip():raise MineruExtractionError("mineru_empty","Document understanding produced no text.")
    if len(text)>max_chars:raise MineruExtractionError("mineru_output_too_large","Document text exceeds bounds.")
    if receipt is not None:
        receipt.update(source_sha256=hashlib.sha256(data).hexdigest(),
            markdown_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            extractor="mineru",parser_version=files[0].get("parse",{}).get("parser_version"),
            tier=_TIER,task_id=task_id,file_id=file_id,status="completed",document_processing_jobs=1)
    return text

def _check_deadline(deadline: float) -> None:
    """Raise a timeout refusal once the whole-job budget is spent."""
    if time.monotonic() >= deadline:
        raise MineruExtractionError("mineru_timeout", "Document understanding timed out.")


def _remaining_timeout(deadline: float) -> float:
    """Bound the next HTTP operation by the remaining wall-clock budget."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise MineruExtractionError("mineru_timeout", "Document understanding timed out.")
    return min(remaining, _MAX_REQUEST_SECONDS)


def _read_capped(client: httpx.Client, url: str, max_bytes: int, deadline: float) -> str:
    """Stream the markdown body, stopping once ``max_bytes`` is read, so a
    misbehaving/huge response cannot be buffered whole into memory."""
    buf = bytearray()
    with client.stream("GET", url, timeout=_remaining_timeout(deadline)) as resp:
        resp.raise_for_status()
        if resp.headers.get("content-encoding", "identity").lower() not in ("", "identity"):
            raise MineruExtractionError(
                "mineru_unsupported_encoding", "Document understanding returned compressed output."
            )
        for piece in resp.iter_raw(chunk_size=8192):
            _check_deadline(deadline)
            buf.extend(piece[: max_bytes - len(buf)])
            if len(buf) >= max_bytes:
                break
    _check_deadline(deadline)
    return bytes(buf).decode("utf-8", "replace").strip()


def _first_markdown_file_id(job: dict) -> str | None:
    """The Markdown output id lives at ``files[].output_files.markdown.file_id``.

    The top-level ``files[].file_id`` is always ``null`` for parse jobs; the
    retrievable output file id is nested under ``output_files.markdown``.
    """
    for entry in job.get("files", []) or []:
        outputs = (entry or {}).get("output_files") or {}
        markdown = outputs.get("markdown") or {}
        fid = markdown.get("file_id")
        if fid:
            return str(fid)
    return None
