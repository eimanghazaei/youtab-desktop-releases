"""MinIO mirror for call recordings.

Twilio retains recordings for 30 days; for compliance + offline analytics
we copy each completed recording to our own MinIO bucket on the way in.
The MinIO SDK is imported lazily so missing creds don't break boot.

Object layout:

    s3://youtab-recordings/{tenant_id}/{call_id}/{recording_sid}.wav

Returns the MinIO URL on success; ``None`` on failure (the caller leaves
``voice_calls.recording_url`` unset and logs an event for the audit log).
"""

from __future__ import annotations

import io
import logging
import os
from urllib.parse import urlparse

log = logging.getLogger(__name__)

DEFAULT_BUCKET = os.getenv("MINIO_RECORDINGS_BUCKET", "youtab-recordings")


def _minio_client():
    """Lazy MinIO client construction."""
    try:
        from minio import Minio
    except ImportError as exc:
        log.warning("minio SDK not installed; recording mirror disabled (%s)", exc)
        return None

    endpoint_env = os.getenv("MINIO_ENDPOINT") or os.getenv("MINIO_URL") or "minio:9000"
    parsed = urlparse(endpoint_env if "://" in endpoint_env else f"http://{endpoint_env}")
    secure = parsed.scheme == "https"
    host = parsed.netloc or parsed.path  # tolerate "minio:9000" with no scheme

    access_key = os.getenv("MINIO_ROOT_USER") or os.getenv("MINIO_ACCESS_KEY")
    secret_key = os.getenv("MINIO_ROOT_PASSWORD") or os.getenv("MINIO_SECRET_KEY")
    if not access_key or not secret_key:
        log.warning("MinIO credentials missing; recording mirror disabled")
        return None

    return Minio(host, access_key=access_key, secret_key=secret_key, secure=secure)


def ensure_bucket(bucket: str = DEFAULT_BUCKET) -> bool:
    client = _minio_client()
    if client is None:
        return False
    try:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("minio bucket ensure failed (%s): %s", bucket, exc)
        return False


def parse_recording_url(url: str) -> tuple[str, str] | None:
    """Split a stored ``s3://bucket/key`` into its parts, or None.

    Read from what was written, never rebuilt from the call row. The object
    key embeds the tenant the recording was stored under
    (``{tenant_id}/{call_id}/{sid}.wav``), and migration 0058 moved every
    account out of the shared tenant — so a key rebuilt from a call's *current*
    tenant would miss every recording made before that move. The stored URL is
    the only thing that still knows where the bytes actually are.
    """
    if not url or not url.startswith("s3://"):
        return None
    parsed = urlparse(url)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    if not bucket or not key:
        return None
    return bucket, key


def open_recording(url: str):
    """Return an open stream of the stored recording, or None.

    The caller owns the stream and must release it — MinIO's urllib3 response
    holds a pooled connection open until it is closed, and leaking those
    exhausts the pool and stalls every later read.
    """
    parts = parse_recording_url(url)
    if parts is None:
        return None
    bucket, key = parts
    client = _minio_client()
    if client is None:
        return None
    try:
        return client.get_object(bucket, key)
    except Exception as exc:  # noqa: BLE001
        log.warning("minio get_object failed for %s: %s", url, exc)
        return None


def delete_recording(url: str) -> bool:
    """Delete the stored object. True only when the bytes are provably gone.

    The return value decides whether the caller may forget the URL, and that
    is the whole point of returning one. Clearing ``recording_url`` after a
    failed delete is worse than not deleting at all: the object stays in the
    bucket and the only record of where it lives is gone with the pointer, so
    nothing can ever find it to try again. A caller that keeps the URL on
    ``False`` gets another attempt on the next sweep.

    A URL that is missing or unparseable is ``True`` — there is no object to
    delete, so the row may safely stop pointing at one. A live client that
    raises is ``False``.
    """
    parts = parse_recording_url(url)
    if parts is None:
        return True
    bucket, key = parts
    client = _minio_client()
    if client is None:
        # Credentials missing or the SDK absent: unknown, not deleted.
        log.warning("recording delete skipped, no MinIO client: %s", url)
        return False
    try:
        client.remove_object(bucket, key)
    except Exception as exc:  # noqa: BLE001
        log.warning("minio remove_object failed for %s: %s", url, exc)
        return False
    return True


def store_recording(
    *,
    tenant_id: str,
    call_id: str,
    recording_sid: str,
    audio: bytes,
    content_type: str = "audio/wav",
    bucket: str = DEFAULT_BUCKET,
) -> str | None:
    """Persist a recording into MinIO. Returns the ``s3://`` URL on success."""
    client = _minio_client()
    if client is None:
        return None
    if not ensure_bucket(bucket):
        return None

    object_name = f"{tenant_id}/{call_id}/{recording_sid}.wav"
    try:
        client.put_object(
            bucket_name=bucket,
            object_name=object_name,
            data=io.BytesIO(audio),
            length=len(audio),
            content_type=content_type,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("minio put_object failed: %s", exc)
        return None
    return f"s3://{bucket}/{object_name}"
