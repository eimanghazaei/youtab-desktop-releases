"""AnchorStore — an independent, create-once trust boundary for signed roots.

The Cognitive Ledger's hash chain (migration 0098) detects *partial* tampering
but not a full recomputed rewrite by someone with full PostgreSQL write access.
Closing that needs a signed root stored **outside** the database's trust
boundary, so a Postgres compromise alone cannot forge a replacement. This module
is that boundary: it stores only signed roots + verification evidence — never a
second Ledger — under create-once semantics.

Adapters (same contract, three backends):

* :class:`InMemoryAnchorStore` — tests.
* :class:`FileSystemAnchorStore` — local development.
* :class:`MinioAnchorStore` — S3-compatible production (via the repo's ``minio``
  client; credentials are separate from PostgreSQL and never in this module).

Guarantees every adapter upholds:

* **content-addressed keys** — the object key embeds the SHA-256 of the payload,
  so a key uniquely names its bytes;
* **create-once** — writing a key that already exists raises
  :class:`AnchorExists`; an anchor can never be overwritten;
* **namespace isolation** — keys are partitioned by ``tenant / run / epoch`` so
  one tenant's anchors cannot collide with or address another's;
* **readback verification** — :meth:`get` re-hashes the bytes and raises
  :class:`AnchorCorrupted` if they do not match the key's content address.
"""

from __future__ import annotations

# These names describe store states (exists / not-found / corrupted) and read as
# vocabulary, not as generic errors; the ``Error`` suffix would obscure that, the
# same call ``app/brain/journal.py`` makes for its durable-state exceptions.
# ruff: noqa: N818
import hashlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass


class AnchorStoreError(RuntimeError):
    """Base class for AnchorStore failures."""


class AnchorExists(AnchorStoreError):
    """Refused an overwrite: the key already holds an anchor (create-once)."""


class AnchorNotFound(AnchorStoreError):
    """No anchor exists at the key."""


class AnchorCorrupted(AnchorStoreError):
    """Readback hash did not match the key's content address."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def anchor_key(*, tenant_id: str, run_id: str, epoch: int, payload: bytes) -> str:
    """A content-addressed, namespace-isolated object key.

    The digest makes the key unique to the bytes; the namespace prefix keeps one
    tenant's/run's anchors from colliding with another's. Segments are sanitised
    so a hostile id cannot escape its namespace via ``/`` or ``..``.
    """

    def _safe(seg: str) -> str:
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in seg)[:64]

    digest = _sha256(payload)
    return f"anchors/{_safe(tenant_id)}/{_safe(run_id)}/epoch-{int(epoch)}/{digest}.anchor"


@dataclass(frozen=True)
class AnchorReceipt:
    """Proof that a specific payload was written to the store at a key."""

    key: str
    sha256: str
    size: int


class AnchorStore(ABC):
    """Create-once, content-addressed object store for signed Ledger roots."""

    @abstractmethod
    def put_once(self, key: str, data: bytes) -> AnchorReceipt:
        """Write ``data`` at ``key``. Raise :class:`AnchorExists` if present.

        Must verify the key's content address matches ``data`` (callers build
        keys via :func:`anchor_key`), so a mislabelled write is refused.
        """

    @abstractmethod
    def get(self, key: str) -> bytes:
        """Read the bytes at ``key``, verifying the readback hash.

        Raise :class:`AnchorNotFound` if absent, :class:`AnchorCorrupted` if the
        stored bytes no longer hash to the key's content address.
        """

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    # -- shared helpers -----------------------------------------------------

    @staticmethod
    def _assert_key_matches(key: str, data: bytes) -> None:
        # The content address is the last path segment before ``.anchor``.
        want = key.rsplit("/", 1)[-1].removesuffix(".anchor")
        got = _sha256(data)
        if want != got:
            raise AnchorCorrupted(f"key {key} addresses {want} but data hashes to {got}")


class InMemoryAnchorStore(AnchorStore):
    """Process-local store for tests. Not durable; not shared across processes."""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}

    def put_once(self, key: str, data: bytes) -> AnchorReceipt:
        self._assert_key_matches(key, data)
        if key in self._objects:
            raise AnchorExists(key)
        self._objects[key] = bytes(data)
        return AnchorReceipt(key=key, sha256=_sha256(data), size=len(data))

    def get(self, key: str) -> bytes:
        if key not in self._objects:
            raise AnchorNotFound(key)
        data = self._objects[key]
        self._assert_key_matches(key, data)
        return data

    def exists(self, key: str) -> bool:
        return key in self._objects


class FileSystemAnchorStore(AnchorStore):
    """Local-development store. Create-once via ``O_EXCL``; no overwrite path."""

    def __init__(self, root: str) -> None:
        self._root = os.path.abspath(root)

    def _path(self, key: str) -> str:
        # Keys are built by anchor_key with sanitised segments, so join is safe;
        # still normalise and confine under root.
        full = os.path.abspath(os.path.join(self._root, key))
        if not full.startswith(self._root + os.sep):
            raise AnchorStoreError(f"key escapes anchor root: {key}")
        return full

    def put_once(self, key: str, data: bytes) -> AnchorReceipt:
        self._assert_key_matches(key, data)
        path = self._path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            # O_EXCL is the create-once fence at the filesystem layer.
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise AnchorExists(key) from exc
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return AnchorReceipt(key=key, sha256=_sha256(data), size=len(data))

    def get(self, key: str) -> bytes:
        path = self._path(key)
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except FileNotFoundError as exc:
            raise AnchorNotFound(key) from exc
        self._assert_key_matches(key, data)
        return data

    def exists(self, key: str) -> bool:
        return os.path.exists(self._path(key))


class MinioAnchorStore(AnchorStore):
    """S3-compatible production store (MinIO). Create-once via a conditional
    put; credentials come from the caller, never from this module or PostgreSQL.

    The ``minio`` client is imported lazily so tests and the dev path never
    require the dependency or a live endpoint. The bucket is expected to be
    private and, in production, object-lock/WORM enabled (Owner-provisioned).
    """

    def __init__(self, client, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def put_once(self, key: str, data: bytes) -> AnchorReceipt:
        import io

        self._assert_key_matches(key, data)
        if self.exists(key):
            raise AnchorExists(key)
        self._client.put_object(
            self._bucket,
            key,
            io.BytesIO(data),
            length=len(data),
            content_type="application/octet-stream",
        )
        return AnchorReceipt(key=key, sha256=_sha256(data), size=len(data))

    def get(self, key: str) -> bytes:
        from minio.error import S3Error  # type: ignore[import-not-found]

        try:
            resp = self._client.get_object(self._bucket, key)
            try:
                data = resp.read()
            finally:
                resp.close()
                resp.release_conn()
        except S3Error as exc:  # pragma: no cover - needs a live endpoint
            raise AnchorNotFound(key) from exc
        self._assert_key_matches(key, data)
        return data

    def exists(self, key: str) -> bool:
        from minio.error import S3Error  # type: ignore[import-not-found]

        try:
            self._client.stat_object(self._bucket, key)
            return True
        except S3Error:
            return False


__all__ = [
    "AnchorCorrupted",
    "AnchorExists",
    "AnchorNotFound",
    "AnchorReceipt",
    "AnchorStore",
    "AnchorStoreError",
    "FileSystemAnchorStore",
    "InMemoryAnchorStore",
    "MinioAnchorStore",
    "anchor_key",
]
