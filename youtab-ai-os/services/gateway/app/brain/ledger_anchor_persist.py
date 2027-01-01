"""Persistence + configuration wiring for signed Ledger anchors.

Bridges the anchoring engine (:mod:`app.brain.ledger_anchor`,
:mod:`app.brain.anchor_store`) to PostgreSQL metadata and to configuration:

* :func:`record_anchor` writes the signed-root pointer row (append-only).
* :func:`register_signing_key` / :func:`rotate_signing_key` /
  :func:`revoke_signing_key` manage PUBLIC key metadata (never private keys).
* :func:`load_keyring` rebuilds an offline-verifiable :class:`KeyRing` from the
  DB — including rotation/revocation state — so verification needs no live key.
* :func:`load_anchor_store_key_scoped` reads an anchor's store key only for the
  owning tenant (ND-09 fail-closed).
* :func:`anchor_store_from_env` / :func:`signer_from_env` build the AnchorStore
  and signer from configuration. Production backends (MinIO WORM bucket, the
  installed Ed25519 key) fail closed when their required config is absent —
  activation is Owner-provisioned, but the wiring is complete and tested here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from app.brain.anchor_store import (
    AnchorStore,
    FileSystemAnchorStore,
    InMemoryAnchorStore,
    MinioAnchorStore,
)
from app.brain.ledger_anchor import (
    AnchorError,
    AnchorRecord,
    Ed25519FileSigner,
    KeyEntry,
    KeyRing,
)
from app.db.brain_models import BrainLedgerAnchorRow, BrainLedgerSigningKey
from app.db.database import SessionLocal
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from sqlalchemy import select


class AnchorConfigError(AnchorError):
    """Configuration required for the selected backend was missing (fail-closed)."""


# -- metadata persistence ---------------------------------------------------


def record_anchor(anchor: AnchorRecord, *, session_factory=SessionLocal) -> None:
    """Persist a signed-root pointer. Append-only (DB trigger enforces it)."""

    with session_factory() as db:
        db.add(
            BrainLedgerAnchorRow(
                anchor_id=anchor.store_sha256[:80],
                tenant_id=anchor.tenant_id,
                brain_run_id=anchor.brain_run_id,
                epoch=anchor.epoch,
                merkle_root=anchor.merkle_root,
                event_count=anchor.event_count,
                prev_anchor_sha256=anchor.prev_anchor_sha256,
                key_id=anchor.key_id,
                fingerprint=anchor.fingerprint,
                signed_at=anchor.signed_at,
                hash_version=anchor.version,
                signature_hex=anchor.signature_hex,
                store_key=anchor.store_key,
                store_sha256=anchor.store_sha256,
            )
        )
        db.commit()


def load_anchor_store_key_scoped(
    *, brain_run_id: str, tenant_id: str, epoch: int, session_factory=SessionLocal
) -> str | None:
    """The AnchorStore key for a run/epoch, only if owned by ``tenant_id``.

    Fail-closed tenant isolation (ND-09): a cross-tenant lookup returns ``None``.
    """

    with session_factory() as db:
        row = db.execute(
            select(BrainLedgerAnchorRow.store_key).where(
                BrainLedgerAnchorRow.brain_run_id == brain_run_id,
                BrainLedgerAnchorRow.tenant_id == tenant_id,
                BrainLedgerAnchorRow.epoch == epoch,
            )
        ).one_or_none()
        return row[0] if row is not None else None


# -- signing-key registry (public metadata only) ----------------------------


def register_signing_key(
    *,
    key_id: str,
    public_key: Ed25519PublicKey,
    fingerprint: str,
    algorithm: str = "ed25519",
    session_factory=SessionLocal,
) -> None:
    pem = public_key.public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode("utf-8")
    with session_factory() as db:
        db.add(
            BrainLedgerSigningKey(
                key_id=key_id,
                algorithm=algorithm,
                public_key_pem=pem,
                fingerprint=fingerprint,
                status="active",
            )
        )
        db.commit()


def rotate_signing_key(*, key_id: str, session_factory=SessionLocal) -> None:
    with session_factory() as db:
        row = db.get(BrainLedgerSigningKey, key_id)
        if row is not None and row.status == "active":
            row.status = "rotated"
            db.commit()


def revoke_signing_key(*, key_id: str, revoked_at, session_factory=SessionLocal) -> None:
    with session_factory() as db:
        row = db.get(BrainLedgerSigningKey, key_id)
        if row is not None:
            row.status = "revoked"
            row.revoked_at = revoked_at
            db.commit()


def load_keyring(*, session_factory=SessionLocal) -> KeyRing:
    """Rebuild an offline-verifiable keyring from the DB, including rotation and
    revocation state (public keys only)."""

    with session_factory() as db:
        rows = db.execute(select(BrainLedgerSigningKey)).scalars().all()
        entries: list[KeyEntry] = []
        for r in rows:
            pub = serialization.load_pem_public_key(r.public_key_pem.encode("utf-8"))
            if not isinstance(pub, Ed25519PublicKey):
                continue
            entries.append(
                KeyEntry(
                    key_id=r.key_id,
                    public_key=pub,
                    fingerprint=r.fingerprint,
                    status=r.status,
                    revoked_at=r.revoked_at,
                )
            )
    return KeyRing(entries)


# -- configuration-wired factories ------------------------------------------


def anchor_store_from_env(env: Mapping[str, str] | None = None) -> AnchorStore:
    """Build the AnchorStore from configuration.

    ``SIMORGH_ANCHOR_BACKEND`` selects ``memory`` (default; tests),
    ``filesystem`` (dev; needs ``SIMORGH_ANCHOR_FS_ROOT``), or ``minio`` (prod;
    needs endpoint/bucket/credentials). Production backends **fail closed** if
    their config is absent — the Owner provisions the WORM bucket + credentials,
    and this wiring refuses to silently fall back to a weaker store.
    """

    cfg: Mapping[str, str] = os.environ if env is None else env
    backend = cfg.get("SIMORGH_ANCHOR_BACKEND", "memory")
    if backend == "memory":
        return InMemoryAnchorStore()
    if backend == "filesystem":
        root = cfg.get("SIMORGH_ANCHOR_FS_ROOT")
        if not root:
            raise AnchorConfigError("SIMORGH_ANCHOR_FS_ROOT required for filesystem backend")
        return FileSystemAnchorStore(root)
    if backend == "minio":
        endpoint = cfg.get("SIMORGH_ANCHOR_S3_ENDPOINT")
        bucket = cfg.get("SIMORGH_ANCHOR_S3_BUCKET")
        access = cfg.get("SIMORGH_ANCHOR_S3_ACCESS_KEY")
        secret = cfg.get("SIMORGH_ANCHOR_S3_SECRET_KEY")
        if not (endpoint and bucket and access and secret):
            raise AnchorConfigError(
                "minio backend requires SIMORGH_ANCHOR_S3_ENDPOINT/BUCKET/ACCESS_KEY/SECRET_KEY "
                "(Owner-provisioned WORM bucket + credentials)"
            )
        from minio import Minio  # lazy: prod-only dependency path

        secure = cfg.get("SIMORGH_ANCHOR_S3_SECURE", "true").lower() != "false"
        client = Minio(endpoint, access_key=access, secret_key=secret, secure=secure)
        return MinioAnchorStore(client, bucket)
    raise AnchorConfigError(f"unknown anchor backend: {backend!r}")


def signer_from_env(env: Mapping[str, str] | None = None) -> Ed25519FileSigner:
    """Build the Ed25519 signer from a file-based secret.

    Requires ``SIMORGH_ANCHOR_SIGNING_KEY_ID`` and
    ``SIMORGH_ANCHOR_SIGNING_KEY_PATH`` (a PEM private key on a secret mount,
    never in the repo/DB/logs/args). Fails closed if unset — production key
    installation is Owner-controlled.
    """

    cfg: Mapping[str, str] = os.environ if env is None else env
    key_id = cfg.get("SIMORGH_ANCHOR_SIGNING_KEY_ID")
    path = cfg.get("SIMORGH_ANCHOR_SIGNING_KEY_PATH")
    if not (key_id and path):
        raise AnchorConfigError(
            "signing requires SIMORGH_ANCHOR_SIGNING_KEY_ID + SIMORGH_ANCHOR_SIGNING_KEY_PATH "
            "(Owner-installed key on a secret mount)"
        )
    return Ed25519FileSigner.from_pem_file(key_id=key_id, path=path)


__all__ = [
    "AnchorConfigError",
    "anchor_store_from_env",
    "load_anchor_store_key_scoped",
    "load_keyring",
    "record_anchor",
    "register_signing_key",
    "revoke_signing_key",
    "rotate_signing_key",
    "signer_from_env",
]
