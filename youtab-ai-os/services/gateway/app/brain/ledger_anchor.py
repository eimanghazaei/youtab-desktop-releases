"""Signed, independently-anchored Cognitive Ledger roots.

The hash chain (0098) detects partial tampering; it cannot stop an attacker with
full PostgreSQL write access who recomputes the *entire* chain. This module
closes that: it computes a per-run (bounded-epoch) Merkle root over the chain,
signs it with an Ed25519 key held **outside** PostgreSQL, and writes the signed
root to an independent create-once :class:`AnchorStore`. Verification is offline
(stored public key + anchor evidence), so a Postgres compromise **without** the
signing key or the AnchorStore credentials cannot forge a valid anchor.

Key material discipline: private keys are loaded through a file-based secret
interface (:class:`Ed25519FileSigner`) and never stored in PostgreSQL, committed,
logged, or passed as process arguments. Only public metadata (key id, algorithm,
fingerprint, status) lives in the DB keyring, which drives rotation/revocation.
Historical roots signed before a key's revocation still verify; a root signed
*after* revocation is rejected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime

from app.brain.anchor_store import AnchorNotFound, AnchorStore, anchor_key
from app.db.brain_models import BrainTraceEventRow
from app.db.database import SessionLocal
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from sqlalchemy import select

#: Anchor payload schema version. A verifier refuses a version it does not know
#: (no silent downgrade).
ANCHOR_VERSION = 1
_ALGORITHM = "ed25519"


class AnchorError(RuntimeError):
    """Base class for anchoring/verification failures."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# -- Merkle root ------------------------------------------------------------


def merkle_root(leaves: list[str]) -> str:
    """A deterministic binary Merkle root over ordered hex leaves.

    Empty → a fixed domain-separated empty root. Odd levels duplicate the last
    node (standard). Leaf and node hashing are domain-separated so a leaf can
    never be reinterpreted as an internal node (second-preimage resistance).
    """

    if not leaves:
        return _sha256(b"simorgh-merkle|v1|empty")
    level = [hashlib.sha256(b"L:" + h.encode()).hexdigest() for h in leaves]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [
            hashlib.sha256(("N:" + level[i] + level[i + 1]).encode()).hexdigest()
            for i in range(0, len(level), 2)
        ]
    return level[0]


def _run_leaves(brain_run_id: str, *, session_factory) -> list[str]:
    with session_factory() as db:
        rows = db.execute(
            select(BrainTraceEventRow.event_hash)
            .where(BrainTraceEventRow.brain_run_id == brain_run_id)
            .order_by(BrainTraceEventRow.step_index.asc())
        ).all()
    return [r[0] for r in rows]


# -- signer + keyring -------------------------------------------------------


def public_fingerprint(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return _sha256(raw)


class Ed25519FileSigner:
    """Loads an Ed25519 private key from a PEM file and signs canonical bytes.

    The path comes from configuration/secret mounts, never from code. CI uses a
    generated test-only key written to a temp path; production keys are
    Owner-installed and never enter the repo, logs, or process arguments.
    """

    algorithm = _ALGORITHM

    def __init__(self, *, key_id: str, private_key: Ed25519PrivateKey) -> None:
        self.key_id = key_id
        self._private_key = private_key

    @classmethod
    def from_pem_file(cls, *, key_id: str, path: str, password: bytes | None = None):
        with open(path, "rb") as fh:
            key = serialization.load_pem_private_key(fh.read(), password=password)
        if not isinstance(key, Ed25519PrivateKey):
            raise AnchorError("signing key is not Ed25519")
        return cls(key_id=key_id, private_key=key)

    def sign(self, payload: bytes) -> bytes:
        return self._private_key.sign(payload)

    @property
    def public_key(self) -> Ed25519PublicKey:
        return self._private_key.public_key()

    @property
    def fingerprint(self) -> str:
        return public_fingerprint(self.public_key)


@dataclass(frozen=True)
class KeyEntry:
    key_id: str
    public_key: Ed25519PublicKey
    fingerprint: str
    status: str  # "active" | "rotated" | "revoked"
    revoked_at: datetime | None = None


class KeyRing:
    """Offline-verifiable public keys with rotation/revocation state.

    Verification uses only public material, so it works without the private key
    or any live service. Revocation is time-aware: a root signed *before*
    ``revoked_at`` still verifies; one signed after does not.
    """

    def __init__(self, entries: list[KeyEntry]) -> None:
        self._by_id = {e.key_id: e for e in entries}

    def get(self, key_id: str) -> KeyEntry | None:
        return self._by_id.get(key_id)


# -- anchor create / verify -------------------------------------------------


def _canonical_root_payload(
    *,
    tenant_id: str,
    brain_run_id: str,
    epoch: int,
    root: str,
    event_count: int,
    prev_anchor_sha256: str | None,
    key_id: str,
    fingerprint: str,
    signed_at: str,
    version: int = ANCHOR_VERSION,
) -> bytes:
    return json.dumps(
        {
            "v": version,
            "alg": _ALGORITHM,
            "tenant": tenant_id,
            "run": brain_run_id,
            "epoch": epoch,
            "merkle_root": root,
            "event_count": event_count,
            "prev_anchor": prev_anchor_sha256,
            "key_id": key_id,
            "fingerprint": fingerprint,
            "signed_at": signed_at,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass(frozen=True)
class AnchorRecord:
    """The signed-root evidence written to the AnchorStore (and mirrored in DB
    metadata). ``payload`` is the exact signed bytes; ``signature_hex`` signs it."""

    tenant_id: str
    brain_run_id: str
    epoch: int
    merkle_root: str
    event_count: int
    prev_anchor_sha256: str | None
    key_id: str
    fingerprint: str
    signed_at: str
    version: int
    payload: bytes
    signature_hex: str
    store_key: str
    store_sha256: str


def create_anchor(
    *,
    tenant_id: str,
    brain_run_id: str,
    epoch: int,
    signer: Ed25519FileSigner,
    store: AnchorStore,
    prev_anchor_sha256: str | None = None,
    signed_at: str,
    session_factory=SessionLocal,
) -> AnchorRecord:
    """Compute the run's Merkle root, sign it, and write it to the AnchorStore.

    ``signed_at`` is passed in (ISO-8601) rather than read from the clock so the
    operation is deterministic and testable. Fails closed: if the store write
    fails, no anchor is recorded.
    """

    leaves = _run_leaves(brain_run_id, session_factory=session_factory)
    root = merkle_root(leaves)
    payload = _canonical_root_payload(
        tenant_id=tenant_id,
        brain_run_id=brain_run_id,
        epoch=epoch,
        root=root,
        event_count=len(leaves),
        prev_anchor_sha256=prev_anchor_sha256,
        key_id=signer.key_id,
        fingerprint=signer.fingerprint,
        signed_at=signed_at,
    )
    signature = signer.sign(payload)
    envelope = json.dumps(
        {"payload": payload.decode("utf-8"), "signature": signature.hex()},
        separators=(",", ":"),
    ).encode("utf-8")
    key = anchor_key(tenant_id=tenant_id, run_id=brain_run_id, epoch=epoch, payload=envelope)
    receipt = store.put_once(key, envelope)  # create-once; raises on overwrite
    return AnchorRecord(
        tenant_id=tenant_id,
        brain_run_id=brain_run_id,
        epoch=epoch,
        merkle_root=root,
        event_count=len(leaves),
        prev_anchor_sha256=prev_anchor_sha256,
        key_id=signer.key_id,
        fingerprint=signer.fingerprint,
        signed_at=signed_at,
        version=ANCHOR_VERSION,
        payload=payload,
        signature_hex=signature.hex(),
        store_key=key,
        store_sha256=receipt.sha256,
    )


@dataclass(frozen=True)
class AnchorVerification:
    ok: bool
    reason: str | None  # machine-stable token when not ok


def verify_anchor(
    *,
    store_key: str,
    store: AnchorStore,
    keyring: KeyRing,
    expected_tenant_id: str,
    expected_run_id: str,
    expected_prev_anchor_sha256: str | None = None,
    session_factory=SessionLocal,
) -> AnchorVerification:
    """Offline verification of a signed anchor against the live chain.

    Detects (returns the first failing reason token): ``anchor_missing``,
    ``bad_envelope``, ``version_unsupported``, ``tenant_mismatch``,
    ``run_mismatch``, ``unknown_key``, ``fingerprint_mismatch``,
    ``key_revoked_before_signing``, ``bad_signature`` (covers forged signature,
    wrong key, and any payload edit), ``root_mismatch`` (covers content
    mutation, deletion, insertion, reordering, cross-run splice, and a full
    recomputed-chain rewrite — the DB root no longer matches the *signed* root),
    ``event_count_mismatch`` (stale anchor), and ``prev_anchor_mismatch``
    (rollback to an older valid chain / broken anchor linkage).
    """

    try:
        envelope = store.get(store_key)  # readback-verified bytes
    except AnchorNotFound:
        return AnchorVerification(False, "anchor_missing")

    try:
        outer = json.loads(envelope)
        payload = outer["payload"].encode("utf-8")
        signature = bytes.fromhex(outer["signature"])
        claim = json.loads(payload)
    except Exception:
        return AnchorVerification(False, "bad_envelope")

    if claim.get("v") != ANCHOR_VERSION:
        return AnchorVerification(False, "version_unsupported")
    if claim.get("tenant") != expected_tenant_id:
        return AnchorVerification(False, "tenant_mismatch")
    if claim.get("run") != expected_run_id:
        return AnchorVerification(False, "run_mismatch")

    entry = keyring.get(claim.get("key_id", ""))
    if entry is None:
        return AnchorVerification(False, "unknown_key")
    if entry.fingerprint != claim.get("fingerprint"):
        return AnchorVerification(False, "fingerprint_mismatch")
    # Revocation is time-aware: a root signed after the key was revoked is
    # rejected; one signed before stays valid.
    if entry.status == "revoked" and entry.revoked_at is not None:
        signed_at = claim.get("signed_at", "")
        if signed_at >= entry.revoked_at.isoformat():
            return AnchorVerification(False, "key_revoked_before_signing")

    # Signature check: any edit to the payload (content, root, count, key_id,
    # timestamp) or a forged/wrong-key signature fails here.
    try:
        entry.public_key.verify(signature, payload)
    except InvalidSignature:
        return AnchorVerification(False, "bad_signature")

    # The signed root must match the live chain recomputed now. A full DB
    # rewrite changes the recomputed root but cannot change the *signed* root
    # (no private key), so this catches it.
    leaves = _run_leaves(expected_run_id, session_factory=session_factory)
    live_root = merkle_root(leaves)
    if claim.get("merkle_root") != live_root:
        return AnchorVerification(False, "root_mismatch")
    if claim.get("event_count") != len(leaves):
        return AnchorVerification(False, "event_count_mismatch")
    if claim.get("prev_anchor") != expected_prev_anchor_sha256:
        return AnchorVerification(False, "prev_anchor_mismatch")

    return AnchorVerification(True, None)


def generate_test_keypair(key_id: str) -> tuple[Ed25519FileSigner, KeyEntry]:
    """CI/test only: a fresh in-process keypair (never a production key)."""

    priv = Ed25519PrivateKey.generate()
    signer = Ed25519FileSigner(key_id=key_id, private_key=priv)
    entry = KeyEntry(
        key_id=key_id,
        public_key=priv.public_key(),
        fingerprint=public_fingerprint(priv.public_key()),
        status="active",
    )
    return signer, entry


__all__ = [
    "ANCHOR_VERSION",
    "AnchorError",
    "AnchorRecord",
    "AnchorVerification",
    "Ed25519FileSigner",
    "KeyEntry",
    "KeyRing",
    "create_anchor",
    "generate_test_keypair",
    "merkle_root",
    "public_fingerprint",
    "verify_anchor",
]
