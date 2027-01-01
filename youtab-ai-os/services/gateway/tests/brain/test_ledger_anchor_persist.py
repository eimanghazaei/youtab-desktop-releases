"""Persistence + configuration wiring for signed anchors.

Proves the DB metadata layer: anchor records persist and read tenant-scoped, the
keyring is rebuilt from the DB (driving rotation/revocation offline), the
append-only anchor trigger holds, the file-based signer loads a PEM key, and the
config factories fail closed when production config is absent.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from app.brain.anchor_store import InMemoryAnchorStore
from app.brain.contracts import BrainOutcome, BrainRequest, BrainResult, Principal
from app.brain.journal import STEP_CONTEXT_ASSEMBLED, BrainJournal
from app.brain.ledger_anchor import Ed25519FileSigner, create_anchor, verify_anchor
from app.brain.ledger_anchor_persist import (
    AnchorConfigError,
    anchor_store_from_env,
    load_anchor_store_key_scoped,
    load_keyring,
    record_anchor,
    register_signing_key,
    revoke_signing_key,
    signer_from_env,
)
from app.db.brain_models import (
    BrainLedgerAnchorRow,
    BrainLedgerSigningKey,
    BrainRun,
    BrainTraceEventRow,
)
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

_SIGNED_AT = "2026-08-23T10:00:00+00:00"


@pytest.fixture()
def factory():
    engine = create_engine(
        "sqlite://", future=True, poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    for tbl in (BrainRun, BrainTraceEventRow, BrainLedgerSigningKey, BrainLedgerAnchorRow):
        tbl.__table__.create(engine)
    return sessionmaker(bind=engine, future=True)


def _run(factory, run_id, *, tenant="t1", user="u1"):
    j = BrainJournal(run_id, session_factory=factory)
    j.open_run(
        BrainRequest(
            request_id="r1",
            principal=Principal(tenant_id=tenant, user_id=user, surface="chat"),
            utterance="hi",
            thread_id="th1",
        ),
        identity_revision=1,
    )
    j.append(STEP_CONTEXT_ASSEMBLED, {"n": 1})
    j.close_run(BrainResult(brain_run_id=run_id, outcome=BrainOutcome.COMPLETED, content="ok"))


def _signer_and_register(factory, key_id="k1"):
    priv = Ed25519PrivateKey.generate()
    signer = Ed25519FileSigner(key_id=key_id, private_key=priv)
    register_signing_key(
        key_id=key_id,
        public_key=signer.public_key,
        fingerprint=signer.fingerprint,
        session_factory=factory,
    )
    return signer


def test_anchor_persists_and_verifies_with_db_keyring(factory):
    _run(factory, "run-1", tenant="t1")
    store = InMemoryAnchorStore()
    signer = _signer_and_register(factory)
    rec = create_anchor(
        tenant_id="t1",
        brain_run_id="run-1",
        epoch=0,
        signer=signer,
        store=store,
        signed_at=_SIGNED_AT,
        session_factory=factory,
    )
    record_anchor(rec, session_factory=factory)
    # store key readable only for the owning tenant
    key = load_anchor_store_key_scoped(
        brain_run_id="run-1", tenant_id="t1", epoch=0, session_factory=factory
    )
    assert key == rec.store_key
    # keyring rebuilt from the DB verifies the anchor offline
    v = verify_anchor(
        store_key=key,
        store=store,
        keyring=load_keyring(session_factory=factory),
        expected_tenant_id="t1",
        expected_run_id="run-1",
        session_factory=factory,
    )
    assert v.ok is True


def test_anchor_store_key_read_is_tenant_scoped(factory):
    _run(factory, "run-1", tenant="t1")
    store = InMemoryAnchorStore()
    signer = _signer_and_register(factory)
    rec = create_anchor(
        tenant_id="t1",
        brain_run_id="run-1",
        epoch=0,
        signer=signer,
        store=store,
        signed_at=_SIGNED_AT,
        session_factory=factory,
    )
    record_anchor(rec, session_factory=factory)
    assert (
        load_anchor_store_key_scoped(
            brain_run_id="run-1", tenant_id="t2", epoch=0, session_factory=factory
        )
        is None
    )


def test_db_revocation_drives_offline_verification(factory):
    _run(factory, "run-1", tenant="t1")
    store = InMemoryAnchorStore()
    signer = _signer_and_register(factory)
    rec = create_anchor(
        tenant_id="t1",
        brain_run_id="run-1",
        epoch=0,
        signer=signer,
        store=store,
        signed_at=_SIGNED_AT,
        session_factory=factory,
    )
    record_anchor(rec, session_factory=factory)
    # revoke AFTER signing → still verifies (historical evidence)
    revoke_signing_key(
        key_id="k1",
        revoked_at=datetime.fromisoformat(_SIGNED_AT) + timedelta(days=1),
        session_factory=factory,
    )
    v1 = verify_anchor(
        store_key=rec.store_key,
        store=store,
        keyring=load_keyring(session_factory=factory),
        expected_tenant_id="t1",
        expected_run_id="run-1",
        session_factory=factory,
    )
    assert v1.ok is True
    # revoke BEFORE signing → rejected
    revoke_signing_key(
        key_id="k1",
        revoked_at=datetime.fromisoformat(_SIGNED_AT) - timedelta(days=1),
        session_factory=factory,
    )
    v2 = verify_anchor(
        store_key=rec.store_key,
        store=store,
        keyring=load_keyring(session_factory=factory),
        expected_tenant_id="t1",
        expected_run_id="run-1",
        session_factory=factory,
    )
    assert v2.ok is False and v2.reason == "key_revoked_before_signing"


def test_persisted_anchor_row_is_append_only(factory):
    _run(factory, "run-1", tenant="t1")
    store = InMemoryAnchorStore()
    signer = _signer_and_register(factory)
    rec = create_anchor(
        tenant_id="t1",
        brain_run_id="run-1",
        epoch=0,
        signer=signer,
        store=store,
        signed_at=_SIGNED_AT,
        session_factory=factory,
    )
    record_anchor(rec, session_factory=factory)
    with factory() as db, pytest.raises(Exception):  # noqa: B017 — trigger refusal
        db.execute(
            text("UPDATE brain_ledger_anchor SET merkle_root='x' WHERE brain_run_id='run-1'")
        )
        db.commit()


# -- config-wired factories (fail-closed) -----------------------------------


def test_memory_backend_is_default():
    from app.brain.anchor_store import InMemoryAnchorStore as _M

    assert isinstance(anchor_store_from_env({}), _M)


def test_filesystem_backend_requires_root():
    with pytest.raises(AnchorConfigError):
        anchor_store_from_env({"SIMORGH_ANCHOR_BACKEND": "filesystem"})


def test_minio_backend_fails_closed_without_credentials():
    with pytest.raises(AnchorConfigError):
        anchor_store_from_env({"SIMORGH_ANCHOR_BACKEND": "minio"})


def test_signer_fails_closed_without_key_config():
    with pytest.raises(AnchorConfigError):
        signer_from_env({})


def test_file_based_signer_loads_a_pem_key(tmp_path):
    priv = Ed25519PrivateKey.generate()
    pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    keyfile = tmp_path / "signing.pem"
    keyfile.write_bytes(pem)
    signer = signer_from_env(
        {
            "SIMORGH_ANCHOR_SIGNING_KEY_ID": "prod-k1",
            "SIMORGH_ANCHOR_SIGNING_KEY_PATH": str(keyfile),
        }
    )
    assert signer.key_id == "prod-k1"
    sig = signer.sign(b"payload")
    signer.public_key.verify(sig, b"payload")  # round-trips
