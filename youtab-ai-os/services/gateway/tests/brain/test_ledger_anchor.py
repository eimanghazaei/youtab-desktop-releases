"""Signed, independently-anchored Ledger roots — adversarial proof.

Proves detection/refusal for every required vector, plus key rotation/revocation,
offline verification, create-once semantics, and — the point of the whole slice —
a full recomputed-chain rewrite by a party with full PostgreSQL write access but
no signing key and no AnchorStore credentials.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest
from app.brain.anchor_store import (
    AnchorExists,
    FileSystemAnchorStore,
    InMemoryAnchorStore,
    anchor_key,
)
from app.brain.contracts import BrainOutcome, BrainRequest, BrainResult, Principal
from app.brain.journal import STEP_CONTEXT_ASSEMBLED, STEP_ENGINE_SELECTED, BrainJournal
from app.brain.ledger_anchor import (
    ANCHOR_VERSION,
    KeyEntry,
    KeyRing,
    create_anchor,
    generate_test_keypair,
    merkle_root,
    public_fingerprint,
    verify_anchor,
)
from app.brain.ledger_hashchain import HASH_VERSION, event_hash, genesis_root
from app.db.brain_models import BrainRun, BrainTraceEventRow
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
    BrainRun.__table__.create(engine)
    BrainTraceEventRow.__table__.create(engine)
    return sessionmaker(bind=engine, future=True)


def _run(factory, run_id, *, tenant="t1", user="u1", extra=2):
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
    for k in range(extra):
        j.append(STEP_ENGINE_SELECTED, {"k": k})
    j.close_run(BrainResult(brain_run_id=run_id, outcome=BrainOutcome.COMPLETED, content="ok"))


def _anchor(factory, store, signer, run="run-1", tenant="t1", prev=None):
    return create_anchor(
        tenant_id=tenant,
        brain_run_id=run,
        epoch=0,
        signer=signer,
        store=store,
        prev_anchor_sha256=prev,
        signed_at=_SIGNED_AT,
        session_factory=factory,
    )


def _drop_trigger(factory):
    # Simulate an attacker with full DB write access: drop both the row-
    # immutability and post-terminal-append guards so we can prove the *anchor*
    # (not the DB triggers) is what catches the tamper.
    with factory() as db:
        db.execute(text("DROP TRIGGER IF EXISTS trg_brain_trace_row_is_immutable"))
        db.execute(text("DROP TRIGGER IF EXISTS trg_brain_trace_no_post_terminal_append"))
        db.commit()


def _verify(factory, store, keyring, rec, *, tenant="t1", run="run-1", prev=None):
    return verify_anchor(
        store_key=rec.store_key,
        store=store,
        keyring=keyring,
        expected_tenant_id=tenant,
        expected_run_id=run,
        expected_prev_anchor_sha256=prev,
        session_factory=factory,
    )


# -- happy path + merkle ----------------------------------------------------


def test_merkle_root_is_deterministic_and_order_sensitive():
    assert merkle_root(["a", "b", "c"]) == merkle_root(["a", "b", "c"])
    assert merkle_root(["a", "b", "c"]) != merkle_root(["a", "c", "b"])
    assert merkle_root([]) == merkle_root([])


def test_valid_anchor_verifies_offline(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    v = _verify(factory, store, KeyRing([entry]), rec)
    assert v.ok is True and v.reason is None


# -- tamper vectors (chain edits change the recomputed root) ----------------


# The anchor's Merkle root is over the ``event_hash`` leaves. A pure detail edit
# with a stale event_hash is caught by the 0098 hash chain; the anchor catches
# any change to the *hash leaves* — reorder, deletion, insertion, and the full
# recomputed rewrite. These mutate event_hash directly (what a rewrite does).
@pytest.mark.parametrize(
    "mutate_sql,params",
    [
        (
            "UPDATE brain_trace_event SET event_hash=:h WHERE brain_run_id='run-1' AND step_index=1",
            {"h": "f" * 64},
        ),  # hash mutation
        (
            "UPDATE brain_trace_event SET event_hash=(SELECT event_hash FROM brain_trace_event WHERE brain_run_id='run-1' AND step_index=2) WHERE brain_run_id='run-1' AND step_index=1",
            {},
        ),  # reorder (dup leaf)
    ],
)
def test_hash_leaf_tamper_is_detected_as_root_mismatch(factory, mutate_sql, params):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    _drop_trigger(factory)
    with factory() as db:
        db.execute(text(mutate_sql), params)
        db.commit()
    v = _verify(factory, store, KeyRing([entry]), rec)
    assert v.ok is False and v.reason == "root_mismatch"


def test_deletion_is_detected(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    _drop_trigger(factory)
    with factory() as db:
        db.execute(
            text("DELETE FROM brain_trace_event WHERE brain_run_id='run-1' AND step_index=1")
        )
        db.commit()
    v = _verify(factory, store, KeyRing([entry]), rec)
    assert v.ok is False and v.reason in {"root_mismatch", "event_count_mismatch"}


def test_insertion_is_detected(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    _drop_trigger(factory)  # attacker bypasses the post-terminal-append guard
    with factory() as db:
        db.execute(
            text(
                "INSERT INTO brain_trace_event (brain_run_id,step_index,step,detail,occurred_at,event_hash,prev_hash,hash_version) "
                "VALUES ('run-1',99,'engine_selected',CAST('{}' AS JSON),CURRENT_TIMESTAMP,'x','y',1)"
            )
        )
        db.commit()
    v = _verify(factory, store, KeyRing([entry]), rec)
    assert v.ok is False and v.reason in {"root_mismatch", "event_count_mismatch"}


def test_full_recomputed_rewrite_without_signing_key_is_detected(factory):
    """The core guarantee: an attacker with full DB write access rewrites every
    event AND recomputes the whole hash chain consistently — but cannot re-sign
    a new Merkle root (no private key) or overwrite the store anchor. The signed
    root still reflects the original chain, so verification fails."""

    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    _drop_trigger(factory)
    with factory() as db:
        rows = db.execute(
            text(
                "SELECT step_index, step FROM brain_trace_event WHERE brain_run_id='run-1' ORDER BY step_index"
            )
        ).all()
        prev = genesis_root("run-1")
        for idx, step in rows:
            h = event_hash(
                brain_run_id="run-1",
                step_index=idx,
                step=step,
                detail={"rewritten": idx},
                prev_hash=prev,
                hash_version=HASH_VERSION,
            )
            db.execute(
                text(
                    "UPDATE brain_trace_event SET detail=:d, event_hash=:h, prev_hash=:p "
                    "WHERE brain_run_id='run-1' AND step_index=:i"
                ),
                {"d": '{"rewritten": %d}' % idx, "h": h, "p": prev, "i": idx},
            )
            prev = h
        db.commit()
    # The rewritten chain is internally consistent (hash-chain verify passes)...
    from app.brain.ledger_hashchain import verify_hash_chain

    assert verify_hash_chain("run-1", session_factory=factory).intact is True
    # ...but the signed anchor still catches it.
    v = _verify(factory, store, KeyRing([entry]), rec)
    assert v.ok is False and v.reason == "root_mismatch"


# -- signature / key vectors ------------------------------------------------


def test_forged_signature_is_detected(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    # forge: rewrite the stored envelope's signature under a new content key
    forged = json.dumps({"payload": rec.payload.decode(), "signature": "00" * 64}).encode()
    key = anchor_key(tenant_id="t1", run_id="run-1", epoch=0, payload=forged)
    store.put_once(key, forged)
    rec2 = type(rec)(**{**rec.__dict__, "store_key": key})
    v = _verify(factory, store, KeyRing([entry]), rec2)
    assert v.ok is False and v.reason == "bad_signature"


def test_wrong_key_is_detected(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, _ = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    # keyring advertises k1 but with a DIFFERENT public key
    other = Ed25519PrivateKey.generate().public_key()
    wrong = KeyEntry(
        key_id="k1", public_key=other, fingerprint=public_fingerprint(other), status="active"
    )
    v = _verify(factory, store, KeyRing([wrong]), rec)
    assert v.ok is False and v.reason in {"fingerprint_mismatch", "bad_signature"}


def test_unknown_key_is_detected(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, _ = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    v = _verify(factory, store, KeyRing([]), rec)  # empty keyring
    assert v.ok is False and v.reason == "unknown_key"


def test_revoked_key_after_signing_still_verifies(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    revoked_later = KeyEntry(
        **{
            **entry.__dict__,
            "status": "revoked",
            "revoked_at": datetime.fromisoformat(_SIGNED_AT) + timedelta(days=1),
        }
    )
    v = _verify(factory, store, KeyRing([revoked_later]), rec)
    assert v.ok is True  # signed before revocation → historical evidence stays valid


def test_revoked_key_before_signing_is_rejected(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    revoked_before = KeyEntry(
        **{
            **entry.__dict__,
            "status": "revoked",
            "revoked_at": datetime.fromisoformat(_SIGNED_AT) - timedelta(days=1),
        }
    )
    v = _verify(factory, store, KeyRing([revoked_before]), rec)
    assert v.ok is False and v.reason == "key_revoked_before_signing"


def test_rotation_preserves_historical_verification(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    old_signer, old_entry = generate_test_keypair("k-old")
    rec_old = _anchor(factory, store, old_signer)
    # rotate: k-old marked rotated, k-new active; both public keys retained
    _run(factory, "run-2")
    new_signer, new_entry = generate_test_keypair("k-new")
    rec_new = create_anchor(
        tenant_id="t1",
        brain_run_id="run-2",
        epoch=0,
        signer=new_signer,
        store=store,
        signed_at=_SIGNED_AT,
        session_factory=factory,
    )
    ring = KeyRing([KeyEntry(**{**old_entry.__dict__, "status": "rotated"}), new_entry])
    assert _verify(factory, store, ring, rec_old).ok is True
    assert _verify(factory, store, ring, rec_new, run="run-2").ok is True


# -- version / anchor-store vectors -----------------------------------------


def test_version_downgrade_is_refused(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    # craft an envelope with an unknown (older) version, re-signed properly
    claim = json.loads(rec.payload)
    claim["v"] = ANCHOR_VERSION - 1
    payload = json.dumps(claim, sort_keys=True, separators=(",", ":")).encode()
    sig = signer.sign(payload)
    env = json.dumps({"payload": payload.decode(), "signature": sig.hex()}).encode()
    key = anchor_key(tenant_id="t1", run_id="run-1", epoch=0, payload=env)
    store.put_once(key, env)
    rec2 = type(rec)(**{**rec.__dict__, "store_key": key})
    v = _verify(factory, store, KeyRing([entry]), rec2)
    assert v.ok is False and v.reason == "version_unsupported"


def test_anchor_overwrite_is_refused_create_once(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, _ = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    with pytest.raises(AnchorExists):
        store.put_once(rec.store_key, store.get(rec.store_key))


def test_missing_anchor_is_detected(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer)
    empty = InMemoryAnchorStore()  # anchor never written here
    v = _verify(factory, empty, KeyRing([entry]), rec)
    assert v.ok is False and v.reason == "anchor_missing"


def test_tenant_substitution_is_detected(factory):
    _run(factory, "run-1", tenant="t1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer, tenant="t1")
    v = _verify(factory, store, KeyRing([entry]), rec, tenant="t2")  # verifier expects t2
    assert v.ok is False and v.reason == "tenant_mismatch"


def test_prev_anchor_rollback_is_detected(factory):
    _run(factory, "run-1")
    store = InMemoryAnchorStore()
    signer, entry = generate_test_keypair("k1")
    rec = _anchor(factory, store, signer, prev="prev-anchor-sha")
    # verifier expects a DIFFERENT prev-anchor (a rollback to an older chain)
    v = _verify(factory, store, KeyRing([entry]), rec, prev="some-other-prev")
    assert v.ok is False and v.reason == "prev_anchor_mismatch"


# -- AnchorStore adapters ---------------------------------------------------


def test_filesystem_store_is_create_once_and_readback_verified(tmp_path):
    store = FileSystemAnchorStore(str(tmp_path))
    data = b"hello-anchor"
    key = anchor_key(tenant_id="t1", run_id="r", epoch=0, payload=data)
    store.put_once(key, data)
    assert store.exists(key)
    assert store.get(key) == data
    with pytest.raises(AnchorExists):
        store.put_once(key, data)
    # corruption on disk is caught on readback
    from app.brain.anchor_store import AnchorCorrupted

    path = store._path(key)
    with open(path, "wb") as fh:
        fh.write(b"tampered")
    with pytest.raises(AnchorCorrupted):
        store.get(key)


def test_content_addressed_key_rejects_mislabelled_write():
    from app.brain.anchor_store import AnchorCorrupted

    store = InMemoryAnchorStore()
    key = anchor_key(tenant_id="t1", run_id="r", epoch=0, payload=b"A")
    with pytest.raises(AnchorCorrupted):
        store.put_once(key, b"B")  # key addresses A, data is B
