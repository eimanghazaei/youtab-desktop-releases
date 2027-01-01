"""Space identity: determinism, the ADR formula, versioning, full record.

These are pure (no PostgreSQL): identity is a function of a descriptor, so it can
be proven without a database, pgvector, or a real model.

ND mapping:
* ND-02 — distinct provider descriptors yield distinct space ids.
* ND-05 — space id is derived from the descriptor's fields, not a model branch.
* ND-07 — identical descriptors yield an identical space id across processes.
* ND-10 — the descriptor is versioned; an unsupported major fails explicitly.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys

import pytest
from app.memory.embedding.identity import (
    EmbeddingIdentity,
    EngineDescriptor,
    IncompatibleDescriptorVersionError,
    canonical_json,
    compute_space_id,
    require_supported_descriptor,
    source_hash_of,
)


def test_space_id_matches_the_adr_formula_exactly():
    """sha256(canonical_json(provider, model, dim, normalization, preprocess_ver))[:16]."""

    d = EngineDescriptor(
        provider="fastembed",
        model="BAAI/bge-small-en-v1.5",
        dim=384,
        normalization="l2",
        preprocess_ver="1",
    )
    expected_payload = canonical_json(
        {
            "provider": "fastembed",
            "model": "BAAI/bge-small-en-v1.5",
            "dim": 384,
            "normalization": "l2",
            "preprocess_ver": "1",
        }
    )
    expected = hashlib.sha256(expected_payload.encode("utf-8")).hexdigest()[:16]
    assert d.space_id == expected
    assert compute_space_id(d) == expected
    assert len(d.space_id) == 16


def test_is_semantic_and_descriptor_version_are_not_space_inputs():
    """Two descriptors differing only in is_semantic / version share a space id.

    ADR-0052: ``is_semantic`` is a property of the provider and is never a space
    input; the descriptor schema version likewise must not repartition a space.
    """

    base = EngineDescriptor(provider="p", model="m", dim=8)
    flipped = EngineDescriptor(provider="p", model="m", dim=8, is_semantic=False)
    versioned = EngineDescriptor(provider="p", model="m", dim=8, descriptor_version="1.5")
    assert base.space_id == flipped.space_id == versioned.space_id


def test_distinct_descriptors_yield_distinct_space_ids():
    """ND-02: provider, model, dim, normalization and preprocess each move the id."""

    ref = EngineDescriptor(provider="fastembed", model="m", dim=8)
    variants = [
        EngineDescriptor(provider="deterministic", model="m", dim=8),  # provider
        EngineDescriptor(provider="fastembed", model="other", dim=8),  # model
        EngineDescriptor(provider="fastembed", model="m", dim=16),  # dim
        EngineDescriptor(provider="fastembed", model="m", dim=8, normalization="none"),
        EngineDescriptor(provider="fastembed", model="m", dim=8, preprocess_ver="2"),
    ]
    ids = {ref.space_id} | {v.space_id for v in variants}
    # ref + 5 genuinely distinct spaces
    assert len(ids) == 6


def test_space_id_is_deterministic_across_processes():
    """ND-07: a fresh interpreter computes the identical id — no clock, no uuid."""

    in_process = EngineDescriptor(
        provider="fastembed", model="BAAI/bge-small-en-v1.5", dim=384
    ).space_id

    probe = (
        "from app.memory.embedding.identity import EngineDescriptor;"
        "print(EngineDescriptor(provider='fastembed',"
        "model='BAAI/bge-small-en-v1.5', dim=384).space_id)"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == in_process


def test_canonical_json_is_key_order_independent():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_full_identity_record_carries_every_field(monkeypatch):
    """An embedded object retains its complete identity + ownership scope."""

    d = EngineDescriptor(
        provider="deterministic",
        model="det-v1",
        dim=8,
        normalization="l2",
        preprocess_ver="3",
        descriptor_version="1.2",
        is_semantic=True,
    )
    ident = EmbeddingIdentity.for_text(
        d,
        text="the capital of France is Paris",
        tenant_id="tenant-1",
        user_id="user-9",
        agent_id="agent-7",
    )
    assert ident.space_id == d.space_id
    assert ident.provider == "deterministic"
    assert ident.model == "det-v1"
    assert ident.dim == 8
    assert ident.normalization == "l2"
    assert ident.preprocess_ver == "3"
    assert ident.descriptor_version == "1.2"
    assert ident.is_semantic is True
    assert ident.source_hash == source_hash_of("the capital of France is Paris")
    assert ident.tenant_id == "tenant-1"
    assert ident.user_id == "user-9"
    assert ident.agent_id == "agent-7"
    assert ident.generated_at is not None


def test_descriptor_version_compatibility_admits_same_major():
    # supported major = 1: 1.0 and 1.9 are fine.
    require_supported_descriptor("1.0", supported_major=1)
    require_supported_descriptor("1.9", supported_major=1)


def test_descriptor_version_rejects_unsupported_major():
    """ND-10 negative: a newer major is an explicit incompatibility, not a guess."""

    with pytest.raises(IncompatibleDescriptorVersionError):
        require_supported_descriptor("2.0", supported_major=1)
