"""Durable identity for an embedding *space* (ADR-0052).

Two vectors are only comparable when they were produced by the same embedding
engine configured the same way. This module makes that comparability an
explicit, opaque, deterministic token — the ``embedding_space_id`` — so that a
vector from one engine/model/version can never be cosine-compared against a
vector from another *by accident*.

Design (verbatim from ADR-0052's decision summary)::

    embedding_space_id = sha256(
        canonical_json(provider, model, dim, normalization, preprocess_ver)
    )[:16]

Deliberate properties:

* **Opaque equality token.** The id is used *only* for equality. It is never
  parsed to recover the model — callers compare ``a.space_id == b.space_id``,
  never ``"fastembed" in space_id``.
* **Deterministic across processes and releases.** ``canonical_json`` sorts
  keys and uses fixed separators, so identical descriptors yield an identical
  id on any host, in any process, on any release (ND-07). No clock, no uuid,
  no locale, no dict-ordering leaks in.
* **``is_semantic`` is NOT a space input.** It is a property of the provider
  (ADR-0052). A semantic and a non-semantic space differ because their
  ``provider`` differs, not because a boolean was folded into the hash.
* **The descriptor is versioned** (ND-10). ``descriptor_version`` lets new
  providers extend the descriptor without breaking existing consumers, while
  an unsupported *major* surfaces an explicit incompatibility rather than a
  silent wrong comparison.

Nothing here reaches a database or a provider library; it is pure and cheap so
it can be exercised without PostgreSQL, pgvector, or fastembed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime

#: Bump the *minor* when a backward-compatible field is added to the descriptor
#: and the *major* only for a breaking change. Consumers admit any descriptor
#: whose major they support (see :func:`require_supported_descriptor`).
DESCRIPTOR_SCHEMA_VERSION = "1.0"

#: The exact tuple of fields that make two vectors commensurable. This is the
#: canonical space-id input set from ADR-0052 and MUST NOT drift: adding a field
#: here silently repartitions every stored vector.
SPACE_ID_FIELDS = ("provider", "model", "dim", "normalization", "preprocess_ver")

#: Length of the hex space id. 16 hex chars = 64 bits of sha256, which is the
#: ADR-mandated ``[:16]`` slice — enough to make an accidental collision between
#: two real descriptors effectively impossible while staying index-cheap.
SPACE_ID_LEN = 16


class IncompatibleDescriptorVersionError(RuntimeError):
    """Raised when a stored descriptor's major version is not supported.

    ND-10: an unsupported major must surface an *explicit* incompatibility, not
    a silent best-effort comparison against a descriptor the reader cannot
    interpret.
    """


def canonical_json(obj: object) -> str:
    """Serialise ``obj`` to a byte-stable JSON string.

    Sorted keys + fixed separators + ASCII escaping make the output identical
    across processes, releases, hosts and Python builds — the determinism the
    space id depends on. Never use ``json.dumps`` defaults here; a locale or a
    dict-ordering change would silently move every space id.
    """

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _descriptor_version_major(descriptor_version: str) -> int:
    return int(descriptor_version.split(".", 1)[0])


def require_supported_descriptor(descriptor_version: str, *, supported_major: int = 1) -> None:
    """Admit a descriptor whose major is supported; refuse a newer major.

    ND-10 negative side: a fixture descriptor with an unsupported major must
    fail loudly here rather than be compared as if commensurable.
    """

    major = _descriptor_version_major(descriptor_version)
    if major > supported_major:
        raise IncompatibleDescriptorVersionError(
            f"descriptor major version {major} is newer than the supported "
            f"major {supported_major}; refusing to treat its vectors as "
            "commensurable rather than comparing across an unknown space"
        )


@dataclass(frozen=True, slots=True)
class EngineDescriptor:
    """The identity of an embedding *space*, reported by an engine.

    ``space_id`` is derived from exactly the ADR-0052 fields. ``is_semantic``
    and ``descriptor_version`` travel with the descriptor for provenance and
    versioning but are deliberately *not* space-id inputs.
    """

    provider: str
    model: str
    dim: int
    normalization: str = "l2"
    preprocess_ver: str = "1"
    descriptor_version: str = DESCRIPTOR_SCHEMA_VERSION
    is_semantic: bool = True

    def space_inputs(self) -> dict[str, object]:
        """The exact ``{field: value}`` map hashed into the space id."""

        return {name: getattr(self, name) for name in SPACE_ID_FIELDS}

    @property
    def space_id(self) -> str:
        return compute_space_id(self)


def compute_space_id(descriptor: EngineDescriptor) -> str:
    """``sha256(canonical_json(provider, model, dim, normalization, preprocess_ver))[:16]``.

    Isolated as a free function (not just a property) so tests can assert the
    exact ADR formula against a hand-built input map without constructing an
    engine.
    """

    payload = canonical_json(descriptor.space_inputs())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:SPACE_ID_LEN]


def source_hash_of(text: str) -> str:
    """Content hash of the exact text that was embedded.

    Lets a re-index or an audit prove *which* text a stored vector came from
    without keeping the plaintext next to the vector.
    """

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
    """The full identity record that travels with one stored vector.

    This is the "metadata record keyed to the vector": every field needed to
    know which space a vector belongs to, who owns it, and what produced it.
    ``space_id`` is redundant with the descriptor fields by construction, but
    stored explicitly so the equality filter never has to recompute a hash on
    the read path.
    """

    space_id: str
    provider: str
    model: str
    dim: int
    normalization: str
    preprocess_ver: str
    descriptor_version: str
    is_semantic: bool
    source_hash: str
    generated_at: datetime
    tenant_id: str
    user_id: str | None
    agent_id: str | None

    @classmethod
    def for_text(
        cls,
        descriptor: EngineDescriptor,
        *,
        text: str,
        tenant_id: str,
        user_id: str | None = None,
        agent_id: str | None = None,
        generated_at: datetime | None = None,
    ) -> EmbeddingIdentity:
        """Build the identity for ``text`` embedded under ``descriptor``."""

        return cls(
            space_id=descriptor.space_id,
            provider=descriptor.provider,
            model=descriptor.model,
            dim=descriptor.dim,
            normalization=descriptor.normalization,
            preprocess_ver=descriptor.preprocess_ver,
            descriptor_version=descriptor.descriptor_version,
            is_semantic=descriptor.is_semantic,
            source_hash=source_hash_of(text),
            generated_at=generated_at or datetime.now(UTC),
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
        )
