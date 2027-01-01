"""WP-13B — independent, provider-neutral Vector knowledge domains.

Every Agent and Simorgh own their own Vector *domain*. Independence is
structural and enforceable through the isolation keys in
:mod:`app.knowledge.domains`, **not** one physical Qdrant server per Agent: a
single shared Qdrant service hosts many domains, and every point carries its
domain's ``vector_namespace`` plus the full isolation-key set in its payload.
Every query applies a scope filter *before* Qdrant returns results
(scope-before-load), so one Agent can never read another's vectors and a
cross-tenant read is refused server-side.

Design:

* One Qdrant collection per ``(embedding_space, embedding_version)``. A version
  bump writes into a *new* collection, so re-embedding is non-destructive and
  two embedding versions coexist and stay independently queryable. Distinct
  vector dimensions therefore live in distinct collections (Qdrant requires a
  fixed dim per collection).
* Domain independence is enforced by a payload filter on ``vector_namespace``
  (and always ``tenant_id``), not by physical collection — the model the Owner
  authorized ("shared Qdrant with structurally isolated namespaces/collections").
* Namespaces are never built from raw user input: they come from
  :func:`app.knowledge.domains.vector_namespace_for` and are re-validated by
  :func:`canonical_vector_namespace` before any query or write.

This module imports the Qdrant SDK but no LLM/LightRAG/graph SDK; the embedding
function is injected, so a deterministic local embedder is used in tests and CI
and a production provider is a drop-in without touching this logic.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.knowledge.authority import KnowledgeAuthority
from app.knowledge.domains import KnowledgeDomain, KnowledgeDomainScope, same_owner

Embedder = Callable[[str], Sequence[float]]

# A namespace must match exactly what vector_namespace_for() emits. Anything else
# (raw concatenation, injection, a foreign prefix) is refused.
_NS_RE = re.compile(r"^v:[a-z0-9_-]+:(?:agent|simorgh|owner):[a-z0-9_:-]+$")
_COLLECTION_SAFE = re.compile(r"[^a-zA-Z0-9]+")
_POINT_NAMESPACE = uuid.UUID("6f4d3c2b-1a09-4e8f-b7c6-d5e4f3a2b1c0")


class VectorScopeError(RuntimeError):
    """A read/write was attempted outside the caller's authorized scope."""


def canonical_vector_namespace(namespace: str) -> str:
    """Validate a namespace string; raise if it is not a derived, safe key."""
    if not _NS_RE.match(namespace):
        raise VectorScopeError(f"invalid or non-canonical vector namespace: {namespace!r}")
    return namespace


def hash_embedding(text: str, dim: int) -> list[float]:
    """Deterministic, network-free unit-norm embedding used in tests and CI.

    The production embedder is injected instead; this exists so the real Qdrant
    write/search/pagination/export path is exercised without a model download.
    """
    values: list[float] = []
    seed = text.encode("utf-8")
    for i in range(dim):
        digest = hashlib.sha256(seed + str(i).encode()).digest()
        number = int.from_bytes(digest[:4], "big")
        values.append((number % 2000 - 1000) / 1000.0)
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def collection_name(embedding_space: str, embedding_version: int) -> str:
    space = _COLLECTION_SAFE.sub("_", embedding_space).strip("_").lower() or "default"
    return f"kd_vec__{space}__v{int(embedding_version)}"


def _point_id(domain_id: str, source_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{domain_id}\x1f{source_id}"))


@dataclass(frozen=True)
class VectorItem:
    """One unit of knowledge to ingest into a domain."""

    source_id: str
    content: str
    provenance: dict[str, Any] = field(default_factory=dict)
    vector: Sequence[float] | None = None  # if None, computed by the injected embedder


@dataclass(frozen=True)
class VectorHit:
    """A scored, provenance-preserving search result."""

    source_id: str
    content: str
    score: float
    knowledge_domain_id: str
    vector_namespace: str
    embedding_version: int
    provenance: dict[str, Any]
    content_hash: str


@dataclass(frozen=True)
class UpsertOutcome:
    written: int
    deduplicated: int


@dataclass(frozen=True)
class ReembedOutcome:
    from_version: int
    to_version: int
    reembedded: int
    skipped_existing: int


class QdrantVectorDomainStore:
    """Independent Vector domains over one shared Qdrant service."""

    def __init__(
        self,
        *,
        authority: KnowledgeAuthority,
        client: Any = None,
        url: str | None = None,
        timeout: int = 15,
    ) -> None:
        # Authorization is a required composition dependency.  A vector store
        # without an authority must not expose a caller-controlled grant seam.
        self._authority = authority
        if client is not None:
            self._client = client
        else:
            from qdrant_client import QdrantClient

            if url is None:
                from app.core.settings import get_settings

                url = get_settings().qdrant_url
            import os
            from pathlib import Path
            from app.security.outbound_url import pin_local_inference_url
            target=pin_local_inference_url(url,allowed_origins=url.rstrip("/"))
            key_file=os.environ.get("QDRANT_API_KEY_FILE","")
            key=Path(key_file).read_text(encoding="utf-8").strip() if key_file else os.environ.get("QDRANT_API_KEY","")
            if len(key)>4096 or "\n" in key or "\r" in key:raise ValueError("local_vector_credentials_invalid")
            self._client = QdrantClient(url=target.connect_url,timeout=timeout,api_key=key or None,
                metadata={"Host":target.host_header},trust_env=False,follow_redirects=False)
        self._ensured: dict[str, int] = {}

    # -- collection lifecycle ------------------------------------------------
    def _require_owner(self, actor: KnowledgeDomainScope, domain: KnowledgeDomain) -> None:
        if not same_owner(actor, domain.scope) or not self._authority.authorize_read(
            reader=actor, source=domain
        ):
            raise VectorScopeError("domain effect requires authoritative owner")

    def _ensure_domain(self, domain: KnowledgeDomain, *, dim: int) -> str:
        """Idempotently ensure the backing collection for this domain exists."""
        from qdrant_client.models import Distance, VectorParams

        canonical_vector_namespace(domain.vector_namespace)
        name = collection_name(domain.embedding_space, domain.embedding_version)
        if self._ensured.get(name) == dim:
            return name
        if not self._client.collection_exists(name):
            self._client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            # Payload indexes make the scope-before-load filter server-side + fast.
            for key in ("vector_namespace", "tenant_id", "knowledge_domain_id"):
                with contextlib.suppress(
                    Exception
                ):  # index may already exist on a shared collection
                    self._client.create_payload_index(
                        collection_name=name, field_name=key, field_schema="keyword"
                    )
        self._ensured[name] = dim
        return name

    # -- ingestion -----------------------------------------------------------
    def upsert(
        self,
        actor: KnowledgeDomainScope,
        domain: KnowledgeDomain,
        items: Iterable[VectorItem],
        *,
        embed: Embedder | None = None,
        dim: int | None = None,
    ) -> UpsertOutcome:
        """Ingest/upsert items into a domain. Idempotent per (namespace, source_id):
        re-ingesting identical content is de-duplicated; changed content updates
        in place. Every point carries the domain's full isolation-key payload."""
        from qdrant_client.models import PointStruct

        self._require_owner(actor, domain)
        materialized = list(items)
        if not materialized:
            return UpsertOutcome(written=0, deduplicated=0)
        if dim is None:
            first_vec = materialized[0].vector
            dim = len(first_vec) if first_vec is not None else 384
        name = self._ensure_domain(domain, dim=dim)
        ns = domain.vector_namespace

        existing = self._existing_hashes(
            name, domain.domain_id, [it.source_id for it in materialized]
        )
        points: list[Any] = []
        deduped = 0
        now = datetime.now(UTC).isoformat()
        iso = domain.isolation
        for it in materialized:
            ch = content_hash(it.content)
            if existing.get(it.source_id) == ch:
                deduped += 1
                continue
            vec = list(it.vector) if it.vector is not None else None
            if vec is None:
                if embed is None:
                    raise ValueError("no embedder supplied and item carries no vector")
                vec = list(embed(it.content))
            payload: dict[str, Any] = {k: v for k, v in iso.items() if v is not None}
            payload.update(
                {
                    "vector_namespace": ns,
                    "embedding_space": domain.embedding_space,
                    "embedding_version": domain.embedding_version,
                    "sharing_scope": domain.sharing_scope.value,
                    "source_id": it.source_id,
                    "content": it.content,
                    "content_hash": ch,
                    "provenance": it.provenance,
                    "created_at": now,
                    "retention_state": domain.retention_class.value,
                }
            )
            points.append(
                PointStruct(
                    id=_point_id(domain.domain_id, it.source_id), vector=vec, payload=payload
                )
            )
        if points:
            self._client.upsert(collection_name=name, points=points, wait=True)
        return UpsertOutcome(written=len(points), deduplicated=deduped)

    def _existing_hashes(
        self, collection: str, domain_id: str, source_ids: Sequence[str]
    ) -> dict[str, str]:
        from qdrant_client.models import (
            FieldCondition,
            Filter,
            HasIdCondition,
            MatchValue,
        )

        # Qdrant serializes a UUID point id to its canonical string on the wire, so
        # normalize to ``str`` here: behaviourally identical and typed ``list[int |
        # str]`` as ``HasIdCondition.has_id`` requires (the pinned qdrant-client
        # 1.15.x drops ``UUID`` from that argument's type).
        ids: list[int | str] = [
            str(pid) if isinstance(pid, uuid.UUID) else pid
            for pid in (_point_id(domain_id, sid) for sid in source_ids)
        ]
        try:
            found, _ = self._client.scroll(
                collection_name=collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="knowledge_domain_id", match=MatchValue(value=domain_id)
                        ),
                        HasIdCondition(has_id=ids),
                    ]
                ),
                with_payload=["source_id", "content_hash"],
                with_vectors=False,
                limit=len(ids) or 1,
            )
        except Exception:  # collection may be empty or new
            return {}
        return {
            p.payload.get("source_id"): p.payload.get("content_hash") for p in found if p.payload
        }

    # -- authorized search (scope-before-load) -------------------------------
    def search(
        self,
        *,
        reader: KnowledgeDomainScope,
        domains: Sequence[KnowledgeDomain],
        query_vector: Sequence[float],
        top_k: int = 10,
        offset: int = 0,
    ) -> list[VectorHit]:
        """Federated, fail-closed search across the domains the reader may read.

        Authorization is decided *before* any query is issued; only authorized
        namespaces enter the Qdrant filter, and the filter is applied by Qdrant
        before results are loaded. If nothing is authorized the result is empty —
        there is no fallback to an unscoped or broader query.
        """
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        # Group the complete authorized domain identities by backing collection.
        # Namespace alone is not an authority key: legacy namespaces may collide
        # across project/organization scope, while domain_id includes that scope.
        by_collection: dict[str, list[KnowledgeDomain]] = {}
        for d in domains:
            if not self._authority.authorize_read(reader=reader, source=d):
                continue
            canonical_vector_namespace(d.vector_namespace)
            name = collection_name(d.embedding_space, d.embedding_version)
            by_collection.setdefault(name, []).append(d)
        if not by_collection:
            return []

        hits: list[VectorHit] = []
        want = top_k + offset
        for name, authorized_domains in by_collection.items():
            if not self._client.collection_exists(name):
                continue
            flt = Filter(
                must=[
                    FieldCondition(key="tenant_id", match=MatchValue(value=reader.tenant_id)),
                    FieldCondition(
                        key="knowledge_domain_id",
                        match=MatchAny(
                            any=sorted({domain.domain_id for domain in authorized_domains})
                        ),
                    ),
                    FieldCondition(
                        key="vector_namespace",
                        match=MatchAny(
                            any=sorted({domain.vector_namespace for domain in authorized_domains})
                        ),
                    ),
                ]
            )
            response = self._client.query_points(
                collection_name=name,
                query=list(query_vector),
                query_filter=flt,
                limit=want,
                with_payload=True,
            )
            for r in response.points:
                pl = r.payload or {}
                hits.append(
                    VectorHit(
                        source_id=pl.get("source_id", ""),
                        content=pl.get("content", ""),
                        score=float(r.score),
                        knowledge_domain_id=pl.get("knowledge_domain_id", ""),
                        vector_namespace=pl.get("vector_namespace", ""),
                        embedding_version=int(pl.get("embedding_version", 0)),
                        provenance=dict(pl.get("provenance", {}) or {}),
                        content_hash=pl.get("content_hash", ""),
                    )
                )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[offset : offset + top_k]

    # -- counts / export / delete / migrate ----------------------------------
    def count(self, reader: KnowledgeDomainScope, domain: KnowledgeDomain) -> int:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        if not self._authority.authorize_read(reader=reader, source=domain):
            raise VectorScopeError("domain count requires read authority")
        name = collection_name(domain.embedding_space, domain.embedding_version)
        if not self._client.collection_exists(name):
            return 0
        res = self._client.count(
            collection_name=name,
            count_filter=Filter(
                must=[
                    FieldCondition(
                        key="knowledge_domain_id", match=MatchValue(value=domain.domain_id)
                    )
                ]
            ),
            exact=True,
        )
        return int(res.count)

    def export_domain(
        self, actor: KnowledgeDomainScope, domain: KnowledgeDomain
    ) -> list[dict[str, Any]]:
        """Portable, resumable export of every point in the domain (payload+vector)."""
        self._require_owner(actor, domain)
        return self._export_canonical(domain)

    def _export_canonical(self, domain: KnowledgeDomain) -> list[dict[str, Any]]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        name = collection_name(domain.embedding_space, domain.embedding_version)
        if not self._client.collection_exists(name):
            return []
        flt = Filter(
            must=[
                FieldCondition(key="knowledge_domain_id", match=MatchValue(value=domain.domain_id))
            ]
        )
        out: list[dict[str, Any]] = []
        next_page: Any = None
        while True:
            batch, next_page = self._client.scroll(
                collection_name=name,
                scroll_filter=flt,
                with_payload=True,
                with_vectors=True,
                limit=256,
                offset=next_page,
            )
            for p in batch:
                out.append({"id": str(p.id), "vector": p.vector, "payload": p.payload})
            if next_page is None:
                break
        return out

    def delete_domain(self, actor: KnowledgeDomainScope, domain: KnowledgeDomain) -> int:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        self._require_owner(actor, domain)
        name = collection_name(domain.embedding_space, domain.embedding_version)
        if not self._client.collection_exists(name):
            return 0
        before = self.count(actor, domain)
        self._client.delete(
            collection_name=name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="knowledge_domain_id",
                            match=MatchValue(value=domain.domain_id),
                        )
                    ]
                )
            ),
            wait=True,
        )
        return before

    def migrate_namespace(
        self,
        source_actor: KnowledgeDomainScope,
        target_actor: KnowledgeDomainScope,
        source: KnowledgeDomain,
        target: KnowledgeDomain,
    ) -> int:
        """Copy a domain's points into another namespace/collection (physical
        relocation support) without destroying the source. Idempotent + resumable."""
        from qdrant_client.models import PointStruct

        self._require_owner(source_actor, source)
        self._require_owner(target_actor, target)
        rows = self._export_canonical(source)
        if not rows:
            return 0
        dim = len(rows[0]["vector"])
        name = self._ensure_domain(target, dim=dim)
        moved = 0
        for row in rows:
            pl = dict(row["payload"] or {})
            src_id = pl.get("source_id", str(row["id"]))
            # A migration preserves content/provenance, never the source's
            # authority coordinates. Remove every old coordinate first so a
            # nullable target field cannot inherit stale source identity.
            for key in source.isolation:
                pl.pop(key, None)
            pl.update({key: value for key, value in target.isolation.items() if value is not None})
            pl["embedding_version"] = target.embedding_version
            pl["sharing_scope"] = target.sharing_scope.value
            pl["retention_state"] = target.retention_class.value
            self._client.upsert(
                collection_name=name,
                points=[
                    PointStruct(
                        id=_point_id(target.domain_id, src_id),
                        vector=row["vector"],
                        payload=pl,
                    )
                ],
                wait=True,
            )
            moved += 1
        return moved

    def reembed(
        self,
        actor: KnowledgeDomainScope,
        domain: KnowledgeDomain,
        *,
        new_version: int,
        embed: Embedder,
        dim: int,
        resume: bool = True,
    ) -> ReembedOutcome:
        """Non-destructive, resumable re-embedding into a new embedding version.

        The old version's collection is left intact and queryable; the new
        version is written to its own collection. Re-running skips points already
        present in the new version (idempotent resume). Changing the *reasoning*
        engine never calls this — only an embedding change does.
        """
        from qdrant_client.models import PointStruct

        self._require_owner(actor, domain)
        if new_version <= domain.embedding_version:
            raise ValueError("re-embedding must target a strictly newer embedding_version")
        target = KnowledgeDomain(
            domain_id=domain.domain_id,
            scope=domain.scope,
            label=domain.label,
            graph_namespace=domain.graph_namespace,
            vector_namespace=domain.vector_namespace,
            embedding_space=domain.embedding_space,
            embedding_version=new_version,
            sharing_scope=domain.sharing_scope,
            retention_class=domain.retention_class,
            lifecycle_state=domain.lifecycle_state,
            placement=domain.placement,
        )
        new_name = self._ensure_domain(target, dim=dim)
        existing = set()
        if resume:
            existing = {
                r["payload"].get("source_id")
                for r in self._export_canonical(target)
                if r.get("payload")
            }
        rows = self._export_canonical(domain)
        reembedded = 0
        skipped = 0
        for row in rows:
            pl = dict(row["payload"] or {})
            src_id = pl.get("source_id")
            if resume and src_id in existing:
                skipped += 1
                continue
            pl["embedding_version"] = new_version
            self._client.upsert(
                collection_name=new_name,
                points=[
                    PointStruct(
                        id=_point_id(domain.domain_id, src_id or str(row["id"])),
                        vector=list(embed(pl.get("content", ""))),
                        payload=pl,
                    )
                ],
                wait=True,
            )
            reembedded += 1
        return ReembedOutcome(
            from_version=domain.embedding_version,
            to_version=new_version,
            reembedded=reembedded,
            skipped_existing=skipped,
        )


def requires_reembed(old: KnowledgeDomain, new: KnowledgeDomain) -> bool:
    """True only when an embedding attribute changed. A reasoning-engine swap
    leaves embedding_space/version unchanged, so this stays False."""
    return (
        old.embedding_space != new.embedding_space or old.embedding_version != new.embedding_version
    )


__all__ = [
    "Embedder",
    "QdrantVectorDomainStore",
    "ReembedOutcome",
    "UpsertOutcome",
    "VectorHit",
    "VectorItem",
    "VectorScopeError",
    "canonical_vector_namespace",
    "collection_name",
    "content_hash",
    "hash_embedding",
    "requires_reembed",
]
