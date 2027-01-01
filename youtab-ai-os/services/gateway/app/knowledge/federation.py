"""WP-13D — real LightRAG knowledge federation across Agent/Simorgh domains.

The official HKUDS LightRAG package (``lightrag-hku``) is the operational
federation/retrieval engine. Each Agent and Simorgh owns an **independent**
LightRAG index — a distinct ``working_dir`` and ``workspace`` keyed by the
domain's graph namespace — so one domain's graph+vector never leaks into another
even in the same process. LightRAG genuinely executes here (real ingestion +
real query); a deterministic, network-free embedding/LLM provider is used in
tests and CI, and a production model provider is injected without touching this
logic. Microsoft GraphRAG is *not* used (banned on cost) — see the CI guard.

LightRAG is a federation layer, **not** a second Brain: it does not own Agent
identity, is not the authorization authority (that is
:class:`app.knowledge.authority.KnowledgeAuthority`), and is not the only place
Agent knowledge lives (the governed Qdrant vectors + PostgreSQL graph are the
durable system of record). Every Agent stays independently retrievable when
federation or a peer domain is unavailable.

Six real paths (see :meth:`KnowledgeFederation`):
  1. Agent-local            4. Simorgh → authorized Agent
  2. Simorgh-local          5. Agent A → authorized Agent B
  3. Agent → Simorgh        6. Federated retrieval (private + authorized shared)
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Protocol

from app.knowledge.authority import (
    AuditEvent,
    KnowledgeAuthority,
    screen_shared_content,
)
from app.knowledge.domains import KnowledgeDomain, KnowledgeDomainScope, same_owner
from app.knowledge.sync_ledger import (
    PostgresSyncLedger,
    PropagationOutcome,
    SyncEvent,
    derive_event_id,
)
from app.knowledge.vector_domain import content_hash

_SAFE = re.compile(r"[^a-zA-Z0-9]+")
_PIPELINE_READY = False


def _safe(value: str) -> str:
    return _SAFE.sub("_", value).strip("_").lower() or "d"


class FederationUnavailableError(RuntimeError):
    """LightRAG was required (enabled environment) but could not be loaded/run."""


class FederationAuthorizationError(RuntimeError):
    """A federation operation was refused before loading or mutating payload."""


class KnowledgeItemSource(Protocol):
    """Governed source-of-truth lookup for a share effect's exact payload."""

    def get_content(self, source_domain_id: str, source_id: str) -> str | None: ...


@dataclass
class FederatedResult:
    """A federated retrieval result with preserved origin + provenance."""

    origin_domain_id: str
    graph_namespace: str
    content: str
    mode: str
    engine: str = "lightrag"
    provenance: dict[str, Any] = field(default_factory=dict)


def _quarantine_evidence(content: object, reason: str) -> dict[str, Any]:
    """Describe a rejected body without retaining attacker-controlled text."""
    invalid_type = not isinstance(content, str)
    encoded = content.encode("utf-8", errors="replace") if isinstance(content, str) else b""
    evidence: dict[str, Any] = {
        "quarantine_reason": reason,
        "content_sha256": sha256(encoded).hexdigest(),
        "content_bytes": len(encoded),
        "body_redacted": True,
        "consumable": False,
    }
    if invalid_type:
        evidence["invalid_content_type"] = type(content).__name__
    return evidence


# --------------------------------------------------------------------------- #
# Deterministic, network-free provider (tests/CI). Production injects real one. #
# --------------------------------------------------------------------------- #
def _hash_vector(text: str, dim: int) -> list[float]:
    import hashlib
    import math

    vals: list[float] = []
    seed = text.encode("utf-8")
    for i in range(dim):
        d = hashlib.sha256(seed + str(i).encode()).digest()
        vals.append((int.from_bytes(d[:4], "big") % 2000 - 1000) / 1000.0)
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]


def make_deterministic_embed(dim: int) -> Callable[[list[str]], Any]:
    async def embed(texts: list[str]):
        import numpy as np

        return np.array([_hash_vector(t, dim) for t in texts], dtype=np.float32)

    return embed


async def deterministic_llm(
    prompt: str, system_prompt: str | None = None, history_messages: Any = None, **kwargs: Any
) -> str:
    """A canned, deterministic, network-free LLM. Real LightRAG chunking,
    embedding, vector storage and retrieval still run; only entity-extraction and
    final synthesis are stubbed — which is why federation tests assert on the
    retrieved *context* (only_need_context) rather than a synthesized answer."""
    return "(deterministic-provider: no synthesis)"


class LightRAGDomainEngine:
    """A real, isolated LightRAG index for exactly one knowledge domain."""

    def __init__(
        self,
        domain: KnowledgeDomain,
        *,
        base_dir: str,
        embed_dim: int,
        embed_func: Callable[[list[str]], Any] | None = None,
        llm_func: Callable[..., Any] | None = None,
        cosine_threshold: float = -1.0,
    ) -> None:
        self.domain = domain
        self._base_dir = base_dir
        self._dim = embed_dim
        self._embed = embed_func or make_deterministic_embed(embed_dim)
        self._llm = llm_func or deterministic_llm
        self._cosine = cosine_threshold
        self._rag: Any = None

    async def _ensure(self) -> None:
        global _PIPELINE_READY
        if self._rag is not None:
            return
        try:
            from lightrag import LightRAG
            from lightrag.kg.shared_storage import initialize_pipeline_status
            from lightrag.utils import EmbeddingFunc
        except Exception as exc:
            raise FederationUnavailableError(
                "lightrag-hku is required for federation but could not be imported"
            ) from exc

        ns = _safe(self.domain.graph_namespace)
        working_dir = os.path.join(self._base_dir, ns)
        os.makedirs(working_dir, exist_ok=True)
        self._rag = LightRAG(
            working_dir=working_dir,
            workspace=ns,
            llm_model_func=self._llm,
            embedding_func=EmbeddingFunc(
                embedding_dim=self._dim, max_token_size=8192, func=self._embed
            ),
            cosine_better_than_threshold=self._cosine,
        )
        await self._rag.initialize_storages()
        if not _PIPELINE_READY:
            await initialize_pipeline_status()
            _PIPELINE_READY = True

    async def ingest(self, texts: Sequence[str]) -> int:
        await self._ensure()
        docs = [t for t in texts if t]
        if docs:
            await self._rag.ainsert(docs)
        return len(docs)

    async def query_context(self, query: str, *, mode: str = "naive") -> str:
        from lightrag import QueryParam

        await self._ensure()
        return await self._rag.aquery(query, param=QueryParam(mode=mode, only_need_context=True))

    async def finalize(self) -> None:
        if self._rag is not None:
            await self._rag.finalize_storages()
            self._rag = None


class KnowledgeFederation:
    """Orchestrates the six real federation paths over per-domain LightRAG
    engines, gated by :class:`KnowledgeAuthority` and recorded in the WP-13E
    sync ledger."""

    def __init__(
        self,
        *,
        base_dir: str,
        authority: KnowledgeAuthority,
        ledger: PostgresSyncLedger | None = None,
        item_source: KnowledgeItemSource | None = None,
        embed_dim: int = 64,
        embed_func: Callable[[list[str]], Any] | None = None,
        llm_func: Callable[..., Any] | None = None,
    ) -> None:
        self._base_dir = base_dir
        self._authority = authority
        self._ledger = ledger
        self._item_source = item_source
        self._dim = embed_dim
        self._embed = embed_func
        self._llm = llm_func
        self._engines: dict[str, LightRAGDomainEngine] = {}

    def _engine(self, domain: KnowledgeDomain) -> LightRAGDomainEngine:
        eng = self._engines.get(domain.domain_id)
        if eng is None:
            eng = LightRAGDomainEngine(
                domain,
                base_dir=self._base_dir,
                embed_dim=self._dim,
                embed_func=self._embed,
                llm_func=self._llm,
            )
            self._engines[domain.domain_id] = eng
        return eng

    # -- paths 1 & 2: local ingest/retrieve ---------------------------------
    async def ingest_local(
        self,
        *,
        actor: KnowledgeDomainScope,
        domain: KnowledgeDomain,
        items: Sequence[tuple[str, str]],
    ) -> int:
        """Ingest (source_id, content) pairs into a domain's own LightRAG index."""
        if not same_owner(actor, domain.scope) or not self._authority.authorize_read(
            reader=actor, source=domain
        ):
            raise FederationAuthorizationError("local_ingest_not_authorized")
        n = await self._engine(domain).ingest([content for _sid, content in items])
        self._authority.record(
            AuditEvent(
                action="ingest",
                decision="ok",
                tenant_id=domain.scope.tenant_id,
                source_domain_id=domain.domain_id,
                detail={"count": n},
            ),
        )
        return n

    async def _retrieve_authorized(
        self, domain: KnowledgeDomain, query: str, *, mode: str = "naive"
    ) -> FederatedResult:
        """Path 1/2: an Agent or Simorgh retrieves from its own index, with no
        dependency on any peer or the shared fabric being available."""
        ctx = await self._engine(domain).query_context(query, mode=mode)
        return FederatedResult(
            origin_domain_id=domain.domain_id,
            graph_namespace=domain.graph_namespace,
            content=ctx,
            mode=mode,
            provenance={"origin": domain.domain_id, "owner": domain.scope.owner_type.value},
        )

    async def retrieve_local(
        self,
        *,
        actor: KnowledgeDomainScope,
        domain: KnowledgeDomain,
        query: str,
        mode: str = "naive",
    ) -> FederatedResult:
        """Authorized path 1/2 retrieval from the actor's local domain."""
        if not self._authority.authorize_read(reader=actor, source=domain):
            raise FederationAuthorizationError("local_retrieve_not_authorized")
        return await self._retrieve_authorized(domain, query, mode=mode)

    # -- paths 3/4/5/6: federated retrieve ----------------------------------
    async def federated_retrieve(
        self,
        *,
        reader: KnowledgeDomainScope,
        own_domain: KnowledgeDomain | None,
        shared_domains: Sequence[KnowledgeDomain],
        query: str,
        mode: str = "naive",
    ) -> list[FederatedResult]:
        """Merge the reader's own private knowledge with every *authorized* shared
        domain (paths 3/4/5 depending on owner types), preserving each result's
        origin domain + provenance. Fail-closed: an unauthorized domain never
        contributes and its data is never loaded (authorization precedes query).
        """
        results: list[FederatedResult] = []
        # A caller naming a domain "own" does not make it the reader's domain.
        # Verify the complete ownership decision before constructing/querying its
        # LightRAG engine so foreign payload is never loaded as a side effect.
        if own_domain is not None:
            if not same_owner(reader, own_domain.scope) or not self._authority.authorize_read(
                reader=reader, source=own_domain
            ):
                raise FederationAuthorizationError("own_domain_not_authorized")
            results.append(await self._retrieve_authorized(own_domain, query, mode=mode))
        for src in shared_domains:
            authorized = self._authority.authorize_read(reader=reader, source=src)
            if not authorized:
                continue  # denied: never query, never load
            res = await self._retrieve_authorized(src, query, mode=mode)
            # Classify foreign/shared knowledge for audit only.  Detector output
            # can refine the reason but can never make a shared body consumable.
            # The result remains as digest-only evidence and its body is removed
            # before any prompt, renderer, tool, or action consumer can receive it.
            original_content = res.content
            try:
                screen = screen_shared_content(original_content)
            except Exception:
                screen_reason = "content_screening_failed"
            else:
                screen_reason = screen.reason or "external_shared_content_untrusted"
            res.provenance = {
                "origin": src.domain_id,
                "owner": src.scope.owner_type.value,
                "shared_to": reader.owner_type.value,
                "federated": True,
                "trust": "quarantined",
                "consumable": False,
            }
            evidence = _quarantine_evidence(original_content, screen_reason)
            res.provenance.update(evidence)
            res.content = ""
            self._authority.record(
                AuditEvent(
                    action="shared_content_quarantined",
                    decision="deny",
                    tenant_id=reader.tenant_id,
                    reason=screen_reason,
                    source_domain_id=src.domain_id,
                    detail=evidence,
                ),
            )
            results.append(res)
        return results

    # -- sharing / propagation with lineage + loop prevention (WP-13E) -------
    async def share(
        self,
        *,
        actor: KnowledgeDomainScope,
        source: KnowledgeDomain,
        target: KnowledgeDomain,
        source_id: str,
        lineage: tuple[str, ...] = (),
    ) -> PropagationOutcome:
        """Propagate one item from ``source`` into ``target`` durably: loop-safe
        (lineage-based), idempotent, and non-destructive (the target receives a
        copy tagged with origin+lineage; the source original is untouched)."""
        # Sharing is an effect, not merely a read.  The authenticated actor must
        # own the source and the target must hold a live authority-store grant to
        # read it.  Both checks precede ledger reservation and LightRAG ingest.
        if not same_owner(actor, source.scope) or not self._authority.authorize_read(
            reader=actor, source=source
        ):
            raise FederationAuthorizationError("share_source_not_authorized")
        if not self._authority.authorize_read(reader=target.scope, source=source):
            raise FederationAuthorizationError("share_target_not_authorized")
        if not self._authority.validate_active_domain(target):
            raise FederationAuthorizationError("share_target_domain_not_authoritative")
        if self._ledger is None:
            raise ValueError("share() requires a sync ledger")
        if self._item_source is None:
            raise ValueError("share() requires a governed item source")
        content = self._item_source.get_content(source.domain_id, source_id)
        if content is None:
            raise FederationAuthorizationError("share_source_item_not_found")
        chash = content_hash(content)
        event = SyncEvent(
            event_id=derive_event_id(source.domain_id, source_id, chash),
            origin_domain_id=source.domain_id,
            current_domain_id=source.domain_id,
            source_hash=chash,
            tenant_id=source.scope.tenant_id,
            lineage=lineage,
            detail={"source_id": source_id, "origin": source.domain_id},
        )
        begin = self._ledger.begin_propagation(event, target.domain_id)
        if begin.outcome is PropagationOutcome.LOOPED:
            self._authority.record(
                AuditEvent(
                    action="sync_loop_prevented",
                    decision="deny",
                    tenant_id=source.scope.tenant_id,
                    reason="target already in lineage",
                    source_domain_id=source.domain_id,
                    detail={"target": target.domain_id, "event": event.event_id},
                ),
            )
            return begin.outcome
        if begin.outcome is PropagationOutcome.DUPLICATE:
            return begin.outcome
        # APPLIED-intent: perform the durable effect, then confirm.
        try:
            await self._engine(target).ingest([content])
        except Exception:
            self._ledger.mark_failed(begin.idempotency_key)
            raise
        self._ledger.complete_propagation(begin.idempotency_key)
        self._authority.record(
            AuditEvent(
                action="share",
                decision="ok",
                tenant_id=source.scope.tenant_id,
                source_domain_id=source.domain_id,
                detail={"target": target.domain_id, "event": event.event_id},
            ),
        )
        return PropagationOutcome.APPLIED

    async def finalize(self) -> None:
        for eng in self._engines.values():
            await eng.finalize()
        self._engines.clear()


def federation_enabled() -> bool:
    """Whether federation is enabled in this environment. When enabled, a missing
    LightRAG package is a fail-closed error, never a silent disable."""
    return os.environ.get("KNOWLEDGE_FEDERATION_ENABLED", "0").lower() in ("1", "true", "yes")


def require_lightrag() -> None:
    """Raise if federation is enabled but the real LightRAG package is absent."""
    if not federation_enabled():
        return
    try:
        import lightrag  # noqa: F401
    except Exception as exc:
        raise FederationUnavailableError(
            "KNOWLEDGE_FEDERATION_ENABLED is set but lightrag-hku is not installed"
        ) from exc


__all__ = [
    "FederatedResult",
    "FederationAuthorizationError",
    "FederationUnavailableError",
    "KnowledgeFederation",
    "KnowledgeItemSource",
    "LightRAGDomainEngine",
    "deterministic_llm",
    "federation_enabled",
    "make_deterministic_embed",
    "require_lightrag",
]
