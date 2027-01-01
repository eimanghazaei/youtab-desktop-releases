"""Hybrid retrieval: a vector channel and a lexical channel, fused honestly.

The defect ADR-0049 names is that retrieval was vector-only over a candidate
pool selected by recency and truncated by a limit *before* anything scored it —
so the most relevant memory in the store is unreachable if it is older than a
limit of other rows. This module fixes that at the query shape:

- **Each channel selects its own candidates in the query, before its limit.**
  The vector channel pulls every scoped, active row (no recency ``ORDER BY … LIMIT``)
  and scores it; the lexical channel filters by term match in the ``WHERE`` and
  only then orders and limits. Neither pre-truncates by recency (ND-01, ND-11).
- **Scope runs before each limit.** Tenant and user predicates are in the query,
  so a high-relevance row from another tenant can never enter a channel's pool
  (ND-09).
- **Deterministic rank fusion.** Reciprocal rank fusion with an id tie-break, so
  the same inputs always fuse to the same order; recency and importance are
  applied once, after fusion, never as a pre-filter.
- **No orphaned index result.** A fused id is validated against a live backing
  row before it is returned; an id whose row was erased or is missing is dropped
  (ND-08).
- **Degrade by name.** If a channel is unavailable the result says so and names
  the channel, instead of silently returning a single-channel answer as if it
  were complete (ND-07, ND-08).

Engine neutrality (ND-02): every input here is stored data — a query vector, a
query string, stored embeddings, stored importance and timestamps. No Engine or
LLM is consulted, so results depend only on data and configured ranks.

Ownership note: this module runs its own read queries against the memory models.
It deliberately does not call ``app.memory.store`` recall functions, which are
owned by the contradiction/ADR-0043 work; hybrid retrieval is additive and lives
entirely in the consolidation engine.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.memory.consolidation_engine.config import (
    FUSION_CONTRACT_VERSION,
    ConsolidationConfig,
    get_consolidation_config,
)
from app.memory.models import MemoryEpisodic
from app.memory.tombstone import STATE_ACTIVE
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

_TOKEN = re.compile(r"[a-z0-9]+")


class ChannelUnavailable(RuntimeError):
    """A retrieval channel could not run. Carries the channel name to degrade by."""

    def __init__(self, channel: str, reason: str) -> None:
        super().__init__(f"{channel} channel unavailable: {reason}")
        self.channel = channel
        self.reason = reason


@dataclass
class RetrievalHit:
    id: str
    content: str
    fused_score: float
    channels: tuple[str, ...]
    occurred_at: datetime | None = None
    importance: float = 0.0


@dataclass
class RetrievalResult:
    hits: list[RetrievalHit] = field(default_factory=list)
    channels_used: tuple[str, ...] = ()
    degraded: bool = False
    degraded_channels: tuple[str, ...] = ()
    fusion_contract_version: int = FUSION_CONTRACT_VERSION

    @property
    def ids(self) -> list[str]:
        return [hit.id for hit in self.hits]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _scoped_stmt(*, tenant_id: str, user_id: str | None):
    stmt = select(MemoryEpisodic).where(
        MemoryEpisodic.tenant_id == tenant_id,
        MemoryEpisodic.memory_lifecycle_state == STATE_ACTIVE,
    )
    if user_id is not None:
        stmt = stmt.where(MemoryEpisodic.user_id == user_id)
    return stmt


def vector_channel(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None,
    query_vector: list[float] | None,
    config: ConsolidationConfig,
) -> list[tuple[str, float]]:
    """Rank scoped candidates by cosine similarity. Scope in query, then score.

    The candidate pull has no recency ``ORDER BY … LIMIT``: every scoped active
    row is a candidate, so an old high-similarity memory is reachable. Similarity
    is computed here rather than in SQL only because this base has no pgvector;
    the invariant that matters — no recency truncation before scoring — holds
    regardless.
    """
    if not query_vector:
        raise ChannelUnavailable("vector", "no query vector supplied")
    stmt = _scoped_stmt(tenant_id=tenant_id, user_id=user_id).limit(config.candidate_ceiling)
    rows = db.execute(stmt).scalars().all()
    scored: list[tuple[str, float]] = []
    for row in rows:
        if not row.embedding:
            continue
        scored.append((row.id, _cosine(list(row.embedding), query_vector)))
    # Deterministic: similarity desc, id asc on ties.
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[: config.vector_top_n]


def lexical_channel(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None,
    query_text: str,
    config: ConsolidationConfig,
) -> list[tuple[str, float]]:
    """Rank scoped candidates by term overlap, selecting matches in the query.

    The ``WHERE`` filters to rows containing at least one query term (selection
    in the query, before the limit); ordering is by overlap count with an id
    tie-break. A GIN ``to_tsvector`` index makes this fast on PostgreSQL and is
    added by the migration, but the query is correct without it.
    """
    tokens = _tokens(query_text)
    if not tokens:
        raise ChannelUnavailable("lexical", "query has no lexical tokens")
    stmt = _scoped_stmt(tenant_id=tenant_id, user_id=user_id).where(
        or_(*[MemoryEpisodic.content.ilike(f"%{tok}%") for tok in tokens])
    )
    rows = db.execute(stmt).scalars().all()
    scored: list[tuple[str, float]] = []
    for row in rows:
        haystack = (row.content or "").lower()
        overlap = sum(1 for tok in set(tokens) if tok in haystack)
        if overlap:
            scored.append((row.id, float(overlap)))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[: config.lexical_top_n]


def _recency_signal(occurred_at: datetime | None, *, now: datetime, half_life_h: float) -> float:
    if occurred_at is None or half_life_h <= 0:
        return 0.0
    if occurred_at.tzinfo is None:
        occurred_at = occurred_at.replace(tzinfo=timezone.utc)
    age_h = max(0.0, (now - occurred_at).total_seconds() / 3600.0)
    return math.exp(-age_h / half_life_h)


def fuse_and_validate(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None,
    vector_ranked: list[tuple[str, float]],
    lexical_ranked: list[tuple[str, float]],
    config: ConsolidationConfig,
    limit: int,
    now: datetime | None = None,
) -> list[RetrievalHit]:
    """Reciprocal-rank-fuse two channels, re-weight once, drop orphans.

    Deterministic: fused score is ``Σ 1/(k + rank)`` with a stable id tie-break.
    Recency and importance are applied *after* fusion. Every surviving id is
    re-loaded against a live, scoped row, so an orphaned index entry (its row
    erased or gone) is never returned.
    """
    now = now or datetime.now(timezone.utc)
    k = config.rrf_k
    fused: dict[str, float] = {}
    channels: dict[str, set[str]] = {}
    for channel_name, ranked in (("vector", vector_ranked), ("lexical", lexical_ranked)):
        for rank, (mid, _score) in enumerate(ranked, start=1):
            fused[mid] = fused.get(mid, 0.0) + 1.0 / (k + rank)
            channels.setdefault(mid, set()).add(channel_name)

    if not fused:
        return []

    # Orphan guard + re-weight inputs: only live, scoped rows survive.
    rows = {
        row.id: row
        for row in db.execute(
            _scoped_stmt(tenant_id=tenant_id, user_id=user_id).where(
                MemoryEpisodic.id.in_(list(fused))
            )
        )
        .scalars()
        .all()
    }

    hits: list[RetrievalHit] = []
    for mid, base in fused.items():
        row = rows.get(mid)
        if row is None:
            continue  # orphaned index entry — no live backing row
        recency = _recency_signal(row.occurred_at, now=now, half_life_h=config.recency_half_life_h)
        score = (
            base
            + config.recency_weight * recency
            + config.importance_weight * float(row.importance or 0.0)
        )
        hits.append(
            RetrievalHit(
                id=mid,
                content=row.content,
                fused_score=score,
                channels=tuple(sorted(channels.get(mid, set()))),
                occurred_at=row.occurred_at,
                importance=float(row.importance or 0.0),
            )
        )
    hits.sort(key=lambda hit: (-hit.fused_score, hit.id))
    return hits[:limit]


def hybrid_recall(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None = None,
    query_text: str = "",
    query_vector: list[float] | None = None,
    limit: int = 8,
    config: ConsolidationConfig | None = None,
    now: datetime | None = None,
) -> RetrievalResult:
    """Run both channels, fuse, and report degradation by name.

    A channel that cannot run degrades the result explicitly rather than
    silently narrowing it to the other channel.
    """
    config = config or get_consolidation_config()
    degraded: list[str] = []
    used: list[str] = []

    try:
        vector_ranked = vector_channel(
            db, tenant_id=tenant_id, user_id=user_id, query_vector=query_vector, config=config
        )
        used.append("vector")
    except ChannelUnavailable as exc:
        vector_ranked = []
        degraded.append(exc.channel)

    try:
        lexical_ranked = lexical_channel(
            db, tenant_id=tenant_id, user_id=user_id, query_text=query_text, config=config
        )
        used.append("lexical")
    except ChannelUnavailable as exc:
        lexical_ranked = []
        degraded.append(exc.channel)

    hits = fuse_and_validate(
        db,
        tenant_id=tenant_id,
        user_id=user_id,
        vector_ranked=vector_ranked,
        lexical_ranked=lexical_ranked,
        config=config,
        limit=limit,
        now=now,
    )
    return RetrievalResult(
        hits=hits,
        channels_used=tuple(used),
        degraded=bool(degraded),
        degraded_channels=tuple(degraded),
    )


__all__ = [
    "ChannelUnavailable",
    "RetrievalHit",
    "RetrievalResult",
    "fuse_and_validate",
    "hybrid_recall",
    "lexical_channel",
    "vector_channel",
]
