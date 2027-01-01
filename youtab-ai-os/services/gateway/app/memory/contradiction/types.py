"""Value types and constants for memory contradiction / supersession (ADR-0043).

This module carries **no** database or engine dependency. It defines the
owner-scoped :class:`Claim` a detector reads, the :class:`ContradictionVerdict`
it emits, the :class:`ClaimRef` a correction points at, and the small set of
string constants that name the supersession edge kind, its version, and the two
edge statuses.

Keeping these here — free of SQLAlchemy and of any Engine client — is what lets
detection be *engine-neutral* (ADR-0043 ND-02): a verdict is a function of the
stored claim fields and their similarity, never of any model's output shape.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import datetime

# ---------------------------------------------------------------------------
# Supersession edge contract (versioned — ND-10).
# ---------------------------------------------------------------------------

#: The one edge kind this decision introduces: the superseded claim *supersedes*
#: to the superseding claim. A later major version may add fields; a walker that
#: does not understand a major must fail explicitly rather than silently ignore.
EDGE_KIND_SUPERSEDES = "supersedes"

#: Version of the edge-kind contract. Bumped only on an incompatible change.
EDGE_KIND_VERSION = 1

#: The edge is in effect: its superseded claim is excluded from normal recall.
EDGE_STATUS_ACTIVE = "active"

#: The edge has itself been reversed by a later supersession (ND-12). The row is
#: **retained** as history; only its currency flag changes, so recall stops
#: honouring it. It is never deleted.
EDGE_STATUS_REVERSED = "reversed"

#: Closed domain of edge statuses, in migration/model order.
EDGE_STATUSES: tuple[str, ...] = (EDGE_STATUS_ACTIVE, EDGE_STATUS_REVERSED)

# ---------------------------------------------------------------------------
# Resolution thresholds (threshold-driven, not per-domain — ND-05).
# ---------------------------------------------------------------------------

#: Default confidence floor below which a detected contradiction is *held for
#: review* rather than auto-applied (ADR-0043 failure semantics / ND-08). A
#: correction is only applied automatically when confidence >= this floor.
_DEFAULT_CONFIDENCE_FLOOR = 0.5

#: Default subject-match floor: two claims are only candidates for contradiction
#: when they are about the *same subject* to at least this degree. Below it they
#: are simply different claims, not a contradiction.
_DEFAULT_SUBJECT_MATCH_FLOOR = 0.5


def default_confidence_floor() -> float:
    """The confidence floor, env-tunable per ADR-0010 (no compiled ceiling)."""
    raw = os.getenv("MEMORY_CONTRADICTION_CONFIDENCE_FLOOR")
    if raw is None:
        return _DEFAULT_CONFIDENCE_FLOOR
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return _DEFAULT_CONFIDENCE_FLOOR


def default_subject_match_floor() -> float:
    """The subject-match floor, env-tunable per ADR-0010."""
    raw = os.getenv("MEMORY_CONTRADICTION_SUBJECT_MATCH_FLOOR")
    if raw is None:
        return _DEFAULT_SUBJECT_MATCH_FLOOR
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return _DEFAULT_SUBJECT_MATCH_FLOOR


def normalize(text: str) -> str:
    """Case- and whitespace-insensitive key used for subject / value matching."""
    return " ".join(text.strip().lower().split())


def cosine_similarity(a: tuple[float, ...] | None, b: tuple[float, ...] | None) -> float:
    """Cosine similarity in ``[0, 1]`` (clamped); ``0.0`` if either is absent.

    Used only when subjects are free text and both claims carry an embedding in
    the *same* space. The similarity is the sole numeric input to detection, so
    that a verdict depends on stored vectors and nothing Engine-specific.
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


# ---------------------------------------------------------------------------
# Claim — the owner-scoped unit detection reads.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Claim:
    """One owner-scoped assertion, independent of any storage row shape.

    ``subject`` is a normalised key naming *what the claim is about* (e.g. the
    entity + predicate). ``value`` is *what it asserts*. Two claims collide when
    they are about the same subject in the same owner scope and one commensurable
    embedding space, yet assert different values (or opposite polarity).
    """

    id: str
    kind: str  # MemoryKind value: "episodic" | "reflective"
    tenant_id: str
    subject: str
    value: str
    user_id: str | None = None
    workspace_id: str | None = None
    agent_id: str | None = None
    polarity: bool = True  # True asserts the value; False negates it
    occurred_at: datetime | None = None
    confidence: float = 1.0
    embedding: tuple[float, ...] | None = None
    embedding_space: str = "default"

    def same_owner_scope(self, other: Claim) -> bool:
        """Owner scope is (tenant, user, workspace). Detection never crosses it."""
        return (
            self.tenant_id == other.tenant_id
            and self.user_id == other.user_id
            and self.workspace_id == other.workspace_id
        )

    def same_embedding_space(self, other: Claim) -> bool:
        """Similarity is only commensurable within one embedding space (ADR-0042)."""
        return self.embedding_space == other.embedding_space


@dataclass(frozen=True)
class ContradictionVerdict:
    """The typed result of comparing two claims.

    ``contradicts`` records whether the two claims logically conflict.
    ``held_for_review`` records that the confidence fell below the floor, so the
    resolution must **not** be auto-applied — it is surfaced, not silently
    decided (ADR-0043 failure semantics). ``should_supersede`` is the single
    predicate a caller consults before applying a correction.
    """

    contradicts: bool
    confidence: float
    reason: str
    held_for_review: bool = False
    subject_similarity: float = 0.0
    superseded_id: str | None = None
    superseding_id: str | None = None

    @property
    def should_supersede(self) -> bool:
        """Apply automatically only for a real contradiction above the floor."""
        return self.contradicts and not self.held_for_review


@dataclass(frozen=True)
class ClaimRef:
    """A durable pointer at a stored claim, carrying its owner scope.

    A correction points from one ref to another. The scope fields travel with
    the ref so the supersession manager can refuse a cross-owner or cross-
    workspace edge without a second lookup (ADR-0043 ND-09).
    """

    id: str
    kind: str  # "episodic" | "reflective"
    tenant_id: str
    user_id: str | None = None
    workspace_id: str | None = None
    provenance: dict = field(default_factory=dict)

    def same_owner_scope(self, other: ClaimRef) -> bool:
        return (
            self.tenant_id == other.tenant_id
            and self.user_id == other.user_id
            and self.workspace_id == other.workspace_id
        )


__all__ = [
    "EDGE_KIND_SUPERSEDES",
    "EDGE_KIND_VERSION",
    "EDGE_STATUS_ACTIVE",
    "EDGE_STATUS_REVERSED",
    "EDGE_STATUSES",
    "Claim",
    "ClaimRef",
    "ContradictionVerdict",
    "cosine_similarity",
    "default_confidence_floor",
    "default_subject_match_floor",
    "normalize",
]
