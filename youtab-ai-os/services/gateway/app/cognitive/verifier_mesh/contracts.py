"""Verifier Mesh (V2 primitive #5) — typed contracts.

The Verifier Mesh fuses independent verifier *signals* into one evidence-backed
verdict — ``PASS`` / ``FAIL`` / ``UNCERTAIN`` — with every conflict recorded. It
is the substrate for evidence-based termination: Simorgh never claims a goal
complete without proof, and a contradiction between verifiers is surfaced, never
silently resolved in favour of success.

This module is provider- and storage-neutral: it imports no engine, no memory, no
knowledge store. Specific verifiers (goal verification, ADR-0014 claim
verification, deterministic/schema/security checks, …) produce
:class:`VerifierSignal` values; the mesh consumes them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Verdict(StrEnum):
    """The canon fusion vocabulary (`02_SUPERSEDING_CANON_V2` Verifier Mesh)."""

    PASS = "pass"  # noqa: S105 (verdict label, not a secret)
    FAIL = "fail"
    UNCERTAIN = "uncertain"


class VerifierKind(StrEnum):
    """The independent verifier families the mesh can fuse. New kinds may be
    added without changing fusion — the mesh treats them uniformly and only the
    ``required`` flag and policy decide weight."""

    DETERMINISTIC = "deterministic"
    TEST = "test"
    SCHEMA = "schema"
    STATE = "state"
    SEMANTIC = "semantic"
    SECURITY = "security"
    POLICY = "policy"
    EXTERNAL = "external"
    CROSS_MODEL = "cross_model"
    HUMAN = "human"


@dataclass(frozen=True)
class VerifierSignal:
    """One verifier's opinion about the subject under verification.

    ``required`` marks a verifier that must ITSELF pass with evidence for the
    fusion to PASS: its FAIL dominates (→ FAIL), and its absence OR any non-PASS
    outcome — UNCERTAIN, or a PASS lacking evidence/confidence — blocks a PASS
    (→ UNCERTAIN); it can never be overridden by another verifier's PASS.
    ``evidence_ref`` is an opaque, resolvable pointer to the proof (a test-run id,
    a ledger event, a state snapshot) — a PASS without evidence cannot, by policy,
    produce a PASS fusion.
    """

    kind: VerifierKind
    verdict: Verdict
    confidence: float = 1.0
    required: bool = False
    evidence_ref: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0,1], got {self.confidence!r}")


@dataclass(frozen=True)
class FusionPolicy:
    """How the mesh fuses. Defaults are conservative: proof is required for PASS,
    and any doubt resolves to UNCERTAIN rather than PASS."""

    #: Verifier kinds that MUST be present and passing for a PASS. Absence of any
    #: of these yields UNCERTAIN (insufficient proof), never a silent PASS.
    required_kinds: tuple[VerifierKind, ...] = ()
    #: A PASS signal only counts toward a PASS fusion if it carries evidence.
    require_evidence_for_pass: bool = True
    #: Minimum confidence a PASS signal must carry to count toward a PASS.
    min_pass_confidence: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_pass_confidence <= 1.0:
            raise ValueError("min_pass_confidence must be in [0,1]")


@dataclass(frozen=True)
class FusedVerdict:
    """The mesh's fused decision, with full provenance and no silent reduction.

    ``signal_count`` and the ``conflicts`` list account for *every* input signal;
    the mesh never truncates to an arbitrary top-K, never drops a dissenting
    verifier, and never reduces recall of the evidence set.
    """

    verdict: Verdict
    confidence: float
    reason: str
    signal_count: int
    conflicts: tuple[str, ...] = ()
    contributing: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()

    @property
    def is_complete(self) -> bool:
        """Only a proven PASS authorizes claiming completion."""
        return self.verdict is Verdict.PASS


__all__ = [
    "FusedVerdict",
    "FusionPolicy",
    "Verdict",
    "VerifierKind",
    "VerifierSignal",
]
