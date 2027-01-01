"""Verifier Mesh (Simorgh V2 primitive #5).

Fuses independent verifier signals into one evidence-backed verdict and records
it durably. The substrate for evidence-based termination: no completion is
claimed without proof, and verifier disagreement is surfaced, never silenced.
"""

from __future__ import annotations

from app.cognitive.verifier_mesh.contracts import (
    FusedVerdict,
    FusionPolicy,
    Verdict,
    VerifierKind,
    VerifierSignal,
)
from app.cognitive.verifier_mesh.fusion import fuse
from app.cognitive.verifier_mesh.store import (
    PostgresVerdictLedger,
    StoredVerdict,
    VerdictScope,
    derive_verdict_id,
)

__all__ = [
    "FusedVerdict",
    "FusionPolicy",
    "PostgresVerdictLedger",
    "StoredVerdict",
    "Verdict",
    "VerdictScope",
    "VerifierKind",
    "VerifierSignal",
    "derive_verdict_id",
    "fuse",
]
