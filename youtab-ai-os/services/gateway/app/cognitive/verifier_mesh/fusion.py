"""Verifier Mesh fusion — deterministic, capability-preserving evidence fusion.

Design invariants (all tested):

* **No completion without proof.** An empty signal set, a missing required
  verifier, or a PASS without evidence never fuses to PASS — it fuses to
  UNCERTAIN. Only a proven PASS authorizes claiming completion.
* **A required FAIL dominates.** If any *required* verifier fails, the fusion is
  FAIL regardless of how many others passed.
* **Contradictions surface, never resolve silently.** A PASS/FAIL disagreement
  is recorded in ``conflicts`` and blocks PASS (fusion becomes FAIL if the fail
  is required, else UNCERTAIN) — the mesh never picks success over a dissenting
  verifier.
* **No silent reduction.** Every input signal is counted; ``conflicts`` and
  ``contributing`` account for all of them; there is no arbitrary top-K.

The function is pure and deterministic: the same signals + policy always fuse to
the same verdict, which is what makes verdict replay and recovery reproducible.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.cognitive.verifier_mesh.contracts import (
    FusedVerdict,
    FusionPolicy,
    Verdict,
    VerifierSignal,
)


def _describe(sig: VerifierSignal) -> str:
    ev = sig.evidence_ref or "no-evidence"
    req = "required" if sig.required else "optional"
    return f"{sig.kind.value}:{sig.verdict.value}({req},conf={sig.confidence:.2f},{ev})"


def fuse(signals: Sequence[VerifierSignal], policy: FusionPolicy | None = None) -> FusedVerdict:
    """Fuse verifier signals into one evidence-backed :class:`FusedVerdict`."""
    policy = policy or FusionPolicy()
    n = len(signals)
    contributing = tuple(_describe(s) for s in signals)

    if n == 0:
        return FusedVerdict(
            verdict=Verdict.UNCERTAIN,
            confidence=0.0,
            reason="no verifier signals; completion cannot be claimed without proof",
            signal_count=0,
        )

    passes = [s for s in signals if s.verdict is Verdict.PASS]
    fails = [s for s in signals if s.verdict is Verdict.FAIL]
    required_fail = [s for s in fails if s.required]

    # Every PASS/FAIL disagreement is a recorded contradiction (all of them).
    conflicts: tuple[str, ...] = ()
    if passes and fails:
        conflicts = tuple(
            _describe(s) for s in signals if s.verdict in (Verdict.PASS, Verdict.FAIL)
        )

    evidence_refs = tuple(s.evidence_ref for s in signals if s.evidence_ref)

    # Rule 1 — a required verifier failed: FAIL dominates.
    if required_fail:
        conf = max(s.confidence for s in required_fail)
        return FusedVerdict(
            Verdict.FAIL,
            confidence=conf,
            reason=f"{len(required_fail)} required verifier(s) failed",
            signal_count=n,
            conflicts=conflicts,
            contributing=contributing,
            evidence_refs=evidence_refs,
        )

    # Rule 2 — a required verifier kind is missing: cannot prove completion.
    present_kinds = {s.kind for s in signals}
    missing = [k.value for k in policy.required_kinds if k not in present_kinds]
    if missing:
        return FusedVerdict(
            Verdict.UNCERTAIN,
            confidence=0.0,
            reason=f"required verifier kind(s) missing, insufficient proof: {missing}",
            signal_count=n,
            conflicts=conflicts,
            contributing=contributing,
            evidence_refs=evidence_refs,
        )

    # Rule 3 — any FAIL at all (non-required) contradicts a PASS: do not pass over it.
    if fails:
        return FusedVerdict(
            Verdict.UNCERTAIN,
            confidence=max(s.confidence for s in fails),
            reason="a verifier reported FAIL; contradiction unresolved, completion not claimed",
            signal_count=n,
            conflicts=conflicts,
            contributing=contributing,
            evidence_refs=evidence_refs,
        )

    # Rule 4 — no fails. A PASS requires evidence + minimum confidence.
    qualifying_pass = [
        s
        for s in passes
        if (s.evidence_ref or not policy.require_evidence_for_pass)
        and s.confidence >= policy.min_pass_confidence
    ]
    qualifying_ids = {id(s) for s in qualifying_pass}

    # Rule 4a — a verifier flagged ``required`` must ITSELF be a qualifying,
    # evidenced PASS. A required verifier that returned UNCERTAIN — or a PASS
    # lacking evidence or minimum confidence — cannot be overridden by other
    # verifiers' passes: without its own proof, completion is not proven. (A
    # required FAIL is already handled by Rule 1.)
    required_unproven = [s for s in signals if s.required and id(s) not in qualifying_ids]
    if required_unproven:
        return FusedVerdict(
            Verdict.UNCERTAIN,
            confidence=0.0,
            reason=(
                f"{len(required_unproven)} required verifier(s) did not pass with "
                "evidence (uncertain/unproven); completion not claimed"
            ),
            signal_count=n,
            conflicts=conflicts,
            contributing=contributing,
            evidence_refs=evidence_refs,
        )

    # Every required kind must be represented by a qualifying PASS.
    qualifying_kinds = {s.kind for s in qualifying_pass}
    required_kinds_passed = all(k in qualifying_kinds for k in policy.required_kinds)

    if qualifying_pass and required_kinds_passed:
        # Weakest-link confidence: the fused PASS is only as strong as its least
        # confident contributor, so an overconfident single verifier cannot
        # inflate the verdict.
        conf = min(s.confidence for s in qualifying_pass)
        return FusedVerdict(
            Verdict.PASS,
            confidence=conf,
            reason="all required verifiers passed with evidence",
            signal_count=n,
            conflicts=conflicts,
            contributing=contributing,
            evidence_refs=evidence_refs,
        )

    # Otherwise: not enough proven PASS evidence — stay UNCERTAIN, never PASS.
    return FusedVerdict(
        Verdict.UNCERTAIN,
        confidence=0.0,
        reason="insufficient PASS evidence (no qualifying evidenced PASS) to claim completion",
        signal_count=n,
        conflicts=conflicts,
        contributing=contributing,
        evidence_refs=evidence_refs,
    )


__all__ = ["fuse"]
