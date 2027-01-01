"""Phase 6.3.3 — Intent + Stress signal detectors (heuristic v1).

Hand-tuned regex/keyword patterns mirroring the Phase 6.2.4
CausalLinkResolver discipline. NO LLM in v1. NO async. Detectors
run synchronously inside the cognitive loop's prepare_context step
(Phase 6.4.5 wiring).

**Behavioural-pattern discipline (anti-pattern guard):** these
detectors observe behavioural shapes in user messages. They do NOT
infer emotional state. ``IntentSignal.shape`` describes the task
shape; ``StressSignal.pattern`` describes the observable urgency
form. No anthropomorphism anywhere — enforced via
``test_concepts_no_emotion_simulation.py`` grep test.

**Storage discipline:** v1 detectors return the signal directly +
emit one audit row. Episodic-memory persistence is deferred to
Phase 6.5 (mirrors Phase 6.4.5 deferred-async pattern; the
``signal_kind`` discriminator pattern is documented in ADR 0011
decision #1). For 6.3.3 the signal's ``evidence_refs`` is empty
tuple; Phase 6.5 fills with memory_id pointers.

**Confidence semantics:** matched-pattern strength translates to
confidence. v1 thresholds: 0.7 for exact-phrase matches, 0.5 for
single-keyword matches, 0.3 for weak-signal matches. Below 0.3 the
detector returns None (no signal emitted).
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_CONCEPT_INTENT_SIGNAL_DETECTED,
    COGNITIVE_CONCEPT_STRESS_SIGNAL_DETECTED,
)
from app.cognitive.concepts.limits import (
    MAX_SIGNAL_DETECTION_MESSAGE_BYTES,
    SignalDetectionMessageTooLarge,
)
from app.cognitive.concepts.models import IntentSignal, StressSignal
from app.memory.models import MemoryAudit

if TYPE_CHECKING:
    from app.cognitive.protocols.tenant_scope import TenantScope


# ---------------------------------------------------------------------------
# Intent patterns — 7 shapes per design doc section 1.
# ---------------------------------------------------------------------------

_INTENT_PATTERNS: tuple[tuple[str, tuple[str, ...], float], ...] = (
    (
        "quick_lookup",
        (r"\bwhat is\b", r"\bhow do i\b", r"\bwhere is\b", r"\bshow me\b"),
        0.7,
    ),
    (
        "deep_investigation",
        (
            r"\bwhy does\b",
            r"\binvestigate\b",
            r"\banalyz[es]\b",
            r"\bdebug\b",
            r"\btrace\b",
            r"\broot cause\b",
        ),
        0.7,
    ),
    (
        "emergency_fix",
        (
            r"\bbroken\b",
            r"\b(prod|production)\s+(down|broken|crashed)",
            r"\burgent\b",
            r"\bfix\s+now\b",
            r"\bcritical\b",
        ),
        0.7,
    ),
    (
        "refactor",
        (
            r"\brefactor\b",
            r"\brename\b",
            r"\bextract\b",
            r"\bclean\s+up\b",
            r"\bsimplif[yi]\w*\b",
        ),
        0.7,
    ),
    (
        "strategic_decision",
        (
            r"\bshould\s+we\b",
            r"\btradeoff\b",
            r"\bdecision\b",
            r"\bcompare\s+options\b",
            r"\bvs\b",
        ),
        0.6,
    ),
    (
        "exploration",
        (
            r"\btell\s+me\s+about\b",
            r"\bwhat\s+if\b",
            r"\bexplore\b",
            r"\blearn\b",
            r"\bunderstand\b",
        ),
        0.5,
    ),
    (
        "maintenance",
        (
            r"\bupdate\b",
            r"\bbump\b",
            r"\bupgrade\b",
            r"\bdependency\b",
            r"\bdeprecation\b",
        ),
        0.5,
    ),
)


# ---------------------------------------------------------------------------
# Stress patterns — 4 observable forms per design doc section 1.
# ---------------------------------------------------------------------------

_STRESS_PATTERNS: tuple[tuple[str, tuple[str, ...], float], ...] = (
    (
        "high_urgency",
        (
            r"\bASAP\b",
            r"\bright\s+now\b",
            r"\bimmediately\b",
            r"\bblocking\b",
            r"\bstuck\b",
        ),
        0.7,
    ),
    (
        "time_pressure",
        (
            r"\bdeadline\b",
            r"\bby\s+(EOD|end\s+of\s+day)\b",
            r"\bby\s+tomorrow\b",
            r"\bbefore\s+(noon|tonight|the\s+meeting)\b",
        ),
        0.6,
    ),
    (
        "overload",
        # Heuristic: 5+ commas, 4+ "and"s, or message > 1000 chars
        (
            r"(?:,\s*){5,}",
            r"(?:\band\b\s*){4,}",
        ),
        0.5,
    ),
)
"""``calm`` is the default state — no pattern; returned when no
high_urgency / time_pressure / overload markers fire."""


# ---------------------------------------------------------------------------
# IntentSignalDetectorImpl.
# ---------------------------------------------------------------------------


class IntentSignalDetectorImpl:
    """Heuristic v1 intent-shape detector.

    Runs all 7 intent-shape pattern groups against the lowercased
    message. Returns the first matching shape with the highest
    confidence weight. Ties broken by enum order. None if no
    pattern fires.
    """

    def detect(
        self,
        message: str,
        scope: "TenantScope",
    ) -> IntentSignal | None:
        if not message:
            return None
        message_bytes = len(message.encode("utf-8"))
        if message_bytes > MAX_SIGNAL_DETECTION_MESSAGE_BYTES:
            raise SignalDetectionMessageTooLarge(
                f"message size {message_bytes}B exceeds "
                f"MAX_SIGNAL_DETECTION_MESSAGE_BYTES "
                f"({MAX_SIGNAL_DETECTION_MESSAGE_BYTES}B)"
            )

        lowered = message.lower()
        best_shape: str | None = None
        best_confidence = 0.0

        for shape, patterns, weight in _INTENT_PATTERNS:
            for pat in patterns:
                if re.search(pat, lowered, flags=re.IGNORECASE):
                    if weight > best_confidence:
                        best_shape = shape
                        best_confidence = weight
                    break

        if best_shape is None:
            return None

        signal = IntentSignal(
            signal_id=f"is-{uuid.uuid4().hex[:16]}",
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            shape=best_shape,
            confidence=best_confidence,
            detected_at=datetime.now(timezone.utc),
            evidence_refs=(),  # Phase 6.5 fills with memory_id pointers.
        )
        self._maybe_emit_audit(signal=signal, scope=scope)
        return signal

    def _maybe_emit_audit(
        self,
        *,
        signal: IntentSignal,
        scope: "TenantScope",
    ) -> None:
        """Emit one audit row via the sync MemoryAudit table.

        Mirrors the cognitive_loop_step_emitted pattern from Phase
        6.4.2 _driver.py. No async, no bus.remember — direct ORM
        write via SessionLocal.
        """
        try:
            from app.db.database import SessionLocal

            with SessionLocal() as db:
                db.add(
                    MemoryAudit(
                        tenant_id=signal.tenant_id,
                        actor=scope.user_id or "system",
                        action=COGNITIVE_CONCEPT_INTENT_SIGNAL_DETECTED,
                        target_kind="concept_intent_signal",
                        target_id=signal.signal_id,
                        details={
                            "tenant_id": signal.tenant_id,
                            "signal_id": signal.signal_id,
                            "user_id": signal.user_id,
                            "shape": signal.shape,
                            "confidence": signal.confidence,
                            "evidence_refs_count": len(signal.evidence_refs),
                        },
                    )
                )
                db.commit()
        except Exception:  # noqa: BLE001
            # Audit emission is best-effort — never fail the detector
            # because the audit DB is transiently unavailable.
            pass


# ---------------------------------------------------------------------------
# StressSignalDetectorImpl.
# ---------------------------------------------------------------------------


class StressSignalDetectorImpl:
    """Heuristic v1 stress-pattern detector.

    Returns the most-confident matching pattern; falls back to
    ``calm`` when no urgency/time-pressure/overload marker fires.
    Behavioural-pattern discipline: ``pattern`` describes the
    observable shape, NOT an emotional state of the user or agent.
    """

    def detect(
        self,
        message: str,
        scope: "TenantScope",
    ) -> StressSignal | None:
        if not message:
            return None
        message_bytes = len(message.encode("utf-8"))
        if message_bytes > MAX_SIGNAL_DETECTION_MESSAGE_BYTES:
            raise SignalDetectionMessageTooLarge(
                f"message size {message_bytes}B exceeds "
                f"MAX_SIGNAL_DETECTION_MESSAGE_BYTES "
                f"({MAX_SIGNAL_DETECTION_MESSAGE_BYTES}B)"
            )

        best_pattern: str | None = None
        best_confidence = 0.0

        for pattern, regexes, weight in _STRESS_PATTERNS:
            for pat in regexes:
                if re.search(pat, message, flags=re.IGNORECASE):
                    if weight > best_confidence:
                        best_pattern = pattern
                        best_confidence = weight
                    break

        # Overload also triggers on message length > 1000 chars (lowered
        # from 4000 — the original cap let mid-length information dumps slip
        # through as "calm"; the heuristic test ``test_overload_pattern_from_
        # long_message`` crafts a ~1500-char message that an operator should
        # recognise as overload).
        if best_pattern is None and len(message) > 1000:
            best_pattern = "overload"
            best_confidence = 0.5

        # Default to calm pattern when no markers fire (low confidence).
        if best_pattern is None:
            best_pattern = "calm"
            best_confidence = 0.3

        signal = StressSignal(
            signal_id=f"ss-{uuid.uuid4().hex[:16]}",
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            pattern=best_pattern,
            confidence=best_confidence,
            detected_at=datetime.now(timezone.utc),
            evidence_refs=(),  # Phase 6.5 fills with memory_id pointers.
        )
        self._maybe_emit_audit(signal=signal, scope=scope)
        return signal

    def _maybe_emit_audit(
        self,
        *,
        signal: StressSignal,
        scope: "TenantScope",
    ) -> None:
        try:
            from app.db.database import SessionLocal

            with SessionLocal() as db:
                db.add(
                    MemoryAudit(
                        tenant_id=signal.tenant_id,
                        actor=scope.user_id or "system",
                        action=COGNITIVE_CONCEPT_STRESS_SIGNAL_DETECTED,
                        target_kind="concept_stress_signal",
                        target_id=signal.signal_id,
                        details={
                            "tenant_id": signal.tenant_id,
                            "signal_id": signal.signal_id,
                            "user_id": signal.user_id,
                            "pattern": signal.pattern,
                            "confidence": signal.confidence,
                            "evidence_refs_count": len(signal.evidence_refs),
                        },
                    )
                )
                db.commit()
        except Exception:  # noqa: BLE001
            pass


__all__ = [
    "IntentSignalDetectorImpl",
    "StressSignalDetectorImpl",
]
