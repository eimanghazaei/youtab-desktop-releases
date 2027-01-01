"""Importance scoring for incoming memories.

A memory's importance is a scalar in [0, 1] computed at write-time. It
weights both retrieval (the ``γ`` term in the composite score) and
forgetting (high-importance memories decay slower).

Two providers:

- ``heuristic`` — fast, deterministic, no external calls. Combines length,
  surprise (rare-word density), and explicit signal markers ("important",
  "remember", direct user assertions, name-of-self mentions). Sufficient
  while we're booting; tunable per locale.
- ``llm`` — asks an LLM judge ("On a scale 1-10, how important is this
  memory for future recall?") with a calibrated prompt. Higher quality,
  costs tokens. Used for high-stakes paths (call summaries, user
  assertions) where a few extra tokens are cheap.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Protocol

from app.memory.config import get_memory_config
from app.memory.types import MemoryEvent, MemoryKind

log = logging.getLogger(__name__)


class ImportanceScorer(Protocol):
    name: str

    def score(self, event: MemoryEvent) -> float: ...


# ---------------------------------------------------------------------------


_KIND_BASELINE: dict[MemoryKind, float] = {
    MemoryKind.SENSORY: 0.05,
    MemoryKind.WORKING: 0.10,
    MemoryKind.SHORT_TERM: 0.20,
    MemoryKind.EPISODIC: 0.40,
    MemoryKind.SEMANTIC: 0.55,
    MemoryKind.PROCEDURAL: 0.55,
    MemoryKind.REFLECTIVE: 0.70,
}

_HIGH_SIGNAL_PATTERNS = [
    re.compile(r"\b(important|critical|remember|don'?t forget|key|crucial)\b", re.I),
    re.compile(r"\b(my|i am|i'?m|i live|my name|my number|my email)\b", re.I),
    re.compile(r"\b(prefer|always|never|hate|love)\b", re.I),
]
_LOW_SIGNAL_PATTERNS = [
    re.compile(r"\b(uh|um|hmm|ok|okay|alright|got it)\b", re.I),
]


class HeuristicImportanceScorer:
    """No-LLM baseline.

    Score = sigmoid( baseline(kind)
                    + length_bonus
                    + signal_bonus
                    + tag_bonus
                    - low_signal_penalty )

    Calibrated so that an unremarkable chat turn lands around 0.4 and a
    user assertion of a personal fact lands around 0.75.
    """

    name = "heuristic"

    def score(self, event: MemoryEvent) -> float:
        if event.importance_hint is not None:
            return float(event.importance_hint)

        text = event.content
        baseline = _KIND_BASELINE.get(event.kind, 0.30)
        # Length: normalize to [0, 0.20] over 0..400 chars.
        length_bonus = min(len(text), 400) / 400.0 * 0.20
        # High-signal: each match contributes 0.10, capped at 0.30.
        high_hits = sum(1 for p in _HIGH_SIGNAL_PATTERNS if p.search(text))
        high_bonus = min(high_hits, 3) * 0.10
        # Tags: assert/important tags push it up.
        tag_bonus = (
            0.10 if any(t in {"important", "fact", "preference"} for t in event.tags) else 0.0
        )
        # Low-signal penalty.
        low_hits = sum(1 for p in _LOW_SIGNAL_PATTERNS if p.search(text))
        low_penalty = min(low_hits, 2) * 0.10

        raw = baseline + length_bonus + high_bonus + tag_bonus - low_penalty
        # Sigmoid-squash to [0, 1] but preserve linear behaviour in the middle.
        return 1.0 / (1.0 + math.exp(-4.0 * (raw - 0.5)))


class LLMImportanceScorer:
    """Calibrated LLM judge. Plugs into the existing provider router.

    Imported lazily so that environments without OpenAI/Ollama can still
    boot. Falls back to heuristic on any failure (timeout, quota, network).
    """

    name = "llm"

    def __init__(self) -> None:
        self._fallback = HeuristicImportanceScorer()

    def score(self, event: MemoryEvent) -> float:
        if event.importance_hint is not None:
            return float(event.importance_hint)
        try:
            # Lazy import — keeps the boot path light and avoids circular imports.
            from app.core.router import (  # type: ignore[import-not-found]
                CognitivePurpose,
                get_provider,
            )

            # Refuses when no Engine is assigned or admitted, and the `except`
            # below then falls back to the HEURISTIC scorer. That fallback is
            # kept deliberately: it is a declared deterministic scorer, not a
            # language model pretending to be one, so it cannot be mistaken for
            # a judgement an Engine made. The stub could be.
            provider = get_provider(CognitivePurpose.MEMORY_IMPORTANCE)
            prompt = (
                "Rate the long-term importance of the following memory on a scale "
                "from 1 (forgettable) to 10 (highly memorable / personally significant). "
                "Reply with ONLY the integer.\n\n"
                f"Memory: {event.content[:1000]}"
            )
            # We use a synchronous call into a sync wrapper; in production the
            # bus batches these via the embedding worker.
            import asyncio

            result = asyncio.get_event_loop().run_until_complete(provider.chat(prompt))
            raw = (result.get("message") or "").strip()
            digit = re.search(r"\b([1-9]|10)\b", raw)
            if digit is None:
                raise ValueError(f"unparseable importance: {raw!r}")
            return int(digit.group(1)) / 10.0
        except Exception as exc:  # pragma: no cover — exercise via integration tests
            log.warning("LLM importance scoring failed (%s); falling back to heuristic.", exc)
            return self._fallback.score(event)


# ---------------------------------------------------------------------------


_singleton: ImportanceScorer | None = None


def get_importance_scorer() -> ImportanceScorer:
    global _singleton
    if _singleton is not None:
        return _singleton
    cfg = get_memory_config()
    if cfg.importance_provider == "llm":
        _singleton = LLMImportanceScorer()
    else:
        _singleton = HeuristicImportanceScorer()
    return _singleton
