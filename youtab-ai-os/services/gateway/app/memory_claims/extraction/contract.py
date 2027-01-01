"""The strict, untrusted candidate-output contract for claim extraction.

An Engine's response is untrusted data, never instructions and never adopted
Knowledge. This module parses it into typed candidates and refuses anything that
is not shaped like the contract. A top-level shape failure is a terminal
``InvalidExtractionOutput`` (the job fails without retry); an individual
malformed item is dropped so the well-formed items in the same batch can still be
validated. Confidence is carried through as advisory metadata only — it can never
substitute for grounding or authority.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


class InvalidExtractionOutput(Exception):
    """The Engine output is not a JSON array of candidate objects."""


@dataclass(frozen=True, slots=True)
class CandidateAssertion:
    subject: str
    predicate: str
    object_type: str
    object_value: Any
    polarity: str
    qualifiers: dict[str, Any] = field(default_factory=dict)
    unit: str | None = None
    locale: str | None = None
    source_span: dict[str, Any] | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    observed_at: str | None = None
    confidence: float | None = None


def _coerce_item(item: Any) -> CandidateAssertion | None:
    if not isinstance(item, dict):
        return None
    subject = item.get("subject")
    predicate = item.get("predicate")
    object_type = item.get("object_type")
    polarity = item.get("polarity", "positive")
    if not isinstance(subject, str) or not isinstance(predicate, str):
        return None
    if not isinstance(object_type, str) or not isinstance(polarity, str):
        return None
    qualifiers = item.get("qualifiers") or {}
    if not isinstance(qualifiers, dict):
        qualifiers = {}
    confidence = item.get("confidence")
    if confidence is not None:
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = None
    span = item.get("source_span")
    if span is not None and not isinstance(span, dict):
        span = None
    return CandidateAssertion(
        subject=subject,
        predicate=predicate,
        object_type=object_type,
        object_value=item.get("object_value"),
        polarity=polarity,
        qualifiers=qualifiers,
        unit=item.get("unit") if isinstance(item.get("unit"), str) else None,
        locale=item.get("locale") if isinstance(item.get("locale"), str) else None,
        source_span=span,
        valid_from=item.get("valid_from") if isinstance(item.get("valid_from"), str) else None,
        valid_to=item.get("valid_to") if isinstance(item.get("valid_to"), str) else None,
        observed_at=item.get("observed_at") if isinstance(item.get("observed_at"), str) else None,
        confidence=confidence,
    )


def parse_candidates(raw: Any, *, max_items: int) -> list[CandidateAssertion]:
    """Parse an Engine response into candidate assertions.

    Accepts a JSON string, a list, or a ``{"assertions": [...]}`` envelope.
    Raises :class:`InvalidExtractionOutput` when the top-level shape is wrong;
    silently drops individual malformed items (they simply never become claims).
    """

    payload: Any = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise InvalidExtractionOutput(f"output is not JSON: {error}") from error
    if isinstance(payload, dict):
        payload = payload.get("assertions", payload.get("claims"))
    if payload is None:
        return []
    if not isinstance(payload, list):
        raise InvalidExtractionOutput("output is not a JSON array of assertions")
    if len(payload) > max_items:
        # Oversized batches are refused wholesale: an Engine that ignores the
        # cap is not producing a trustworthy result.
        raise InvalidExtractionOutput(
            f"output has {len(payload)} items, exceeding the cap of {max_items}"
        )
    candidates: list[CandidateAssertion] = []
    for item in payload:
        coerced = _coerce_item(item)
        if coerced is not None:
            candidates.append(coerced)
    return candidates
