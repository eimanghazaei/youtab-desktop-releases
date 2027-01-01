"""Content-derived identity for jobs, assertions and semantic facts.

ADR-0068 (§5.1) requires *content-derived* identity, never ordinal position:
reordering an Engine's output must not create new assertions, and re-extracting
the same source under the same policy/schema generation must not enqueue a
second job. Both properties come from hashing a canonical, normalized
representation of the meaningful content, and from binding every hash to the
full principal scope so no fingerprint is global and a uniqueness failure can
never disclose another tenant's data.

Normalization is deliberately conservative and lossless-for-identity: it folds
case and surrounding whitespace and sorts qualifier keys, so "Uses  Slack" and
"uses slack" collapse to one identity, while polarity, units and locale stay
significant so "uses Slack" and "does not use Slack" never collide.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any

from .scope import ClaimScope


def _norm_text(value: str | None) -> str:
    """NFKC-fold, strip, collapse internal whitespace and lowercase.

    NFKC first so visually identical unicode forms share one identity; a hostile
    zero-width or look-alike character cannot mint a second fingerprint for the
    same words.
    """

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", value)
    return " ".join(text.split()).strip().lower()


def _norm_qualifiers(qualifiers: dict[str, Any] | None) -> list[list[str]]:
    """Qualifiers as a sorted list of ``[key, value]`` pairs.

    A dict has no inherent order, so sorting the normalized pairs makes the same
    qualifiers hash identically regardless of how the Engine emitted them.
    """

    if not qualifiers:
        return []
    pairs = [
        [_norm_text(str(key)), _norm_text(json.dumps(value, sort_keys=True, default=str))]
        for key, value in qualifiers.items()
    ]
    return sorted(pairs)


def _digest(payload: dict[str, Any]) -> str:
    """A stable hex digest of a canonical JSON payload."""

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def source_content_hash(content: str | None) -> str:
    """Hash of the exact source content, used to detect a changed/stale source.

    Not normalized: this is the *bytes* the extraction ran against, so a worker
    can refuse to finalize when the source has been rectified since it was
    queued. A rectification therefore always changes this hash.
    """

    text = "" if content is None else content
    return hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()


def job_idempotency_key(
    scope: ClaimScope,
    *,
    source_memory_id: str,
    source_content_hash_value: str,
    purpose: str,
    eligibility_policy_generation: int,
    schema_generation: int,
) -> str:
    """Scope-bound idempotency key for an extraction job.

    Binds tenant/user/workspace/domain/agent, the source identity and its content
    hash, the purpose and both policy generations. Enqueuing the same source
    twice under the same generations is a no-op; a rectified source (new content
    hash) or a bumped generation is legitimately new work. The DB uniqueness
    constraint is ``(tenant_id, idempotency_key)`` so a collision is always
    within one tenant and never a cross-scope covert channel.
    """

    return _digest(
        {
            "scope": scope.identity_tuple(),
            "source_memory_id": source_memory_id,
            "source_content_hash": source_content_hash_value,
            "purpose": purpose,
            "eligibility_policy_generation": eligibility_policy_generation,
            "schema_generation": schema_generation,
        }
    )


def assertion_fingerprint(
    scope: ClaimScope,
    *,
    source_memory_id: str,
    source_generation: int,
    subject: str,
    predicate: str,
    object_type: str,
    object_value: Any,
    polarity: str,
    qualifiers: dict[str, Any] | None = None,
    unit: str | None = None,
    locale: str | None = None,
) -> str:
    """Content-derived assertion identity within one source generation.

    Two assertions with the same normalized subject/predicate/typed object,
    polarity, qualifiers, unit and locale, from the same source generation and
    scope, are the *same* assertion however the Engine ordered or reworded them.
    Splitting the source into different spans that yield the same proposition
    still collapses to one identity; a corrected value yields a new one.
    """

    return _digest(
        {
            "scope": scope.identity_tuple(),
            "source_memory_id": source_memory_id,
            "source_generation": source_generation,
            "subject": _norm_text(subject),
            "predicate": _norm_text(predicate),
            "object_type": _norm_text(object_type),
            "object_value": _norm_text(json.dumps(object_value, sort_keys=True, default=str)),
            "polarity": _norm_text(polarity),
            "qualifiers": _norm_qualifiers(qualifiers),
            "unit": _norm_text(unit),
            "locale": _norm_text(locale),
        }
    )


def slot_fingerprint(
    scope: ClaimScope,
    *,
    subject: str,
    predicate: str,
    qualifiers: dict[str, Any] | None = None,
) -> str:
    """The conflict "slot": subject + predicate + qualifiers, scope-bound.

    Two assertions with the same slot but a different value or polarity are
    candidates to contradict one another (a single-valued-slot assumption —
    "the user's office is X" has one answer). It deliberately omits value and
    polarity so "office = Berlin" and "office = Munich" share a slot and compete,
    while a different predicate or qualifier set is a different slot that
    coexists. Set-valued predicates that should never conflict are out of scope
    for this first policy generation and would opt out through an allowlist.
    """

    return _digest(
        {
            "scope": scope.identity_tuple(),
            "kind": "slot",
            "subject": _norm_text(subject),
            "predicate": _norm_text(predicate),
            "qualifiers": _norm_qualifiers(qualifiers),
        }
    )


def fact_fingerprint(
    scope: ClaimScope,
    *,
    subject: str,
    predicate: str,
    object_type: str,
    object_value: Any,
    polarity: str,
    qualifiers: dict[str, Any] | None = None,
) -> str:
    """Content-derived semantic-fact identity (scope-bound, generation-free).

    A fact groups equivalent assertions across sources and generations without
    merging their provenance. It deliberately omits source identity, unit and
    locale from the key so the same proposition observed twice maps to one fact;
    independence of evidence is tracked by :class:`MemoryClaimDerivation`'s
    correlation group, never by counting fact rows.
    """

    return _digest(
        {
            "scope": scope.identity_tuple(),
            "subject": _norm_text(subject),
            "predicate": _norm_text(predicate),
            "object_type": _norm_text(object_type),
            "object_value": _norm_text(json.dumps(object_value, sort_keys=True, default=str)),
            "polarity": _norm_text(polarity),
            "qualifiers": _norm_qualifiers(qualifiers),
        }
    )
