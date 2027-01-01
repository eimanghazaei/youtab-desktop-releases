"""Wire the usage governance (reserve/settle) into the legacy /v1/inference path.

One enforcement engine, no bypass. The inference endpoint predates the
governance: it had no logical-profile routing, so this module maps whatever is
about to run onto a logical profile, so the SAME reserve/settle seam that
governs chat also governs inference — a single source of truth for daily and
monthly limits.

What changed, and why the old mapping was wrong
----------------------------------------------
This module used to hold a literal table::

    _PROVIDER_ENGINE = {
        "ollama": "ollama.qwen3_5_9b",
        "youtab": "ollama.qwen3_5_9b",   # "in-process stub, exempt"
        "openai": "openai.gpt_4o",
    }

Two defects lived in those five lines.

First, it metered a name rather than an Engine. The ledger's engine id came from
this table while the executor came from an ``if`` chain in ``core.router``, so
the two could disagree — and did: ``AI_PROVIDER=youtab`` billed nothing against
``ollama.qwen3_5_9b`` while the in-process stub answered with canned text and no
Engine ran at all.

Second, ``"youtab"`` was written down as commercially exempt *because it was a
stub*. That is an accounting rule derived from a fake: the row existed to make
the fabrication meter cleanly.

Both are gone. ``get_provider`` now resolves an admitted Registry Engine (Owner
selection policy -> Registry identity -> activation journal -> model-gateway
executor) and reports which Engine it resolved, so the ledger records the Engine
that actually executes, by construction rather than by a table anybody has to
keep in sync.

An Engine that cannot be mapped to a logical profile still FAILS CLOSED: a turn
that cannot be metered is refused, because serving it un-metered is exactly the
bypass this module exists to stop. An unresolvable Engine is refused for the
stronger reason that there is nothing to serve it with.
"""

from __future__ import annotations

import logging
import os

from app.core.problems import raise_problem
from app.core.router import CognitivePurpose, ProviderConfigurationError, get_provider
from app.youtab_chat.usage_gate import (
    estimate_turn_usage,
    new_idempotency_key,
    profile_id_for_engine,
    reserve_turn,
    settle_turn,
    snapshot_to_provider_usage,
)

log = logging.getLogger(__name__)


def inference_provider_name() -> str:
    """The legacy ``AI_PROVIDER`` value, verbatim, with NO default.

    Diagnostic only — nothing routes on this any more. It exists so an operator
    can see what the environment actually says, which is the fact the old
    ``os.getenv("AI_PROVIDER", "youtab")`` destroyed: unset, empty and the
    literal string ``youtab`` were indistinguishable, and all three selected the
    stub. Unset and empty both return ``""`` here so neither can read as a
    working configuration.
    """
    return (os.getenv("AI_PROVIDER") or "").strip().lower()


def inference_binding_for_engine(engine_id: str) -> tuple[str, str] | None:
    """``(engine_id, profile_id)`` for an Engine, or ``None`` when unmappable.

    ``None`` means "cannot be metered": the caller must refuse the turn, never
    serve it un-governed. The engine id is passed IN rather than derived from a
    provider name, so the profile is looked up for the Engine that is about to
    run and cannot name a different one.
    """
    if not engine_id:
        return None
    profile_id = profile_id_for_engine(engine_id)
    if profile_id is None:
        log.error("usage_gate outcome=inference_engine_unmapped engine=%r", engine_id)
        return None
    return engine_id, profile_id


def estimate_text_tokens(text: str) -> int:
    """A coarse ~4 chars/token estimate for providers that report no counts.

    The inference adapters return a message string, not a token ledger, so the
    reserve (input) and settle (input + output) are estimated. The estimate is
    deliberately floor-bounded at 1 so an empty request still costs a unit and
    cannot be used as a zero-cost bypass.
    """
    return max(1, (len(text or "") + 3) // 4)


async def governed_chat(*, tenant_id: str, user_id: str, message: str, session_factory) -> dict:
    """Reserve, run the Engine, settle — the single governed legacy-chat path.

    Shared by ``/v1/inference/run`` and ``/v1/chat`` so neither surface can reach
    an Engine without a reservation. Raises :class:`UsageRefused` when a genuine
    ceiling locks the turn (429) or governance is unavailable (503).
    Refuses (503) when no Engine can be resolved, or when
    the resolved Engine cannot be mapped to a logical profile.

    Resolution happens FIRST, before the reservation. Reserving against an Engine
    that turns out to be unresolvable would leave a reservation for a turn that
    never ran.
    """
    try:
        provider = get_provider(CognitivePurpose.INFERENCE)
    except ProviderConfigurationError as error:
        # The explicit configuration error requirement: an unconfigured or
        # un-admitted deployment gets a 503 that says so. It does NOT get a
        # fluent HTTP 200 from an in-process stub, which is what this path
        # returned for every value of AI_PROVIDER except the literal "ollama".
        log.error(
            "usage_gate outcome=inference_engine_unresolved reason=%s",
            error.reason,
        )
        raise_problem(
            status=503,
            type_slug="inference/engine-unavailable",
            detail="No inference Engine is configured for this deployment.",
        )
        raise  # pragma: no cover - raise_problem is NoReturn

    engine_id = provider.engine_id
    binding = inference_binding_for_engine(engine_id)
    if binding is None:
        raise_problem(
            status=503,
            type_slug="inference/provider-unmapped",
            detail="This inference Engine cannot be metered.",
        )
    # ``raise_problem`` is ``NoReturn`` but mypy does not narrow the union here;
    # the assert makes the non-None guarantee explicit for the unpack below.
    assert binding is not None
    engine_id, profile_id = binding

    reservation = reserve_turn(
        session_factory,
        billing_account_id=tenant_id,
        principal_user_id=user_id,
        profile_id=profile_id,
        engine_id=engine_id,
        estimated_usage=estimate_turn_usage(estimate_text_tokens(message)),
        idempotency_key=new_idempotency_key(),
    )

    result = None
    try:
        result = await provider.chat(message)
    finally:
        output_text = result.get("message", "") if isinstance(result, dict) else ""
        settle_turn(
            session_factory,
            reservation_id=reservation.reservation_id,
            billing_account_id=tenant_id,
            engine_id=engine_id,
            usage=snapshot_to_provider_usage(
                prompt_tokens=estimate_text_tokens(message),
                completion_tokens=estimate_text_tokens(output_text),
                reasoning_tokens=0,
                cached_prompt_tokens=0,
                reported=False,
            ),
        )

    # A dict is what every adapter on this path returns; the fallback keeps the
    # response shape stable rather than inventing content for it.
    return result if isinstance(result, dict) else {"engine_id": engine_id, "message": ""}


__all__ = [
    "estimate_text_tokens",
    "estimate_turn_usage",
    "governed_chat",
    "inference_binding_for_engine",
    "inference_provider_name",
    "new_idempotency_key",
    "reserve_turn",
    "settle_turn",
    "snapshot_to_provider_usage",
]
