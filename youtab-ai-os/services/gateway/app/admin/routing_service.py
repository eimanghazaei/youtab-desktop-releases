"""Owner console operations on the routing order.

The Owner's third question — *which request goes to which model* — is the ladder
order, and until now it was a tuple literal in ``capability_routing``. This is
the read and the write for it.

Thin on purpose. :class:`~app.youtab_chat.routing_policy.RoutingPolicy` already
owns every rule about what a legal ladder is (no repeats, the document tier
stays off it, no blank names), and it enforces them at construction, so this
module adds exactly two things the contract cannot supply: knowledge of which
tiers actually exist, and a preview.

Why "which tiers exist" is checked here and not in the contract
---------------------------------------------------------------
A ladder naming a tier no engine publishes is syntactically fine and
operationally dead — the rung is skipped at every request and the Owner sees
traffic quietly landing one rung lower with nothing saying why. But the set of
real tiers comes from the Engine Registry, and the routing policy must not
depend on the registry: the policy is read on the request path, and a policy
that could fail to load because the registry was mid-write would take chat down
to protect a typo. So the contract stays pure and the console does the
cross-check, which is the only place a human is present to read the answer.
"""

from __future__ import annotations

import logging
from typing import Any

from app.engine_registry import get_engine_registry
from app.engine_registry import registry as registry_mod
from app.youtab_chat.routing_policy import (
    RoutingPolicy,
    RoutingPolicyError,
    load_policy,
    save_policy,
)
from pydantic import ValidationError

log = logging.getLogger(__name__)


class RoutingAdminError(RuntimeError):
    """A proposed routing policy was refused. Branded names only."""


def _known_tiers() -> dict[str, dict[str, Any]]:
    """Every public name an engine currently publishes, with its capability.

    Read from the Registry rather than from a list, so a tier the Owner has just
    named appears here immediately and a tier whose engine was removed
    disappears — the same reason ``capability_routing`` derives its image-capable
    set by asking rather than by holding.
    """
    registry_mod.get_engine_registry.cache_clear()
    tiers: dict[str, dict[str, Any]] = {}
    for engine in get_engine_registry().snapshot.engines:
        projection = engine.legacy_projection
        alias = getattr(projection, "product_alias", None) if projection else None
        if not alias:
            continue
        modalities = [str(m) for m in (engine.capabilities.modalities or [])]
        entry = tiers.setdefault(
            alias,
            {"tier": alias, "engine_ids": [], "supports_image": False, "deployment_mode": ""},
        )
        entry["engine_ids"].append(engine.engine_id)
        entry["supports_image"] = entry["supports_image"] or any(
            m.endswith("image") for m in modalities
        )
        entry["deployment_mode"] = str(
            getattr(engine.deployment_mode, "value", engine.deployment_mode)
        )
    return tiers


def get_policy() -> dict[str, Any]:
    """The order in force, plus everything the console needs to edit it.

    ``position`` is the direct answer to the Owner's question: rung 1 answers
    first, rung 2 when rung 1 cannot serve, and so on.
    """
    policy = load_policy()
    known = _known_tiers()

    ladder = [
        {
            "position": index + 1,
            "tier": tier,
            # A rung nothing publishes is dead: skipped at every request, with
            # traffic landing one rung lower and nothing on screen saying why.
            "has_engine": tier in known,
            "supports_image": known.get(tier, {}).get("supports_image", False),
        }
        for index, tier in enumerate(policy.text_ladder)
    ]

    def special(tier: str) -> dict[str, Any]:
        """An image or document assignment, with the same liveness flag.

        The special tiers get the identical treatment to a ladder rung because
        they fail the identical way: an assignment nothing publishes is skipped
        silently, and the Owner is left comparing what they set against what
        actually happened.
        """
        entry = known.get(tier)
        return {
            "tier": tier,
            "has_engine": entry is not None,
            "supports_image": bool(entry and entry["supports_image"]),
        }

    return {
        "policy_version": policy.policy_version,
        "revision": policy.revision,
        "text_ladder": ladder,
        "image_tier": special(policy.image_tier),
        "heavy_image_tier": special(policy.heavy_image_tier),
        "document_tier": special(policy.document_tier),
        # Everything that could legally be placed on a rung, so the console can
        # render a picker rather than a free-text field.
        "available_tiers": sorted(known.values(), key=lambda item: item["tier"]),
        "defaults": {
            "text_ladder": list(RoutingPolicy().text_ladder),
            "image_tier": RoutingPolicy().image_tier,
            "heavy_image_tier": RoutingPolicy().heavy_image_tier,
            "document_tier": RoutingPolicy().document_tier,
        },
    }


def set_policy(
    *,
    text_ladder: list[str],
    image_tier: str,
    heavy_image_tier: str,
    document_tier: str,
    actor: str,
    apply: bool = False,
) -> dict[str, Any]:
    """Reorder the ladder, or reassign the image and document tiers.

    Refuses a ladder naming a tier no engine publishes. That refusal is not
    pedantry: the rung would be skipped at every request, so the Owner would see
    traffic arriving one rung lower than they set it and have nothing to look at
    that explained the difference. Better to say so at the click.
    """
    try:
        proposed = RoutingPolicy(
            text_ladder=tuple(text_ladder),
            image_tier=image_tier,
            heavy_image_tier=heavy_image_tier,
            document_tier=document_tier,
        )
    except ValidationError as error:
        # Pydantic wraps a validator's ValueError in a multi-line blob with a
        # docs URL, and that blob is what the panel would display. The
        # validator's own sentence — the one naming what to fix — is extracted.
        reasons = [
            str(item.get("msg", "")).removeprefix("Value error, ") for item in error.errors()
        ]
        raise RoutingAdminError("; ".join(r for r in reasons if r) or str(error)) from None
    except (RoutingPolicyError, ValueError) as error:
        raise RoutingAdminError(str(error)) from None

    known = _known_tiers()
    unknown = [tier for tier in proposed.text_ladder if tier not in known]
    if unknown:
        raise RoutingAdminError(
            f"no engine publishes {', '.join(repr(t) for t in unknown)}. "
            "Name an engine with that public name first, or the rung is skipped "
            "at every request."
        )

    # The image tiers are checked for SIGHT, not merely for existence. A blind
    # engine on the image rung is the original production failure: every layer
    # reports success and the model answers as though nothing was attached.
    for label, tier in (("image_tier", image_tier), ("heavy_image_tier", heavy_image_tier)):
        entry = known.get(tier)
        if entry is None:
            raise RoutingAdminError(f"no engine publishes {tier!r}, so it cannot be the {label}")
        if not entry["supports_image"]:
            raise RoutingAdminError(
                f"{tier!r} has no engine that declares the image modality. "
                "Sight is a fact about the engine and cannot be granted by policy — "
                "a picture sent there is answered as if nothing were attached."
            )

    if document_tier not in known:
        raise RoutingAdminError(f"no engine publishes {document_tier!r}")

    before = load_policy()
    if not apply:
        return {
            "applied": False,
            "current": list(before.text_ladder),
            "proposed": list(proposed.text_ladder),
            "policy_version": before.policy_version,
        }

    written = save_policy(proposed)
    log.warning(
        "routing_admin outcome=policy_updated ladder=%s image=%s document=%s "
        "version=%s actor=%s",
        "->".join(written.text_ladder),
        written.image_tier,
        written.document_tier,
        written.policy_version,
        actor,
    )
    return {
        "applied": True,
        "current": list(written.text_ladder),
        "proposed": list(written.text_ladder),
        "policy_version": written.policy_version,
        "revision": written.revision,
    }


__all__ = ["RoutingAdminError", "get_policy", "set_policy"]
