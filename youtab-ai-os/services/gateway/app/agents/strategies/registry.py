"""Strategy registry — name → callable instance.

Kept tiny on purpose. Strategies register themselves on import (see
``app/agents/strategies/__init__.py``); the runtime does ``get_strategy``
once per run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.agents.strategies.base import Strategy


class UnknownStrategyError(KeyError):
    """Raised when an agent's ``reasoning_strategy`` is not registered."""


_REGISTRY: dict[str, type[Strategy]] = {}


def register_strategy(name: str, klass: type[Strategy]) -> None:
    if not name or not name.strip():
        raise ValueError("strategy name must be non-empty")
    _REGISTRY[name] = klass


def get_strategy(name: str) -> Strategy:
    klass = _REGISTRY.get(name)
    if klass is None:
        raise UnknownStrategyError(
            f"reasoning_strategy={name!r} is not registered. "
            f"Available: {sorted(_REGISTRY.keys())}"
        )
    return klass()


def list_strategies() -> list[str]:
    return sorted(_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Backward-compatibility aliases (pre-#551 public names).
#
# The canonical names carry the ``Error`` suffix (ruff N818 / PEP 8). The
# historical names below are retained INDEFINITELY as aliases bound to the
# exact same class object: ``Old is NewError`` is True, so old imports keep
# resolving and ``except Old`` catches an instance raised as ``NewError`` and
# vice versa. Do not remove these aliases.
# ---------------------------------------------------------------------------
UnknownStrategy = UnknownStrategyError
