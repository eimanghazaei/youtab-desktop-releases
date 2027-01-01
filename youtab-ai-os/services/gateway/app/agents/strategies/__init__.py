"""Reasoning strategies for the agent runtime.

A *strategy* is the algorithm an agent uses to take a task plus a recall
of relevant memories and produce a response. The runtime owns the
substrate (registry, memory bus, budget tracker, replay log); strategies
plug in via a small Protocol and use the substrate without owning it.

Adding a strategy
-----------------
Create ``app/agents/strategies/<name>.py`` with a class implementing
:class:`Strategy`. Register it in :data:`STRATEGIES` below. The agent
``reasoning_strategy`` field on ``agent_definitions`` becomes the key.

Today's strategies (Phase 2.2)
------------------------------
- ``echo``           — no LLM; surfaces the recalled context. Smoke baseline.
- ``react``          — Reason→Act loop with memory.recall as the only tool.
- ``plan_and_solve`` — decompose the task into steps, then execute the steps.

Phase 2.2b adds Reflexion (uses past replay logs to self-critique) and
Tree-of-Thought (branching exploration with backtracking).
"""

from __future__ import annotations

from app.agents.strategies.base import (
    Strategy,
    StrategyContext,
    StrategyResult,
    StrategyTraceEntry,
)
from app.agents.strategies.echo import EchoStrategy
from app.agents.strategies.plan_and_solve import PlanAndSolveStrategy
from app.agents.strategies.react import ReActStrategy
from app.agents.strategies.registry import (
    UnknownStrategy,
    UnknownStrategyError,
    get_strategy,
    list_strategies,
    register_strategy,
)

# Pre-register the built-in strategies on import.
register_strategy("echo", EchoStrategy)
register_strategy("react", ReActStrategy)
register_strategy("plan_and_solve", PlanAndSolveStrategy)


__all__ = [
    "EchoStrategy",
    "PlanAndSolveStrategy",
    "ReActStrategy",
    "Strategy",
    "StrategyContext",
    "StrategyResult",
    "StrategyTraceEntry",
    "UnknownStrategyError",
    "UnknownStrategy",
    "get_strategy",
    "list_strategies",
    "register_strategy",
]
