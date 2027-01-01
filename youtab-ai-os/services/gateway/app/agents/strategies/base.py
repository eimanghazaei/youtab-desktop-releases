"""Strategy interface — the contract every reasoning strategy honours.

A strategy is a *pure consumer* of the substrate: it never opens a DB
connection, never reaches for env vars, and never returns without checking
the budget tracker. Anything it would mutate (memory, replay log, run
state) goes through the references on ``StrategyContext``.

Why a Protocol and not an ABC? Strategies are stateless functions in
practice; the class form is a convenience for grouping helpers. A
Protocol lets a stand-alone module register a callable-with-an-attribute
without inheriting anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from app.agents.budgets import BudgetTracker
from app.brain.agent_run_ledger import ReplayLog
from app.i18n.instruction import language_instruction
from app.i18n.resolver import LanguageDecision
from app.memory.bus import MemoryBus
from app.memory.types import MemoryScope


@dataclass
class StrategyTraceEntry:
    """One high-level step in the strategy's trace.

    Surfaced in the response to the API caller (mid-run progress for the
    web console; ``trace`` array on the final response). Distinct from the
    replay log, which is the lower-level forensic record.
    """

    kind: str  # 'thought' | 'action' | 'observation' | 'plan' | 'step' | 'answer'
    content: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyContext:
    """The substrate handle a strategy receives.

    Strategies mutate ``replay`` and ``tracker`` in-place; everything else
    on the context is read-only.
    """

    agent: dict[str, Any]
    scope: MemoryScope
    task: str
    bus: MemoryBus
    tracker: BudgetTracker
    replay: ReplayLog
    seed: int
    recalled: list[dict[str, Any]]  # serialised memory hits already pulled by the runtime
    # The language this run must answer in, already resolved by the runtime from
    # the caller's preference and the task text. Optional so a strategy
    # constructed in a test without one still runs; ``language_preamble``
    # degrades to an empty string rather than guessing.
    language: LanguageDecision | None = None
    # The engine the Brain selected for this run (ADR-0044). The runtime resolves
    # it once, records it as the Brain's ``BrainDecision``, and hands it here so
    # the strategy reasons through the engine the Brain admitted rather than
    # resolving its own. Optional so a strategy constructed in a test — or a
    # run whose engine is unresolved — falls back to ``get_provider`` and keeps
    # working; ``provider`` is any adapter exposing ``async chat(message)``.
    provider: Any = None

    def language_preamble(self) -> str:
        """Return the language instruction to prefix onto a system prompt.

        Empty when no language was resolved, and always newline-terminated when
        not, so a caller can splice it in unconditionally without producing a
        stray blank line in the prompt.
        """

        if self.language is None:
            return ""
        return f"{language_instruction(self.language)}\n\n"


@dataclass
class StrategyResult:
    response: str
    trace: list[StrategyTraceEntry]


class Strategy(Protocol):
    """The contract. Implementations are async to keep the door open for
    streaming + cancellation in Phase 2.3."""

    name: str

    async def run(self, ctx: StrategyContext) -> StrategyResult: ...
