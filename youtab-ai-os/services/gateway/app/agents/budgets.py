"""Budget enforcement with a hard kill-switch.

Every agent run carries three *snapshot* budgets (token, cost, wall-clock
latency) taken from the agent definition at run-start. The tracker lets
the runtime tick consumption as it happens; on any breach the tracker
raises ``BudgetExceededError`` which the runtime turns into a ``kill_switched``
status on the run row.

Why a snapshot? Because the agent definition can be edited mid-run if a
human raises the budget; we don't want a long-running task's allowance to
shrink under it. Snapshots are stored on ``AgentRun`` for audit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


class BudgetExceededError(RuntimeError):
    """Raised when a budget is breached. The runtime treats this as a hard
    kill-switch, not a recoverable error: agents are not permitted to retry
    past their own ceiling."""


@dataclass(slots=True)
class Budget:
    token_max: int
    cost_cents_max: float
    latency_ms_max: int


@dataclass(slots=True)
class BudgetTracker:
    budget: Budget
    tokens_used: int = 0
    cost_cents: float = 0.0
    started_at_monotonic: float = field(default_factory=time.monotonic)

    @property
    def latency_ms(self) -> int:
        return int((time.monotonic() - self.started_at_monotonic) * 1000)

    def add_tokens(self, n: int) -> None:
        if n < 0:
            raise ValueError("token count must be non-negative")
        self.tokens_used += n
        if self.tokens_used > self.budget.token_max:
            raise BudgetExceededError(
                f"token budget exceeded: used {self.tokens_used} of {self.budget.token_max}"
            )

    def add_cost_cents(self, c: float) -> None:
        if c < 0:
            raise ValueError("cost must be non-negative")
        self.cost_cents += c
        if self.cost_cents > self.budget.cost_cents_max:
            raise BudgetExceededError(
                f"cost budget exceeded: used {self.cost_cents:.2f}c of {self.budget.cost_cents_max}c"
            )

    def check_latency(self) -> None:
        if self.latency_ms > self.budget.latency_ms_max:
            raise BudgetExceededError(
                f"latency budget exceeded: {self.latency_ms}ms of {self.budget.latency_ms_max}ms"
            )

    def snapshot(self) -> dict[str, int | float]:
        """Return a JSON-friendly snapshot for ``AgentRun`` persistence."""
        return {
            "tokens_used": self.tokens_used,
            "cost_cents": round(self.cost_cents, 4),
            "latency_ms": self.latency_ms,
        }


# ---------------------------------------------------------------------------
# Backward-compatibility aliases (pre-#551 public names).
#
# The canonical names carry the ``Error`` suffix (ruff N818 / PEP 8). The
# historical names below are retained INDEFINITELY as aliases bound to the
# exact same class object: ``Old is NewError`` is True, so old imports keep
# resolving and ``except Old`` catches an instance raised as ``NewError`` and
# vice versa. Do not remove these aliases.
# ---------------------------------------------------------------------------
BudgetExceeded = BudgetExceededError
