"""Echo — the no-LLM baseline.

Surfaces the recalled memories in the response and writes a single trace
entry. Useful in three places:

1. End-to-end smoke tests that should not hit a model.
2. Agents that are supposed to be passive observers (logging, indexing).
3. The default fallback when no other strategy is configured.

Importantly, it touches every contract surface — replay log, trace,
budget tracker — so that a regression in the *substrate* (Phase 2.1)
shows up in the smoke run, not only when ReAct or Plan-and-Solve land.
"""

from __future__ import annotations

from app.agents.strategies.base import (
    StrategyContext,
    StrategyResult,
    StrategyTraceEntry,
)


class EchoStrategy:
    name = "echo"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        ctx.tracker.add_tokens(_approx_tokens(ctx.task))
        ctx.tracker.check_latency()

        response = (
            f"Agent '{ctx.agent['name']}' v{ctx.agent['version']} acknowledged the task "
            f"and recalled {len(ctx.recalled)} relevant memories."
        )
        ctx.tracker.add_tokens(_approx_tokens(response))

        ctx.replay.append(
            "note", {"event": "echo_strategy_completed", "n_recalled": len(ctx.recalled)}
        )
        trace = [
            StrategyTraceEntry(
                kind="answer", content=response, meta={"n_recalled": len(ctx.recalled)}
            )
        ]
        return StrategyResult(response=response, trace=trace)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)
