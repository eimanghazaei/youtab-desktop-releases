"""The worker half of the kill-and-resume proof. Run as a subprocess; killed.

Starts a real agent run through :func:`app.agents.runtime.run_agent_async`,
gets a few replay entries in, writes its run_id to a handshake file, and then
blocks forever so the parent can SIGKILL it at a known point.

It is killed from outside, with SIGKILL, rather than exiting on its own: a
process that chooses when to stop can be accused of having taken some graceful
path on the way out. This one gets no say. Nothing in Python runs after the
signal — no ``finally``, no ``atexit``, no ``__del__`` — so whatever is in
Postgres afterwards was put there while the run was still working.

Argv: ``<tenant_id> <agent_name> <handshake_path>``.
Not named ``test_*`` so pytest does not collect it.
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import sys


def main() -> None:
    tenant_id, agent_name, handshake_path = sys.argv[1], sys.argv[2], sys.argv[3]

    gateway_root = pathlib.Path(__file__).resolve().parents[2]
    if str(gateway_root) not in sys.path:
        sys.path.insert(0, str(gateway_root))

    from app.agents import runtime as runtime_module
    from app.agents.strategies.base import StrategyContext, StrategyResult
    from app.agents.strategies.registry import register_strategy

    from tests.agents.durable_run_harness import (
        PRE_KILL_ENTRIES,
        PROBE_STRATEGY,
        install_stub_memory_bus,
        register_probe_agent,
    )

    install_stub_memory_bus(runtime_module)
    register_probe_agent(tenant_id=tenant_id, agent_name=agent_name)

    handshake = pathlib.Path(handshake_path)

    class _BlocksUntilKilled:
        async def run(self, ctx: StrategyContext) -> StrategyResult:
            for i in range(PRE_KILL_ENTRIES):
                ctx.replay.append("note", {"event": "pre_kill", "i": i})
            # Announce readiness only after the entries are on disk, and only
            # via a rename — the parent must never observe a half-written
            # handshake and kill before the rows exist.
            tmp = handshake.with_suffix(".partial")
            tmp.write_text(f"{ctx.scope.run_id}\n{os.getpid()}\n", encoding="utf-8")
            tmp.replace(handshake)
            await asyncio.sleep(3600)
            raise AssertionError("worker was supposed to be killed while blocked")

    register_strategy(PROBE_STRATEGY, _BlocksUntilKilled)

    asyncio.run(
        runtime_module.run_agent_async(
            agent_name=agent_name,
            user_id="u-durability",
            task="prove that an interrupted run keeps its progress",
            tenant_id=tenant_id,
        )
    )


if __name__ == "__main__":
    main()
