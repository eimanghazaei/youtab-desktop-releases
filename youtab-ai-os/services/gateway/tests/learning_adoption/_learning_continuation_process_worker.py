"""Separate-process crash/restart harness for durable Learning continuation."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

from app.agents.goal_queue import GoalContinuationWorker
from app.db.database import SessionLocal
from app.learning_authority.continuation import (
    load_learning_continuation,
    resume_queued_learning,
)


async def main() -> None:
    mode, handshake_text, continuation_id, tenant_id, user_id = sys.argv[1:6]
    handshake = Path(handshake_text)
    durable = load_learning_continuation(
        continuation_id=continuation_id,
        tenant_id=tenant_id,
        user_id=user_id,
        session_factory=SessionLocal,
    )

    def crash_after_persist(iteration: int, digest: str) -> None:
        handshake.write_text(f"{iteration}\n{digest}\n", encoding="utf-8")
        os.kill(os.getpid(), signal.SIGKILL)
        raise AssertionError("SIGKILL returned")

    async def handle(envelope):
        return await resume_queued_learning(
            envelope,
            session_factory=SessionLocal,
            after_step_persisted=crash_after_persist if mode == "crash" else None,
        )

    worker = GoalContinuationWorker(
        handle,
        worker_id=f"learning-process:{mode}:{os.getpid()}",
        run_id=durable.run_id,
        session_factory=SessionLocal,
        poll_seconds=0.01,
    )
    if mode == "crash":
        handled = await worker.run_once()
        raise AssertionError(f"crash worker returned without SIGKILL: handled={handled}")
    if mode != "resume":
        raise AssertionError(f"unknown mode {mode}")
    for _ in range(20_000):
        durable = load_learning_continuation(
            continuation_id=continuation_id,
            tenant_id=tenant_id,
            user_id=user_id,
            session_factory=SessionLocal,
        )
        if not durable.snapshot.remaining_source_refs:
            handshake.write_text("resumed\n", encoding="utf-8")
            return
        if not await worker.run_once():
            await asyncio.sleep(0.01)
    raise AssertionError("replacement process did not drain Learning continuation")


if __name__ == "__main__":
    asyncio.run(main())
