"""Non-HTTP process entry point for governed Memory projection."""

from __future__ import annotations

import os
import signal
import threading
from pathlib import Path

from app.memory.limits import MAX_MEMORY_OUTBOX_PROVIDER_SECONDS
from app.memory.outbox_worker import build_memory_outbox_worker

# Containers own a private runtime directory. Preserve the existing
# deployment health-check location for installations without that override.
_READY_FILE = Path(os.environ.get("MEMORY_MAINTENANCE_READY_FILE", "/app/youtab-memory-worker-ready"))


def main() -> int:
    """Run the durable outbox worker until the service receives a stop signal."""

    stopped = threading.Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stopped.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    worker = build_memory_outbox_worker()
    worker.start()
    # Container health represents one completed durable drain cycle, not mere
    # process presence. The file is process-local and is removed whenever the
    # worker reports unresolved delivery state, so deployment cannot promote a
    # synthetic green worker.
    while not stopped.wait(0.25):
        snapshot = worker.snapshot()
        healthy = (
            snapshot.running
            and snapshot.cycles > 0
            and snapshot.unresolved_failures == 0
            and snapshot.last_error is None
        )
        if healthy:
            _READY_FILE.touch(exist_ok=True)
        else:
            _READY_FILE.unlink(missing_ok=True)
    _READY_FILE.unlink(missing_ok=True)
    if not worker.stop(timeout=MAX_MEMORY_OUTBOX_PROVIDER_SECONDS + 2):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
