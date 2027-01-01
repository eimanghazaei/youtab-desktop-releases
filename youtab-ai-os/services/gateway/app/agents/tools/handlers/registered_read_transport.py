"""Socket-pinned, bounded HTTPS reader for a registered business source."""

from __future__ import annotations

import asyncio
import multiprocessing
import re
import time
from collections.abc import Awaitable, Callable

from app.cognitive.agents.tool_registry import ReadSourceBinding
from app.security.registered_read_worker import ReadTransportRefused, _worker


def request_registered_read(
    source: ReadSourceBinding, path: str, *,
    allowed_private_ips: frozenset[str] = frozenset(),
    ca_file: str | None = None,
    timeout_s: float = 15.0,
    max_response_bytes: int = 1_048_576,
) -> dict:
    """Use a child process so stalled DNS/TLS cannot outlive the deadline."""
    if not 0 < timeout_s <= 30 or not 0 < max_response_bytes <= 1_048_576:
        raise ReadTransportRefused("source_transport_policy_invalid")
    if not any(
        re.fullmatch(re.escape(operation.path_template).replace(re.escape("{entity_id}"), r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}"), path)
        for operation in source.operations.values()
    ):
        raise ReadTransportRefused("source_path_not_registered")
    deadline = time.monotonic() + timeout_s
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker,
        args=(sender, (source.origin, path, source.credential_env,
                       frozenset() if source.public_reference else allowed_private_ips,
                       None if source.public_reference else ca_file, max_response_bytes, deadline,
                       source.public_reference)),
        daemon=True,
    )
    try:
        process.start()
        sender.close()
        if not receiver.poll(max(0, deadline - time.monotonic())):
            raise ReadTransportRefused("source_deadline_expired")
        kind, result = receiver.recv()
        if kind != "ok":
            raise ReadTransportRefused(result)
        return result
    except (EOFError, OSError):
        raise ReadTransportRefused("source_transport_failed") from None
    finally:
        receiver.close()
        sender.close()
        if process.pid is not None:
            process.join(timeout=0.1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
            if process.is_alive():
                raise ReadTransportRefused("source_stop_not_confirmed")


def registered_https_reader(
    *, allowed_private_ips: frozenset[str] = frozenset(),
    ca_file: str | None = None, timeout_s: float = 15.0,
) -> Callable[[ReadSourceBinding, str, str], Awaitable[dict]]:
    """Server-owned reader port for the existing registered handler."""
    async def read(source: ReadSourceBinding, path: str, _credential: str) -> dict:
        return await asyncio.to_thread(
            request_registered_read, source, path,
            allowed_private_ips=allowed_private_ips, ca_file=ca_file,
            timeout_s=timeout_s,
        )
    return read
