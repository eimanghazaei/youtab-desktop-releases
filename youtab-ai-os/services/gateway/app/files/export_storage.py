"""Owned export creation through the existing ToolExecutor and upload store.

Only parent-verified report bytes are accepted. A model never chooses a path,
supplies bytes, grants an ACL or constructs this handler's authority closure.
The fixed-operation child is a bounded file runner, not an Agent runtime.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import multiprocessing
import os
import re
import time
from contextlib import suppress
from datetime import UTC, datetime
from uuid import uuid4

EXPORT_TOOL = "simorgh.export_file"
MAX_BYTES = 2 * 1024 * 1024


class ExportStorageError(ValueError):
    pass


def _write_owned(root, tenant, owner, filename, data):
    """Dirfd/O_NOFOLLOW capability confinement, exclusive create and readback.

    No client paths, shell, interpreter, URL or untrusted executable. Refuse
    platforms lacking the required filesystem primitives; no weaker fallback.
    """
    if (not os.path.isabs(root) or not re.fullmatch(r"[0-9a-f]{32}_report\.(csv|json|xlsx|pdf)", filename)
        or not 0 < len(data) <= MAX_BYTES or os.open not in os.supports_dir_fd
        or not hasattr(os, "O_NOFOLLOW")):
        raise ExportStorageError("export_storage_contract_invalid")
    os.makedirs(root, exist_ok=True)  # Server-owned existing UPLOAD_ROOT only.
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    components = (hashlib.sha256(tenant.encode()).hexdigest(),
                  hashlib.sha256(owner.encode()).hexdigest(), "ask")
    try:
        for component in components:
            with suppress(FileExistsError):
                os.mkdir(component, 0o700, dir_fd=directory)
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=directory)
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise ExportStorageError("export_storage_short_write")
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(fd, "rb") as handle:
            actual = handle.read(MAX_BYTES + 1)
        if actual != data:
            raise ExportStorageError("export_storage_readback_mismatch")
        return {"sha256": hashlib.sha256(actual).hexdigest(), "size_bytes": len(actual)}
    finally:
        os.close(directory)


def _worker(sender, args):
    try:
        sender.send({"result": _write_owned(*args)})
    except Exception:
        sender.send({"error": "export_storage_write_refused_or_unknown"})
    finally:
        sender.close()


def _run_write(root, tenant, owner, filename, data, timeout_s=10.0):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, (root, tenant, owner, filename, data)))
    deadline = time.monotonic() + timeout_s
    try:
        process.start()
        sender.close()
        if not receiver.poll(max(0, deadline - time.monotonic())):
            raise ExportStorageError("export_storage_deadline_state_unknown")
        answer = receiver.recv()
        if "result" not in answer:
            raise ExportStorageError(answer.get("error", "export_storage_state_unknown"))
        return answer["result"]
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
                raise ExportStorageError("export_storage_stop_not_confirmed")


async def store_verified_exports(report, *, proof, archive, user, registry, executor, session_factory):
    from app.agents.tools.models import (
        RetryClass,
        SandboxProfile,
        ToolCall,
        ToolCapability,
        ToolDescriptor,
    )
    from app.brain.journal import _verify_business_archive_authority
    from app.cognitive.agents.models import ToolACL, ToolCategory, ToolRiskClass
    from app.cognitive.protocols.tenant_scope import TenantScope
    from app.db.file_models import FileRecord
    from app.files.routes import UPLOAD_ROOT
    from app.memory.models import MemoryAudit
    from app.office.authorization import resolve_business_export_scope
    from app.security.effect_kill_switch import require_effect_execution_enabled

    if (not user.get("session_id") or user.get("customer_key_id") or user.get("managed_read")
        or proof.tenant_id != user["tenant_id"] or proof.user_id != user["user_id"]
        or report is None or report.get("status") != "ready"):
        raise ExportStorageError("export_storage_authority_required")
    formats = tuple(k for k in ("csv", "json", "xlsx", "pdf")
                    if report["exports"].get(k, {}).get("status") is not None)
    if not formats or any(report["exports"][fmt].get("status") != "ready" for fmt in formats):
        raise ExportStorageError("export_storage_format_not_ready")

    async def handler(ctx):
        deadline = time.monotonic() + ctx.deadline_s
        if set(ctx.arguments) != {"format"} or ctx.arguments["format"] not in formats:
            raise ExportStorageError("export_storage_arguments_invalid")
        if (ctx.scope.tenant_id != proof.tenant_id or ctx.scope.user_id != proof.user_id
            or ctx.scope.session_id != proof.account_session_id):
            raise ExportStorageError("export_storage_scope_mismatch")
        fmt = ctx.arguments["format"]
        entry = report["exports"][fmt]
        if fmt in {"csv", "json"} and entry.get("encoding") == "utf-8":
            data = entry["content"].encode("utf-8")
        elif fmt in {"xlsx", "pdf"} and entry.get("encoding") == "base64":
            data = base64.b64decode(entry["content"], validate=True)
        else:
            raise ExportStorageError("export_storage_encoding_invalid")
        if not 0 < len(data) <= MAX_BYTES or len(data) != entry["size_bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ExportStorageError("export_storage_payload_mismatch")
        file_id = uuid4().hex
        filename = f"{file_id}_report.{fmt}"
        with session_factory() as db:
            # Lock/recheck the original source, active session, current Office
            # membership/entitlement, exact archive/proof and kill switch. Keep
            # these rows stable until file metadata and its audit commit.
            _verify_business_archive_authority(db, archive, proof, archived=True)
            write_scope = resolve_business_export_scope(
                db, principal_user_id=proof.user_id, workspace_locator=proof.workspace_id,
            )
            if write_scope.tenant_id != proof.tenant_id:
                raise ExportStorageError("export_storage_workspace_mismatch")
            require_effect_execution_enabled(db)
            remaining = min(10.0, deadline - time.monotonic())
            if remaining <= 0 or asyncio.current_task().cancelling():
                raise ExportStorageError("export_storage_deadline_before_dispatch")
            work = asyncio.create_task(asyncio.to_thread(
                _run_write, UPLOAD_ROOT, proof.tenant_id, proof.user_id, filename, data, remaining,
            ))
            try:
                result = await asyncio.shield(work)
            except asyncio.CancelledError:
                # Do not release current-authority DB locks while the bounded
                # child could still write. Its runner confirms process stop.
                try:
                    await work
                finally:
                    raise
            folder = os.path.join(UPLOAD_ROOT, hashlib.sha256(proof.tenant_id.encode()).hexdigest(),
                                  hashlib.sha256(proof.user_id.encode()).hexdigest(), "ask")
            db.add(FileRecord(
                id=file_id, org_id=proof.tenant_id, user_id=proof.user_id, workspace_mode="ask",
                filename=f"simorgh-report.{fmt}", content_type=entry["media_type"],
                storage_path=os.path.join(folder, filename), size_bytes=result["size_bytes"],
                processed=False, approved_for_rag=False, created_at=datetime.now(UTC),
            ))
            db.add(MemoryAudit(
                tenant_id=proof.tenant_id, actor=proof.user_id, action="simorgh.file_export",
                target_kind="file", target_id=file_id,
                details={"brain_run_id": proof.brain_run_id, "workspace_id": proof.workspace_id,
                         "response_sha256": proof.response_sha256, "format": fmt, **result},
            ))
            try:
                db.commit()
            except Exception:
                raise ExportStorageError("export_storage_commit_state_unknown") from None
        return {"file_id": file_id, "download_url": f"/v1/files/{file_id}",
                "storage_status": "stored", "verification": "owned_file_byte_readback", **result}

    registry.register(ToolDescriptor(
        tool_name=EXPORT_TOOL, capability=ToolCapability(name=EXPORT_TOOL), category=ToolCategory.FILE_OP,
        risk_class=ToolRiskClass.MEDIUM,
        sandbox=SandboxProfile(name="gateway_owned_upload_storage", required=True,
                               filesystem_scope="owned_upload_storage", network_isolated=True),
        timeout_s=15, idempotent=False, accepts_idempotency_key=False,
        default_retry_on_error=RetryClass.TERMINAL,
        description="Store only the current verified report in the authenticated owner's upload storage.",
    ), handler)
    for fmt in formats:
        outcome = await executor.execute(
            ToolCall(tool_name=EXPORT_TOOL, arguments={"format": fmt}, request_id=proof.brain_run_id),
            scope=TenantScope(tenant_id=proof.tenant_id, user_id=proof.user_id,
                              session_id=proof.account_session_id, workspace=archive.scope.workspace),
            acl=ToolACL(allowed_tools=(EXPORT_TOOL,), network_egress_allowed=False),
        )
        with session_factory() as db:
            db.add(MemoryAudit(
                tenant_id=proof.tenant_id, actor=proof.user_id, action="simorgh.file_export_outcome",
                target_kind="brain_run", target_id=proof.brain_run_id,
                details={"format": fmt, **outcome.provenance.model_dump(mode="json")},
            ))
            db.commit()
        if not outcome.executed or outcome.result is None:
            raise ExportStorageError("export_storage_not_proven")
        report["exports"][fmt].update(outcome.result)
