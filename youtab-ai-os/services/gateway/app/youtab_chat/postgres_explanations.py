"""Shared PostgreSQL delivery for the existing verified calculation queue.

A lease is retryable until dispatch is committed. After that boundary, a
process death has an ambiguous external effect. Never re-send that run.
"""
import asyncio
import hashlib
import logging
import math
from dataclasses import asdict
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import delete, func, select

from app.brain.ledger_hashchain import verify_hash_chain_rows
from app.db.brain_models import BrainRun, BrainTraceEventRow
from app.db.database import SessionLocal
from app.db.explanation_models import ExplanationJob as Job
from app.db.usage_ledger_models import UsageReservation
from app.inference.compat_wire import usage_chunk
from app.usage.contracts import ProviderUsage, UsageSource, UsageRefused, UsageRefusalCode
from app.usage.reservation import settle
from .explanation_queue import ExplanationQueue, _ACTIVE, _Job, _RETENTION_SECONDS, _RETRY_SECONDS
from .verified_calculation_explanation import LOCAL_PLAN_TIMEOUT, explain_projection, verified_projection

log = logging.getLogger(__name__)
_LIVE = ("queued", "leased", "dispatching")
_LEASE = timedelta(seconds=5)
_DISPATCH = timedelta(seconds=LOCAL_PLAN_TIMEOUT + 15)
_LOCK = 137204911  # serializes short admission and slot accounting transactions only


def _check_brain(db, row):
    run = db.get(BrainRun, row.run_id)
    owner = row.binding["owner"]
    thread = owner[3] if row.binding["chat"] else None
    if (run is None or run.outcome != "completed" or not run.finished_at
            or run.surface != ("chat" if thread else "inference")
            or (run.tenant_id, run.user_id, run.session_id, run.thread_id)
            != (row.tenant_id, row.user_id, owner[3], thread)
            or owner[:3] != [row.tenant_id, row.user_id, row.workspace_id]):
        raise ValueError("unbound run")
    events = list(db.scalars(select(BrainTraceEventRow).where(
        BrainTraceEventRow.brain_run_id == row.run_id).order_by(BrainTraceEventRow.step_index)))
    if (not events or events[-1].step != "run_closed"
            or not verify_hash_chain_rows(row.run_id, events).intact):
        raise ValueError("invalid run journal")
    proof = events[-1].detail.get("task_proof") or {}
    digest = hashlib.sha256(row.delivery["result"].encode()).hexdigest()
    if (proof.get("status") != "verified" or proof.get("mode") != "code_only"
            or proof.get("workspace_id") != row.workspace_id or proof.get("response_sha256") != digest
            or proof.get("verifier") != row.projection["verifier"]
            or [e.detail.get("response_sha256") for e in events if e.step == "code_verified"] != [digest]):
        raise ValueError("invalid result binding")


def _scope(scope):
    return [scope.membership_id, scope.membership_generation, scope.authorization_version,
            scope.workspace_epoch, sorted(c.value for c in scope.capabilities)]


def _admit(row):
    from app.auth.dependencies import current_inference_principal, require_active_account_session
    from app.inference.routes import _admit_explainer, _explanation_owner
    from app.inference.simorgh import organization_session, workspace_for

    b = row.binding
    if not b["chat"]:
        fresh = current_inference_principal(
            user_id=row.user_id, tenant_id=row.tenant_id, session_id=b["owner"][3],
            workspace_id=row.workspace_id, organization_id=b["organization"],
        )
        if list(_explanation_owner(fresh, workspace_for(fresh))) != b["owner"]:
            raise PermissionError
        if organization_session(fresh) and b["selection"] != "local":
            raise PermissionError
        engine, identity, executor = _admit_explainer(row.tenant_id, b["selection"])
        return engine.engine_id, identity, executor

    from .endpoint import (assert_youtab_chat_enabled, get_chat_memory_workspace,
                           get_executor_resolver, resolve_admitted_engine, engine_id_for_identity)
    from .repositories import ThreadRepository

    user = dict(user_id=row.user_id, tenant_id=row.tenant_id, session_id=b["session"])
    assert_youtab_chat_enabled(row.tenant_id)
    with SessionLocal() as db:
        require_active_account_session(db, user=user)
        ThreadRepository(db).get_owned_thread_or_404(
            tenant_id=row.tenant_id, owner_user_id=row.user_id, thread_id=b["owner"][3])
    scope = get_chat_memory_workspace(user)
    if scope is None or scope.workspace_id != row.workspace_id or _scope(scope) != b["scope"]:
        raise PermissionError
    identity = resolve_admitted_engine(prompt=None, has_image=False)
    if identity is None or not (engine_id := engine_id_for_identity(identity.provider, identity.variant)):
        raise PermissionError
    return engine_id, identity, get_executor_resolver()(identity)


def _finish(row, now, status, error=None):
    if row.status == "queued":
        row.wait_ms = max(0, round((now - row.created_at).total_seconds() * 1000))
    row.status, row.error_code = status, error
    row.lease_owner = row.lease_expires_at = None
    row.expires_at = now + timedelta(seconds=_RETENTION_SECONDS)
    row.projection = {}


def _sweep(db, now):
    db.execute(delete(Job).where(Job.status.not_in(_LIVE), Job.expires_at <= now))
    for row in db.scalars(select(Job).where(
            ((Job.status == "queued") & (Job.expires_at <= now)) |
            ((Job.status == "dispatching") & (Job.lease_expires_at <= now)) |
            ((Job.status == "leased") & (Job.lease_expires_at <= now) & (Job.expires_at <= now))
    ).with_for_update(skip_locked=True)):
        if row.status == "dispatching":
            if "pending" in row.projection:
                continue  # Recover the measured call outside the admission lock.
            _finish(row, now, "unavailable", "dispatch_uncertain")
        else:
            _finish(row, now, "capacity_exceeded", "queue_timeout")
    db.flush()


def _lock(db):
    db.scalar(select(func.pg_advisory_xact_lock(_LOCK)))
    return db.scalar(select(func.clock_timestamp()))


class PostgresExplanationQueue(ExplanationQueue):
    def __init__(self, factory=SessionLocal):
        super().__init__()
        self.factory = factory
        self.workers = []
        self.wake = asyncio.Event()
        self.active = {}

    def start(self):
        if not self.workers and not self._closed:
            self.workers = [asyncio.create_task(self._worker(), name="postgres-explanation")
                            for _ in range(_ACTIVE)]

    def _snapshot(self, row, now):
        result = dict(row.delivery)
        explanation, usage = result.pop("explanation", None), result.pop("usage", None)
        loop = asyncio.get_running_loop()
        job = _Job(row.run_id, tuple(row.binding["owner"]), loop.time(), loop.create_future(),
                   None, result, wait_ms=row.wait_ms, explanation=explanation, usage=usage)
        job.status = "pending" if row.status in ("leased", "dispatching") else row.status
        if row.status not in _LIVE:
            job.ready.set_result(None)
        if row.status == "queued":
            job.wait_ms = max(0, round((now-row.created_at).total_seconds()*1000))
        return job

    async def submit(self, run_id, owner, generate, recheck, *, receipt=None, durable=None):
        if self._closed or durable is None:
            raise ValueError("missing durable context")
        view, result, source, selection, organization, chat = durable()
        tenant, user, workspace, session = owner[:4]
        if (view.run_id != run_id or not session or not workspace or (chat and not chat[0])
                or result.task_proof.workspace_id != workspace or result.task_proof.session_id != session):
            raise ValueError("invalid scope")
        facts = verified_projection(view=view, result=result, source=source, tenant_id=tenant, user_id=user)
        binding = dict(owner=list(owner), selection=selection, organization=organization, chat=bool(chat))
        if chat:
            binding.update(session=chat[0], scope=_scope(chat[1]))
        delivery = {"result": facts.pop("result"), "verification": "verified",
                    "evidence_refs": list(view.evidence_refs)}
        with self.factory.begin() as db:
            row = Job(run_id=run_id, tenant_id=tenant, user_id=user, workspace_id=workspace,
                      binding=binding, projection=facts, result_reference=f"brain:{run_id}:run_closed",
                      status="queued", delivery=delivery, wait_ms=0)
            _check_brain(db, row)
            now = _lock(db)
            _sweep(db, now)
            count = db.scalar(select(func.count()).select_from(Job).where(Job.status.in_(_LIVE)))
            row.created_at, row.expires_at = now, now + timedelta(seconds=self.timeout)
            if count >= self.capacity + _ACTIVE:
                _finish(row, now, "capacity_exceeded", "queue_full")
            db.add(row)
            job = self._snapshot(row, now)
        self.wake.set()
        return job

    def owned(self, run_id, owner):
        with self.factory.begin() as db:
            row = db.scalar(select(Job).where(Job.run_id == run_id, Job.tenant_id == owner[0],
                                               Job.user_id == owner[1], Job.workspace_id == owner[2]))
            if not row or tuple(row.binding["owner"]) != owner:
                return None
            now = db.scalar(select(func.clock_timestamp()))
            if row.status not in _LIVE and row.expires_at <= now:
                return None
            return self._snapshot(row, now)

    def status(self, job):
        if job.status != "queued":
            return super().status(job)
        return dict(explanation_status="queued", queue_wait_ms=job.wait_ms,
                    estimated_wait_seconds=max(1, min(_RETRY_SECONDS, math.ceil(self.timeout-job.wait_ms/1000))))

    async def wait(self, job):
        while not job.ready.done():
            current = self.owned(job.run_id, job.owner)
            if current is None or current.ready.done():
                job.status = current.status if current else "unavailable"
                if current:
                    job.explanation, job.usage, job.wait_ms = current.explanation, current.usage, current.wait_ms
                job.ready.set_result(None)
                return
            await asyncio.sleep(.15)

    def cancel(self, job):
        with self.factory.begin() as db:
            row = db.get(Job, job.run_id, with_for_update=True)
            if row and tuple(row.binding["owner"]) == job.owner and row.status in _LIVE:
                if row.status == "dispatching":
                    row.error_code = "cancel_requested"
                else:
                    _finish(row, db.scalar(select(func.clock_timestamp())), "cancelled")
        if task := self.active.get(job.run_id):
            task.cancel()

    def claim(self):
        self._recover()
        with self.factory.begin() as db:
            now = _lock(db)
            _sweep(db, now)
            active = db.scalar(select(func.count()).select_from(Job).where(
                Job.status.in_(("dispatching", "leased")), Job.lease_expires_at > now))
            if active >= _ACTIVE:
                return None
            row = db.scalar(select(Job).where(
                (Job.status == "queued") | ((Job.status == "leased") & (Job.lease_expires_at <= now)),
                Job.expires_at > now,
            ).order_by(Job.created_at, Job.run_id).limit(1).with_for_update(skip_locked=True))
            if not row:
                return None
            row.status, row.lease_owner, row.lease_expires_at = "leased", uuid4().hex, now + _LEASE
            row.attempt_count += 1
            row.wait_ms = max(0, round((now-row.created_at).total_seconds()*1000))
            db.flush()
            db.expunge(row)
            return row

    def _fence(self, work):
        with self.factory.begin() as db:
            row = db.get(Job, work.run_id, with_for_update=True)
            now = db.scalar(select(func.clock_timestamp()))
            if (not row or row.status != "leased" or row.lease_owner != work.lease_owner
                    or min(row.expires_at, row.lease_expires_at) <= now):
                return False
            _check_brain(db, row)
            row.status, row.lease_expires_at = "dispatching", now + _DISPATCH
            return True

    def _save(self, work, status, error=None):
        with self.factory.begin() as db:
            self._finish_owned(db, work, status, error)

    def _checkpoint(self, work, text, usage, reservation_id, measured):
        # A private outbox within the existing row. Never expose this in _snapshot.
        with self.factory.begin() as db:
            row = db.get(Job, work.run_id, with_for_update=True)
            if (not row or row.status != "dispatching" or row.lease_owner != work.lease_owner
                    or "pending" in row.projection):
                raise ValueError("lost delivery lease")
            _check_brain(db, row)
            row.projection = dict(row.projection, pending=dict(
                reservation=reservation_id, measured=asdict(measured), text=text, usage=usage))
            row.lease_expires_at = db.scalar(select(func.clock_timestamp())) + _LEASE

        def publish(db):
            self._finish_owned(db, work, "completed" if text else "unavailable",
                               None if text else "no_explanation", text, usage, settled=True)
        return publish

    def _recover(self):
        # Same lock order as normal settlement. No provider dispatch on recovery.
        with self.factory.begin() as db:
            expired = (Job.status == "dispatching") & (Job.lease_expires_at <= func.clock_timestamp())
            item = db.execute(select(Job.run_id, Job.projection).where(
                expired, Job.projection["pending"].as_string().is_not(None)
            ).order_by(Job.lease_expires_at).limit(1)).first()
            if not item:
                return
            pending = item.projection["pending"]
            res = db.get(UsageReservation, pending["reservation"], with_for_update=True)
            row = db.scalar(select(Job).where(Job.run_id == item.run_id, expired).with_for_update())
            if not row or row.projection.get("pending") != pending:
                return
            if not res or (res.billing_account_id, res.tenant_id, res.principal_user_id,
                           res.idempotency_key) != (row.tenant_id, row.tenant_id, row.user_id,
                                                    "explanation_" + row.run_id):
                _finish(row, db.scalar(select(func.clock_timestamp())), "unavailable", "reservation_mismatch")
                return
            try:
                _check_brain(db, row)
                counts = dict(pending["measured"])
                counts["source"] = UsageSource(counts["source"])
                measured = ProviderUsage(**counts)
            except (KeyError, TypeError, ValueError):
                _finish(row, db.scalar(select(func.clock_timestamp())), "unavailable", "invalid_checkpoint")
                return
            try:
                with db.begin_nested():
                    outcome = settle(db, reservation_id=res.id, billing_account_id=row.tenant_id,
                                     engine_id=res.engine_id, usage=measured)
            except UsageRefused:
                _finish(row, db.scalar(select(func.clock_timestamp())), "unavailable", "settlement_refused")
                return
            if outcome.replayed:
                _finish(row, db.scalar(select(func.clock_timestamp())), "unavailable", "unexpected_replay")
                return
            text = pending["text"]
            self._finish_owned(db, row, "completed" if text else "unavailable",
                               None if text else "no_explanation", text, pending["usage"], settled=True)

    @staticmethod
    def _finish_owned(db, work, status, error, explanation=None, usage=None, *, settled=False):
        row = db.get(Job, work.run_id, with_for_update=True)
        if not row or row.lease_owner != work.lease_owner or row.status not in ("leased", "dispatching"):
            return
        if "pending" in row.projection and not settled:
            return  # A rollback must leave the checkpoint available to another worker.
        if row.error_code == "cancel_requested":
            status, error, explanation = "cancelled", None, None
        row.delivery = dict(row.delivery, explanation=explanation, usage=usage)
        _finish(row, db.scalar(select(func.clock_timestamp())), status, error)

    async def _process(self, row):
        try:
            from app.security.outbound_url import pin_local_inference_url
            from .executors.openai_compat import OpenAICompatExecutor

            admitted = await asyncio.to_thread(_admit, row)
            # Refuse a denied destination before reserving usage. The transport
            # still resolves and pins the destination again at dispatch.
            if isinstance(admitted[2], OpenAICompatExecutor):
                await asyncio.to_thread(pin_local_inference_url, admitted[2].base_url)
            if not self._fence(row):
                return

            def save_delivery(text, usage, reservation_id, measured):
                report = usage_chunk(usage, "simorgh", row.run_id) if usage is not None else None
                return self._checkpoint(row, text, report["usage"] if report else None,
                                        reservation_id, measured)

            text, _ = await explain_projection(
                dict(row.projection, result=row.delivery["result"]), row.tenant_id, row.user_id,
                lambda: admitted, run_id=row.run_id, save_delivery=save_delivery)
            # Never publish via a second transaction. If settlement succeeded,
            # the terminal row has already relinquished this lease.
            self._save(row, "unavailable", "settlement_unconfirmed" if text else "no_explanation")
        except UsageRefused as exc:
            capacity = exc.code == UsageRefusalCode.CONCURRENCY_LIMIT
            self._save(row, "capacity_exceeded" if capacity else "unavailable", "usage_refused")
        except asyncio.CancelledError:
            self._save(row, "cancelled", "interrupted")
            raise
        except Exception as exc:
            log.warning("explanation rejected kind=%s", type(exc).__name__)
            self._save(row, "unavailable", "dispatch_rejected")

    async def _worker(self):
        while not self._closed:
            try:
                self.wake.clear()
                row = await asyncio.to_thread(self.claim)
                if row is None:
                    try:
                        await asyncio.wait_for(self.wake.wait(), .75)
                    except TimeoutError:
                        pass
                    continue
                task = self.active[row.run_id] = asyncio.create_task(self._process(row))
                try:
                    while not task.done():
                        await asyncio.wait({task}, timeout=.25)
                        if not task.done():
                            with self.factory() as db:
                                if db.scalar(select(Job.error_code).where(Job.run_id == row.run_id)) == "cancel_requested":
                                    task.cancel()
                    if not task.cancelled():
                        task.result()
                finally:
                    self.active.pop(row.run_id, None)
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
            except Exception as exc:
                log.warning("explanation worker unavailable kind=%s", type(exc).__name__)
                await asyncio.sleep(1)

    async def close(self):
        self._closed = True
        # Drain in-flight governed calls on orderly shutdown. Never dequeue
        # the remaining backlog just to drain it. Abrupt loss uses the lease.
        self.wake.set()
        await asyncio.gather(*self.workers, return_exceptions=True)
