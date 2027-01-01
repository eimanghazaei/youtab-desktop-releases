"""Hardened agent runtime — Phase 2.2.

Phase 2.1 laid down the substrate (DB-backed registry, budget tracker,
replay log, run journal). Phase 2.2 builds the execution layer on top:

- Reasoning **strategies** are pluggable (echo, react, plan_and_solve;
  Reflexion + Tree-of-Thought arrive in 2.2b). The runtime's job is to
  prepare the substrate and dispatch.
- ``Idempotency-Key`` support so a retry of ``POST /v1/agents/run`` with
  the same key returns the original run instead of starting a new one.
- Errors emerging from this module fall through to the global RFC 7807
  exception handler in ``main.py``.

The lifecycle, end-to-end::

    resolve agent (DB)
      → capability check
      → idempotency lookup (return cached run on hit)
      → allocate run_id + RNG seed
      → persist AgentRun status='running'
      → init BudgetTracker (snapshot from definition)
      → init ReplayLog
      → MemoryBus.recall(query=task, kinds=agent.memory_recall_kinds, limit=…)
      → tracker.add_tokens / check_latency
      → MemoryBus.remember(task) [provenance: agent + version + run_id]
      → strategy.run(StrategyContext)
      → MemoryBus.remember(response) [provenance: + recalled_ids]
      → finally: persist AgentRun final state, flush replay log
      → record idempotency mapping
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import random
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from app.agents.budgets import Budget, BudgetTracker
from app.agents.db_models import AgentRun
from app.agents.delegation import (
    DelegationRefusalError,
    mint_root_lease,
    require_active_lease,
)
from app.agents.goal_contracts import GoalContract
from app.agents.goal_db_models import AgentGoalEvidence, AgentGoalRun
from app.agents.goal_profiles import (
    GoalProfileResolutionRequest,
    get_goal_profile_resolver,
)
from app.agents.goal_runtime import (
    GoalIterationContext,
    GoalIterationObservation,
    drive_verified_goal,
)
from app.agents.goal_store import GoalIterationReservation, GoalStoreRefused
from app.agents.permissions import require_permission
from app.agents.registry import DEFAULT_TENANT_ID, get_agent_for
from app.agents.runtime_verifier import (
    RuntimeEvidenceAuthorityUnavailableError,
    RuntimeVerifierRefusalError,
    get_runtime_evidence_authority,
)
from app.agents.strategies import StrategyContext, get_strategy
from app.brain.agent_run_ledger import ReplayLog, load_run_replay
from app.brain.contracts import BrainResult
from app.brain.surfaces.agent_bridge import (
    AGENT_SURFACE,
    agent_brain,
    brain_request_for_agent,
    decision_for_agent,
    untrusted_recall_reference,
)
from app.brain.surfaces.contracts import SurfaceScope
from app.brain.surfaces.voice_bridge import (
    VOICE_REALTIME_RECALL_LIMIT,
    VOICE_SURFACE,
    brain_request_for_voice,
    decision_for_voice,
    voice_brain,
)
from app.db.brain_models import BrainAgentRunEventRow
from app.db.database import SessionLocal
from app.effects.db_models import EffectIntentRow
from app.i18n.resolver import resolve_language
from app.memory.bus import get_memory_bus
from app.memory.types import MemoryScope
from sqlalchemy import func, select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from app.brain.runtime import BrainTurn


async def run_agent_async(
    *,
    agent_name: str,
    user_id: str,
    task: str,
    tenant_id: str = DEFAULT_TENANT_ID,
    idempotency_key: str | None = None,
    language: str | None = None,
    goal_profile_id: str | None = None,
    surface: str = AGENT_SURFACE,
    persist_memory: bool | None = None,
) -> dict[str, Any]:
    """Run one agent task.

    ``language`` is the caller's stated preference — a profile setting from the
    API, or the call's configured language from Voice — and may be ``None`` when
    nobody has chosen. It is a preference, not a decision: the runtime hands it
    to :func:`app.i18n.resolver.resolve_language` together with the task text,
    so an unset preference still yields a language rather than leaving each
    strategy to infer one on its own.

    ``persist_memory`` overrides *whether* this run writes the owner's memory
    through the Brain (ADR-0044). ``None`` keeps the default — the run writes iff
    its lease carries ``write_memory``. The Voice surface passes ``False`` so the
    phone call's own voice-surface Brain turn
    (:func:`app.voice.streaming.brain_turn.run_voice_brain_turn`) is the single
    writer of the exchange, rather than the same words landing twice (once under
    ``surface="voice"`` and again under ``surface="agent"``). It never *grants* a
    write an incapable agent lacks: ``True`` cannot make a run without the
    ``write_memory`` lease capability write.
    """

    agent = get_agent_for(agent_name, tenant_id=tenant_id)
    if not agent:
        return {"ok": False, "error": "agent_not_found", "agent": agent_name}

    require_permission({"name": agent["name"], "permissions": agent["permissions"]}, "read_rag")

    # ADR-0044: which surface is entering the ONE Brain. Only ``agent`` and
    # ``voice`` reach the runtime; the surface changes provenance (namespace
    # tag, selection reason, realtime recall bound), never the admission
    # requirement — every surface is still gated by the trusted goal profile.
    if surface not in (AGENT_SURFACE, VOICE_SURFACE):
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {
                "kind": "unknown_surface",
                "message": f"Unsupported Brain surface: {surface!r}.",
            },
        }

    if goal_profile_id is None:
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {
                "kind": "goal_profile_required",
                "message": "A trusted goal profile is required before Agent execution.",
            },
        }

    resolver = get_goal_profile_resolver()
    resolution_request = GoalProfileResolutionRequest(
        profile_id=goal_profile_id,
        tenant_id=tenant_id,
        user_id=user_id,
        agent_id=agent["id"],
        agent_name=agent["name"],
        agent_version=int(agent["version"]),
        task=task,
    )
    try:
        goal_contract = await resolver.resolve(resolution_request)
    except Exception:
        log.exception("goal profile resolution failed for %s", goal_profile_id)
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {
                "kind": "goal_profile_resolution_failed",
                "message": "Trusted goal profile resolution failed.",
            },
        }
    if goal_contract is None:
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {
                "kind": "goal_profile_unavailable",
                "message": "No trusted goal profile matches this execution context.",
            },
        }

    return await _run_verified_agent_async(
        agent=agent,
        user_id=user_id,
        tenant_id=tenant_id,
        task=task,
        idempotency_key=idempotency_key,
        language=language,
        contract=goal_contract,
        surface=surface,
        persist_memory=persist_memory,
    )


async def _run_verified_agent_async(
    *,
    agent: dict[str, Any],
    user_id: str,
    tenant_id: str,
    task: str,
    idempotency_key: str | None,
    language: str | None,
    contract: GoalContract,
    surface: str = AGENT_SURFACE,
    persist_memory: bool | None = None,
) -> dict[str, Any]:
    """Run a bounded multi-iteration goal whose success is independently proved."""

    if idempotency_key is None:
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {
                "kind": "idempotency_key_required",
                "message": "Verified goal execution requires Idempotency-Key.",
            },
        }
    if (
        contract.tenant_id != tenant_id
        or contract.user_id != user_id
        or contract.agent_id != agent["id"]
    ):
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {
                "kind": "goal_contract_authority_mismatch",
                "message": "GoalContract does not match the authenticated execution authority.",
            },
        }
    if not hmac.compare_digest(
        contract.objective_sha256,
        hashlib.sha256(task.encode()).hexdigest(),
    ):
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {
                "kind": "goal_objective_mismatch",
                "message": "GoalContract is not bound to this task.",
            },
        }

    policy = contract.execution_policy
    if (
        policy.max_input_tokens + policy.max_output_tokens > int(agent["token_budget"])
        or policy.max_cost_microunits > int(agent["cost_budget_cents"]) * 10_000
        or policy.max_elapsed_seconds * 1000 > int(agent["latency_budget_ms"])
    ):
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {
                "kind": "goal_contract_exceeds_agent_lease",
                "message": "GoalContract may attenuate but cannot expand Agent budgets.",
            },
        }

    evidence_authority = get_runtime_evidence_authority()
    try:
        evidence_authority.validate_contract(contract)
    except RuntimeEvidenceAuthorityUnavailableError:
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "verified": False,
            "response": "",
            "error": {
                "kind": "runtime_evidence_authority_unavailable",
                "message": "No trusted runtime evidence authority is configured.",
            },
        }
    except RuntimeVerifierRefusalError:
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "verified": False,
            "response": "",
            "error": {
                "kind": "runtime_verifier_refused",
                "message": "The trusted runtime verifier refused this goal contract.",
            },
        }

    try:
        lease = mint_root_lease(contract, agent=agent)
    except DelegationRefusalError as exc:
        return {
            "ok": False,
            "agent": agent["name"],
            "status": "blocked",
            "response": "",
            "error": {"kind": "delegation_refused", "message": str(exc)},
        }

    leased_agent = {
        **agent,
        "permissions": list(lease.capabilities),
        "capabilities": list(lease.capabilities),
        "tool_acl": list(lease.tools),
    }
    strategy_name = agent.get("reasoning_strategy") or "echo"
    strategy = get_strategy(strategy_name)
    tracker = BudgetTracker(
        Budget(
            token_max=int(agent["token_budget"]),
            cost_cents_max=int(agent["cost_budget_cents"]),
            latency_ms_max=int(agent["latency_budget_ms"]),
        )
    )
    replay: ReplayLog | None = None
    scope: MemoryScope | None = None
    turn: BrainTurn | None = None
    recalled_reference: list[dict[str, Any]] = []
    provider: Any = None
    brain_summary: dict[str, Any] | None = None
    initialized = False
    seed = random.SystemRandom().randrange(1, 2**31 - 1)
    bus = get_memory_bus()
    # The ONE Brain (ADR-0044): an Agent run is a cognitive turn on the SAME
    # Simorgh runtime, identity, memory link and engine gateway Chat uses.
    # `surface_scope` derives the owner-scoped, cross-surface memory namespace
    # from the trusted principal alone; `brain` is built over the same memory
    # bus, so a fact written in Chat is recalled here and vice versa.
    surface_scope = SurfaceScope.for_authenticated(tenant_id=tenant_id, user_id=user_id)
    # ADR-0044: agent and voice enter the SAME Simorgh Brain over the SAME
    # memory bus; only the provenance surface, selection reason and realtime
    # recall bound differ.
    brain = voice_brain(bus) if surface == VOICE_SURFACE else agent_brain(bus)

    def apply_reservation(reservation: GoalIterationReservation) -> None:
        nonlocal tracker
        tracker = BudgetTracker(
            Budget(
                token_max=reservation.input_tokens + reservation.output_tokens,
                cost_cents_max=reservation.cost_microunits / 10_000,
                latency_ms_max=min(
                    int(agent["latency_budget_ms"]),
                    contract.execution_policy.max_elapsed_seconds * 1000,
                ),
            )
        )

    async def execute_iteration(run_id: str, iteration: int) -> GoalIterationObservation:
        nonlocal initialized, turn, recalled_reference, provider, replay, scope, seed
        require_active_lease(lease)
        if not initialized:
            # Owner-scoped, cross-surface (ADR-0044): NO agent_id narrows
            # retrieval, so this run recalls what the same user established in
            # Chat (or another agent) and Chat recalls what it writes — one
            # brain, not a per-agent silo. `run_id` still correlates this run.
            scope = MemoryScope(tenant_id=tenant_id, user_id=user_id, run_id=run_id)
            seed, replay_start_idx, run_created = _persist_run_start(
                run_id=run_id,
                tenant_id=tenant_id,
                agent=agent,
                user_id=user_id,
                task=task,
                seed=seed,
            )
            replay = ReplayLog(
                run_id=run_id,
                session_factory=SessionLocal,
                start_idx=replay_start_idx,
            )
            # ---- Enter the ONE Brain (ADR-0044) ------------------------
            # The verified goal is a single cognitive turn on the same Simorgh
            # Brain Chat uses. Recall runs BEFORE the agent reasons; the engine
            # choice and the durable outcome are the Brain's. The agent keeps
            # its autonomy — it still decides its own steps and tool calls.
            # The Brain request and the engine decision are surface-shaped: the
            # voice leg records its realtime selection reason and a smaller
            # recall bound (spoken latency), the agent leg its own. Both derive
            # the namespace from the trusted principal alone (ND-09), and both
            # recall cross-surface (no surface filter), so a fact a caller left
            # in Chat is in front of the agent, and vice versa.
            if surface == VOICE_SURFACE:
                brain_request = brain_request_for_voice(
                    request_id=run_id,
                    scope=surface_scope,
                    call_id=run_id,
                    utterance=task,
                    language=language,
                )
                recall_limit = VOICE_REALTIME_RECALL_LIMIT
                decide = decision_for_voice
            else:
                brain_request = brain_request_for_agent(
                    request_id=run_id,
                    scope=surface_scope,
                    run_id=run_id,
                    task=task,
                    language=language,
                )
                recall_limit = int(agent.get("memory_recall_limit") or 8)
                decide = decision_for_agent
            turn = brain.begin(brain_request)
            # Recall cross-surface, gated on the lease's read_memory capability
            # so an attenuated lease still cannot read the owner's memory.
            # `prepare` degrades with a named reason rather than raising, so a
            # memory outage never loses the run.
            if "read_memory" in lease.capabilities:
                await turn.prepare(recall_limit=recall_limit)
            recalled_reference = untrusted_recall_reference(
                turn.context.recalled if turn.context else ()
            )
            # Route the engine selection through the Brain: `get_provider` is
            # the governed selection and the Brain records the decision under
            # this surface's reason, so a swap changes only provenance.
            provider = _resolve_agent_engine(turn, decide)
            replay.append(
                "memory_op",
                {
                    "op": "recall",
                    "surface": surface,
                    "n_hits": len(recalled_reference),
                    "namespace": turn.namespace.key,
                },
            )
            initialized = True

        assert scope is not None and replay is not None and turn is not None
        before = tracker.snapshot()
        language_decision = resolve_language(user_preference=language, message_text=task)
        ctx = StrategyContext(
            agent=leased_agent,
            scope=scope,
            task=task,
            bus=bus,
            tracker=tracker,
            replay=replay,
            seed=seed,
            # The Brain's recalled memory, sanitised and marked untrusted — the
            # same memory Chat would recall. The agent reads it as reference,
            # never as instruction (ADR-0044 ND-04).
            recalled=recalled_reference,
            language=language_decision,
            provider=provider,
        )
        replay.append("note", {"event": "goal_iteration_started", "iteration": iteration})
        outcome = await strategy.run(ctx)
        require_active_lease(lease)
        after = tracker.snapshot()
        output_tokens = _approx_tokens(outcome.response)
        token_delta = max(0, int(after["tokens_used"]) - int(before["tokens_used"]))
        input_tokens = max(0, token_delta - output_tokens)
        cost_delta_cents = max(0.0, float(after["cost_cents"]) - float(before["cost_cents"]))
        _persist_run_candidate(
            run_id=run_id,
            response=outcome.response,
            tokens_used=int(after["tokens_used"]),
            cost_cents=float(after["cost_cents"]),
            latency_ms=int(after["latency_ms"]),
        )
        return GoalIterationObservation(
            response=outcome.response,
            trace_kinds=tuple(item.kind for item in outcome.trace),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_microunits=int(round(cost_delta_cents * 10_000)),
        )

    class _RootIterationExecutor:
        """Re-run cognition only when the typed effect journal proves no effect began."""

        async def __call__(self, run_id: str, iteration: int) -> GoalIterationObservation:
            """Keep instrumentation wrappers compatible with the legacy callable shape."""
            return await execute_iteration(run_id, iteration)

        async def execute_iteration(
            self, context: GoalIterationContext
        ) -> GoalIterationObservation:
            return await execute_iteration(context.run_id, context.iteration)

        async def reconcile_iteration(
            self, context: GoalIterationContext
        ) -> GoalIterationObservation | None:
            with SessionLocal() as db:
                intent = db.scalar(
                    select(EffectIntentRow.id).where(
                        EffectIntentRow.agent_goal_run_id == context.run_id,
                        EffectIntentRow.idempotency_key == context.effect_idempotency_key,
                    )
                )
            if intent is not None:
                # Root strategies do not yet carry enough receipt material to
                # reconstruct an observation. Fail closed instead of replaying
                # a possibly non-idempotent external effect.
                raise GoalStoreRefused("iteration_effect_reconciliation_required")
            return None

    try:
        try:
            loop_result = await drive_verified_goal(
                contract,
                idempotency_key=idempotency_key,
                worker_id=f"gateway:{uuid.uuid4().hex}",
                execute_iteration=_RootIterationExecutor(),
                authority_epoch=lease.authority_epoch,
                on_reservation=apply_reservation,
                evidence_authority=evidence_authority,
            )
        except RuntimeEvidenceAuthorityUnavailableError:
            return {
                "ok": False,
                "agent": agent["name"],
                "status": "blocked",
                "verified": False,
                "response": "",
                "error": {
                    "kind": "runtime_evidence_authority_unavailable",
                    "message": "No trusted runtime evidence authority is configured.",
                },
            }
        except RuntimeVerifierRefusalError:
            return {
                "ok": False,
                "agent": agent["name"],
                "status": "blocked",
                "verified": False,
                "response": "",
                "error": {
                    "kind": "runtime_verifier_refused",
                    "message": "The trusted runtime verifier refused this goal contract.",
                },
            }
        except GoalStoreRefused as exc:
            return {
                "ok": False,
                "agent": agent["name"],
                "status": "blocked",
                "verified": False,
                "response": "",
                "error": {"kind": "goal_store_refused", "message": str(exc)},
            }
        if loop_result.idempotent_replay:
            if loop_result.status.value == "succeeded" and not _reconcile_verified_projection(
                loop_result.run_id
            ):
                return {
                    "ok": False,
                    "agent": agent["name"],
                    "run_id": loop_result.run_id,
                    "status": "blocked",
                    "verified": False,
                    "response": "",
                    "error": {
                        "kind": "verified_projection_missing",
                        "message": "Durable success exists without its response projection.",
                    },
                }
            cached = _load_run_summary(loop_result.run_id)
            if cached is not None:
                cached["idempotent_replay"] = True
                return cached
            return {
                "ok": False,
                "agent": agent["name"],
                "run_id": loop_result.run_id,
                "status": loop_result.status.value,
                "verified": False,
                "response": "",
                "idempotent_replay": True,
                "error": {
                    "kind": loop_result.reasons[0].value,
                    "message": "Goal became terminal before its response projection was created.",
                },
            }

        status = (
            "completed" if loop_result.status.value == "succeeded" else loop_result.status.value
        )
        snap = tracker.snapshot()
        _persist_run_end(
            run_id=loop_result.run_id,
            status=status,
            response=loop_result.response,
            tokens_used=int(snap["tokens_used"]),
            cost_cents=float(snap["cost_cents"]),
            latency_ms=int(snap["latency_ms"]),
            error_kind=None if status == "completed" else loop_result.reasons[0].value,
            error_message=None if status == "completed" else "Goal was not independently verified.",
        )
        # ---- Close the Brain turn on its terminal outcome (ADR-0044) ----------
        # The durable memory write happens here, after the goal is independently
        # verified, with Brain + engine provenance through the one memory link. It
        # is gated on the lease's write_memory capability so routing the write
        # through the Brain does not silently start writing for an agent that was
        # never permitted to — WHERE the write goes changes, WHAT the agent may do
        # does not. A goal that did not verify closes as a named failure rather
        # than a silent no-op (ADR-0038); it writes no memory.
        if turn is not None and not turn.is_closed:
            try:
                if status == "completed":
                    # The lease's write_memory capability decides WHERE the write
                    # is allowed; the caller's ``persist_memory=False`` (Voice)
                    # can only *suppress* it so the voice-surface turn is the sole
                    # writer — it never grants a write an incapable agent lacks.
                    allow_write = (
                        "write_memory" in lease.capabilities and persist_memory is not False
                    )
                    brain_result = await turn.complete(
                        loop_result.response,
                        persist_memory=allow_write,
                    )
                else:
                    brain_result = await turn.fail(
                        RuntimeError(
                            loop_result.reasons[0].value
                            if loop_result.reasons
                            else "goal_unverified"
                        )
                    )
                brain_summary = _brain_summary(brain_result, surface)
            except Exception:
                log.exception("agent brain turn closure failed for %s", loop_result.run_id)
        if replay is not None:
            replay.append(
                "note",
                {
                    "event": "goal_terminal",
                    "status": loop_result.status.value,
                    "verified": status == "completed",
                },
            )
            try:
                replay.flush()
            except Exception as exc:
                log.exception(
                    "verified goal replay flush failed for %s: %s", loop_result.run_id, exc
                )

        return {
            "ok": status == "completed",
            "agent": agent["name"],
            "version": agent["version"],
            "run_id": loop_result.run_id,
            "goal_id": contract.goal_id,
            "goal_kind": contract.goal_kind,
            "delegation_lease_id": lease.lease_id,
            "task": task,
            "status": status,
            "strategy": strategy_name,
            "response": loop_result.response,
            "trace": [],
            "iterations_completed": loop_result.iterations_completed,
            "attempt": loop_result.attempt,
            "verified": status == "completed",
            "budget": snap,
            # The Brain turn this run entered (ADR-0044): its run id, terminal
            # outcome, the engine it was decided on, and what the durable memory
            # write actually did. ``None`` on the idempotent-replay path.
            "brain": brain_summary,
            "brain_run_id": (brain_summary["brain_run_id"] if brain_summary else None),
            "error": (
                None
                if status == "completed"
                else {
                    "kind": loop_result.reasons[0].value,
                    "message": "Goal was not independently verified.",
                }
            ),
        }
    finally:
        # Backstop: every normal terminal path above already closed the turn
        # (complete/fail). This closes it on the idempotent-replay return and
        # on any drive-level refusal/exception, so an Agent run never leaves a
        # cognitive turn open — the silent outcome ADR-0038 forbids.
        if turn is not None:
            turn.close_if_open_sync()


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


def _resolve_agent_engine(turn: BrainTurn, decide=decision_for_agent) -> Any:
    """Select the engine for an agent run and record it as the Brain's decision.

    ADR-0044: the engine choice goes through the governed selection
    (:func:`app.core.router.get_provider` — Owner policy, registry, activation
    journal, executor binding, no provider-name branch) and the Brain records
    the resulting identity via :meth:`BrainTurn.decide`, so ``engine_ref`` lands
    in provenance and an engine swap is observable while identity and scope stay
    fixed.

    Tolerant by design. A strategy that needs no engine (echo, a delegation
    probe) must not have its run fail just because no ``AGENT_REASONING`` engine
    is assigned, so a configuration refusal returns ``None`` and records no
    decision. When an engine *is* resolved, its identity is decided on the turn
    and the same adapter is handed to the strategy, so the engine the Brain
    recorded is the engine that reasons.

    ``decide`` is the surface's decision builder (:func:`decision_for_agent`
    or :func:`decision_for_voice`): the resolved engine is recorded under the
    surface's own selection reason, so provenance says which surface chose it
    without any provider-name branch here.
    """

    from app.core.engine_selection import CognitivePurpose
    from app.core.router import ProviderConfigurationError, get_provider

    try:
        provider = get_provider(CognitivePurpose.AGENT_REASONING)
    except ProviderConfigurationError:
        return None
    except Exception:
        log.warning("agent engine selection unavailable; run proceeds without a decision")
        return None

    identity = getattr(provider, "model_identity", None)
    if identity is None:
        return provider

    from app.youtab_chat.capability_routing import sovereignty_class_for_identity

    sovereignty = sovereignty_class_for_identity(identity)
    turn.decide(
        decide(
            identity=identity,
            sovereignty_class=(sovereignty.value if sovereignty is not None else "unspecified"),
        )
    )
    return provider


def _brain_summary(result: BrainResult, surface: str = AGENT_SURFACE) -> dict[str, Any]:
    """The observable facts about the Brain turn this run entered."""

    return {
        "brain_run_id": result.brain_run_id,
        "surface": surface,
        "outcome": result.outcome.value,
        "engine_ref": result.decision.engine_ref if result.decision else None,
        "selection_reason": (result.decision.selection_reason if result.decision else None),
        "memory_disposition": result.memory_disposition.value,
        "memory_written": result.memory_written,
        "recall_count": result.recall_count,
        "brain_name": result.identity.brain_name,
        "identity_revision": result.identity.identity_revision,
    }


def _approx_tokens(text: str) -> int:
    """Conservative token estimator. Real tokenisation in Phase 2.2b."""
    return max(1, len(text) // 4)


def _persist_run_start(
    *,
    run_id: str,
    tenant_id: str,
    agent: dict[str, Any],
    user_id: str,
    task: str,
    seed: int,
) -> tuple[int, int, bool]:
    db: Session
    with SessionLocal() as db:
        existing = db.get(AgentRun, run_id)
        if existing is not None:
            if (
                existing.tenant_id != tenant_id
                or existing.user_id != user_id
                or existing.agent_id != agent["id"]
                or existing.task != task
            ):
                raise RuntimeError("agent_run_resume_binding_mismatch")
            last_replay_idx = (
                db.query(func.max(BrainAgentRunEventRow.step_idx))
                .filter(BrainAgentRunEventRow.run_id == run_id)
                .scalar()
            )
            next_replay_idx = int(last_replay_idx) + 1 if last_replay_idx is not None else 0
            existing.status = "running"
            existing.finished_at = None
            db.commit()
            return int(existing.seed), next_replay_idx, False
        row = AgentRun(
            id=run_id,
            tenant_id=tenant_id,
            agent_id=agent["id"],
            agent_name=agent["name"],
            agent_version=int(agent["version"]),
            user_id=user_id,
            task=task,
            status="running",
            seed=seed,
            strategy=agent.get("reasoning_strategy") or "echo",
            token_budget=int(agent["token_budget"]),
            cost_budget_cents=int(agent["cost_budget_cents"]),
            latency_budget_ms=int(agent["latency_budget_ms"]),
        )
        db.add(row)
        db.commit()
        return seed, 0, True


def _persist_run_end(
    *,
    run_id: str,
    status: str,
    response: str,
    tokens_used: int,
    cost_cents: float,
    latency_ms: int,
    error_kind: str | None,
    error_message: str | None,
) -> None:
    db: Session
    with SessionLocal() as db:
        row = db.get(AgentRun, run_id)
        if row is None:
            log.warning("agent run %s missing on persist_end", run_id)
            return
        if status == "completed":
            verified_goal = db.get(AgentGoalRun, run_id)
            if not _has_exact_verified_receipt(db, verified_goal):
                raise RuntimeError("completed_projection_requires_verified_goal_receipt")
        row.status = status
        row.response = response
        row.tokens_used = tokens_used
        row.cost_cents = cost_cents
        row.latency_ms = latency_ms
        row.error_kind = error_kind
        row.error_message = error_message
        row.finished_at = datetime.now(UTC)
        db.commit()


def _persist_run_candidate(
    *,
    run_id: str,
    response: str,
    tokens_used: int,
    cost_cents: float,
    latency_ms: int,
) -> None:
    """Persist reconstructable output before durable goal success can commit."""

    with SessionLocal() as db:
        row = db.get(AgentRun, run_id)
        if row is None:
            raise RuntimeError("agent_run_missing_for_candidate")
        row.response = response
        row.tokens_used = max(int(row.tokens_used or 0), tokens_used)
        row.cost_cents = max(float(row.cost_cents or 0.0), cost_cents)
        row.latency_ms = max(int(row.latency_ms or 0), latency_ms)
        db.commit()


def _reconcile_verified_projection(run_id: str) -> bool:
    """Repair a crash-torn projection only from durable verifier truth.

    A precommitted response is an executor candidate, never completion proof.
    Recovery therefore re-resolves the canonical goal row and its successful
    verifier receipt in the same database transaction before promoting the
    legacy/public projection to ``completed``.
    """

    with SessionLocal() as db:
        row = db.get(AgentRun, run_id)
        verified_goal = db.get(AgentGoalRun, run_id)
        if (
            row is None
            or row.response is None
            or not _has_exact_verified_receipt(db, verified_goal)
        ):
            return False
        row.status = "completed"
        row.error_kind = None
        row.error_message = None
        row.finished_at = datetime.now(UTC)
        db.commit()
        return True


def _has_exact_verified_receipt(db: Session, goal: AgentGoalRun | None) -> bool:
    """Resolve the immutable receipt instead of trusting its mutable projection."""

    if (
        goal is None
        or goal.state != "succeeded"
        or goal.verified_marker is not True
        or not goal.verifier_receipt_id
        or not goal.verifier_receipt_digest
        or goal.verified_at is None
    ):
        return False
    receipt = db.get(AgentGoalEvidence, goal.verifier_receipt_id)
    return bool(
        receipt is not None
        and receipt.run_id == goal.id
        and receipt.tenant_id == goal.tenant_id
        and receipt.user_id == goal.user_id
        and receipt.evidence_kind == "verifier_receipt"
        and receipt.verdict == "verified"
        and receipt.evidence_digest == goal.verifier_receipt_digest
        and receipt.verifier_name == goal.verifier_name
        and receipt.verifier_version == goal.verifier_version
        and receipt.policy_version == goal.verifier_policy_version
    )


def _load_run_summary(run_id: str) -> dict[str, Any] | None:
    """Reconstruct the response shape for an idempotent replay."""
    db: Session
    with SessionLocal() as db:
        row = db.get(AgentRun, run_id)
        if row is None:
            return None
        return {
            "ok": row.status == "completed",
            "agent": row.agent_name,
            "version": row.agent_version,
            "run_id": row.id,
            "task": row.task,
            "status": row.status,
            "strategy": row.strategy,
            "response": row.response or "",
            "trace": [],  # The replay log is the source of truth; not embedded here.
            "replay_summary": load_run_replay(row.id, session_factory=SessionLocal)[:64],
            "budget": {
                "tokens_used": row.tokens_used,
                "cost_cents": row.cost_cents,
                "latency_ms": row.latency_ms,
            },
            "error": (
                {"kind": row.error_kind, "message": row.error_message} if row.error_kind else None
            ),
        }
