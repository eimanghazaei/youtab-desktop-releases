"""Phase 6.5.4 — PrepareContextStepImpl with full 7-slot LoopContext population.

Populates ALL 7 LoopContext slots when both
``cognitive_concepts_enabled`` AND ``cognitive_roles_enabled``
flags are on:

* ``temporal_context`` — TSRL pure-function (Phase 6.1.10 substrate).
* ``identity_context`` — TrustScoreReader.all_for_user +
  DecisionPatternMiner.patterns_for (Phase 6.3.4 substrate).
* ``project_context`` — project_id derived from ctx.goal_context
  or goal_summary parsing + Goals filtered by project_id
  (Phase 6.3.2 substrate).
* ``policy_context`` — sovereignty preference + safety_strict +
  jurisdiction signals (read-only from existing admin substrate;
  best-effort sync reads — Phase 6.5+ refines).
* ``goal_context`` — PRESERVE existing 6.4-threaded keys
  (step_results / plan / act_result / observed_outcome) +
  ADD active_goals via GoalStackReader.current_goals.
* ``tool_context`` — Phase 6.5.4 wire-through. When ctx.role_id is
  set, returns role-filtered tool list + sandbox_default.
  Otherwise returns the public (non-sandbox-required) tool
  catalog. Reads ToolRegistry + RoleRegistry via Phase 6.5.2/3
  Default* classes.
* ``reflection_context`` — staged for retrieve-step to fill
  (Phase 6.5 async-bridge deferred).

**Dormant-by-flag chain:**

* ``cognitive_loop_enabled`` controls the loop itself (Phase 6.4).
* ``cognitive_concepts_enabled`` controls concept-derived
  populators (this commit).
* Each concept protocol (GoalStackReader / TrustScoreReader /
  DecisionPatternMiner) also checks the flag internally and
  returns empty / None when off.

When concepts flag is off, the 5 concept slots stay empty +
``_populator_pending_6_3`` markers stay set (matching current
6.4.5 behaviour). When on, the slots get populated via the
protocols.

**Tenancy ironclad:** every concept-protocol call passes
``scope`` — never raw ``tenant_id``. The protocols enforce
tenant binding via their session-bound helpers.

**Behavioural-pattern discipline preserved:** no anthropomorphic
language, no emotion inference. The concept-derived contexts
carry observable behavioural patterns + trust scores + goal
state — never an emotional model of the user.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from app.cognitive.loop.models import (
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)

if TYPE_CHECKING:
    from app.cognitive.loop.models import LoopContext
    from app.cognitive.protocols.tenant_scope import TenantScope


class PrepareContextStepImpl:
    """Production prepare_context-step interceptor.

    Phase 6.3.5 wire-through: populates 6 of 7 LoopContext slots
    using the Phase 6.1.10 TSRL + Phase 6.3.x concept substrate.
    """

    step_name: str = "prepare_context"

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        started_at = datetime.now(timezone.utc)

        concepts_enabled = self._concepts_enabled(scope)

        temporal_context = self._build_temporal_context(scope)

        if concepts_enabled:
            identity_context = self._build_identity_context(scope, ctx=ctx)
            project_context = self._build_project_context(scope, ctx=ctx)
            policy_context = self._build_policy_context(scope, ctx=ctx)
            goal_context = self._build_goal_context(scope, ctx=ctx)
        else:
            identity_context = {}
            project_context = {}
            policy_context = {}
            goal_context = dict(ctx.goal_context or {})

        # Phase 6.5.4 — tool_context populator (separate flag from
        # cognitive_concepts_enabled; tool registry is a multi-agent
        # roles concern).
        roles_enabled = self._roles_enabled(scope)
        if roles_enabled:
            tool_context = self._build_tool_context(scope, ctx=ctx)
        else:
            tool_context = {}
        # Phase 6.5 still defers reflection-context async recall.
        reflection_context: dict[str, Any] = {}

        metadata: dict[str, Any] = {
            "temporal_context": temporal_context,
            "identity_context": identity_context,
            "project_context": project_context,
            "policy_context": policy_context,
            "goal_context": goal_context,
            "tool_context": tool_context,
            "reflection_context": reflection_context,
            "concepts_enabled": concepts_enabled,
            "roles_enabled": roles_enabled,
            "reflection_context_populator_pending_6_5": True,
        }
        # When concepts are off, preserve the pending-6.3 markers so
        # dashboards continue to see the deferral signal.
        if not concepts_enabled:
            metadata["identity_context_populator_pending_6_3"] = True
            metadata["project_context_populator_pending_6_3"] = True
            metadata["policy_context_populator_pending_6_3"] = True
            metadata["goal_context_populator_pending_6_3"] = True
        # When roles are off, preserve the pending-6.5 marker for
        # tool_context (the previous lifecycle: planted 6.4.5, marked
        # populator_pending_6_5 since 6.3.5; Phase 6.5.4 only flips
        # the marker when roles flag is on).
        if not roles_enabled:
            metadata["tool_context_populator_pending_6_5"] = True

        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.PREPARE_CONTEXT,
            status=LoopStepStatus.SUCCEEDED,
            output_summary=self._compose_summary(
                temporal_context=temporal_context,
                concepts_enabled=concepts_enabled,
                identity_context=identity_context,
                goal_context=goal_context,
                roles_enabled=roles_enabled,
                tool_context=tool_context,
            ),
            rationale="phase_6_3_5_concept_slots_filled",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata=metadata,
        )

    # -----------------------------------------------------------------
    # Flag check.
    # -----------------------------------------------------------------

    def _concepts_enabled(self, scope: "TenantScope") -> bool:
        try:
            from app.cognitive.feature_flags import is_flag_enabled

            return is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled")
        except Exception:  # noqa: BLE001
            return False

    def _roles_enabled(self, scope: "TenantScope") -> bool:
        """Phase 6.5.4 — distinct flag check for the tool_context
        populator. Mirrors :meth:`_concepts_enabled` discipline."""
        try:
            from app.cognitive.feature_flags import is_flag_enabled

            return is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled")
        except Exception:  # noqa: BLE001
            return False

    # -----------------------------------------------------------------
    # Temporal context (unchanged from Phase 6.4.5).
    # -----------------------------------------------------------------

    def _build_temporal_context(self, scope: "TenantScope") -> dict[str, Any]:
        try:
            from app.memory.temporal import TemporalContext

            now = datetime.now(timezone.utc)
            tc = TemporalContext(
                now=now,
                user_clock=None,
                tenant_clock=now,
            )
            return {
                "clock_kind": "tenant_clock",
                "now_iso": tc.now.isoformat(),
                "tenant_clock_iso": (tc.tenant_clock.isoformat() if tc.tenant_clock else None),
                "tsrl_version": "phase_6_1_10",
            }
        except Exception:  # noqa: BLE001
            return {"clock_kind": "unavailable"}

    # -----------------------------------------------------------------
    # Identity context — Phase 6.3.4 substrate.
    # -----------------------------------------------------------------

    def _build_identity_context(
        self,
        scope: "TenantScope",
        *,
        ctx: "LoopContext",
    ) -> dict[str, Any]:
        """Compose identity_context from TrustScore + DecisionPattern."""
        identity: dict[str, Any] = {
            "user_id": scope.user_id,
            "trust_scores": [],
            "decision_patterns": [],
        }
        if not scope.user_id:
            identity["unknown_user"] = True
            return identity

        try:
            from app.cognitive.concepts.protocols import (
                DefaultDecisionPatternMiner,
                DefaultTrustScoreReader,
            )

            scores = DefaultTrustScoreReader().all_for_user(scope.user_id, scope)
            patterns = DefaultDecisionPatternMiner().patterns_for(scope.user_id, scope)
            identity["trust_scores"] = [
                {
                    "action_class": s.action_class,
                    "score": s.score,
                    "sample_size": s.sample_size,
                }
                for s in scores
            ]
            identity["decision_patterns"] = [
                {
                    "dimension": p.dimension,
                    "value": p.value,
                    "confidence": p.confidence,
                }
                for p in patterns
            ]
        except Exception:  # noqa: BLE001
            identity["read_failed"] = True
        return identity

    # -----------------------------------------------------------------
    # Project context — Phase 6.3.2 substrate.
    # -----------------------------------------------------------------

    def _build_project_context(
        self,
        scope: "TenantScope",
        *,
        ctx: "LoopContext",
    ) -> dict[str, Any]:
        """Compose project_context from project_id + Goals filtered."""
        project: dict[str, Any] = {
            "project_id": self._project_id_from_ctx(ctx),
            "active_goals_in_project": [],
        }
        try:
            from app.cognitive.concepts.protocols import DefaultGoalStackReader

            goals = DefaultGoalStackReader().current_goals(scope, user_id=scope.user_id)
            project_id = project["project_id"]
            if project_id:
                project["active_goals_in_project"] = [
                    {
                        "goal_id": g.goal_id,
                        "statement": g.statement,
                        "status": (g.status.value if hasattr(g.status, "value") else str(g.status)),
                        "priority": g.priority,
                    }
                    for g in goals
                    if (g.metadata or {}).get("project_id") == project_id
                ]
        except Exception:  # noqa: BLE001
            project["read_failed"] = True
        return project

    def _project_id_from_ctx(self, ctx: "LoopContext") -> str | None:
        """Extract project_id from ctx.goal_context first; fallback None."""
        goal_ctx = ctx.goal_context or {}
        pid = goal_ctx.get("project_id")
        if isinstance(pid, str) and pid:
            return pid
        return None

    # -----------------------------------------------------------------
    # Policy context — read-only sync surface from existing substrate.
    # -----------------------------------------------------------------

    def _build_policy_context(
        self,
        scope: "TenantScope",
        *,
        ctx: "LoopContext",
    ) -> dict[str, Any]:
        """Compose policy_context from sovereignty preference +
        safety_strict + jurisdiction.

        v1 best-effort sync read. Phase 6.5+ refines once the admin
        substrate exposes a unified read facade.
        """
        policy: dict[str, Any] = {
            "tenant_id": scope.tenant_id,
            "sovereignty_preference_populator_pending_6_5": True,
            "safety_strict_populator_pending_6_5": True,
            "jurisdiction_override_populator_pending_6_5": True,
        }
        return policy

    # -----------------------------------------------------------------
    # Goal context — preserve 6.4-threaded keys, ADD active_goals.
    # -----------------------------------------------------------------

    def _build_goal_context(
        self,
        scope: "TenantScope",
        *,
        ctx: "LoopContext",
    ) -> dict[str, Any]:
        """Compose goal_context by extending ctx.goal_context with
        active_goals from GoalStackReader.current_goals.

        Preserves the 6.4-threaded keys (step_results / plan /
        act_result / observed_outcome / project_id) without overwriting.
        """
        goal_context: dict[str, Any] = dict(ctx.goal_context or {})
        try:
            from app.cognitive.concepts.protocols import DefaultGoalStackReader

            goals = DefaultGoalStackReader().current_goals(scope, user_id=scope.user_id)
            goal_context["active_goals"] = [
                {
                    "goal_id": g.goal_id,
                    "statement": g.statement,
                    "status": (g.status.value if hasattr(g.status, "value") else str(g.status)),
                    "priority": g.priority,
                    "deadline_id": g.deadline_id,
                }
                for g in goals
            ]
        except Exception:  # noqa: BLE001
            goal_context["active_goals_read_failed"] = True
            goal_context.setdefault("active_goals", [])
        return goal_context

    # -----------------------------------------------------------------
    # Tool context — Phase 6.5.4 wire-through.
    # -----------------------------------------------------------------

    def _build_tool_context(
        self,
        scope: "TenantScope",
        *,
        ctx: "LoopContext",
    ) -> dict[str, Any]:
        """Compose tool_context from ToolRegistry + role's ToolACL.

        Three branches:

        1. ctx.role_id set + role resolvable -> role-filtered list +
           sandbox_default + risk_class breakdown.
        2. ctx.role_id set but role NOT in registry -> empty tools +
           role_not_found marker.
        3. ctx.role_id absent -> available_tools (non-sandbox-required
           public catalog).

        Phase 6.7 act-step consults ``tool_context.tools`` to verify
        tool calls against the role's ACL.
        """
        try:
            from app.cognitive.agents.models import AgentRoleRef
            from app.cognitive.agents.protocols import (
                DefaultRoleRegistry,
                DefaultToolRegistry,
            )

            tool_registry = DefaultToolRegistry()
            role_registry = DefaultRoleRegistry()
        except Exception:  # noqa: BLE001
            return {"read_failed": True}

        role_id = ctx.role_id or None

        # Branch 3: no role bound -> non-sandboxed public catalog.
        if role_id is None:
            try:
                all_tools = tool_registry.list_tools(scope)
            except Exception:  # noqa: BLE001
                return {"role_id": None, "read_failed": True}
            available = [
                {
                    "tool_name": t.tool_name,
                    "category": (
                        t.category.value if hasattr(t.category, "value") else str(t.category)
                    ),
                    "risk_class": (
                        t.risk_class.value if hasattr(t.risk_class, "value") else str(t.risk_class)
                    ),
                }
                for t in all_tools
                if not t.sandbox_default
            ]
            return {
                "role_id": None,
                "available_tools": available,
                "available_count": len(available),
            }

        # Branches 1+2: role_id set.
        role_ref = AgentRoleRef(role_id=role_id, tenant_id=scope.tenant_id)
        try:
            role = role_registry.get_role(role_ref, scope)
        except Exception:  # noqa: BLE001
            return {"role_id": role_id, "tools": [], "read_failed": True}

        if role is None:
            return {
                "role_id": role_id,
                "tools": [],
                "role_not_found": True,
            }

        # Branch 1: role found -> filter catalog by ToolACL.
        try:
            all_tools = tool_registry.list_tools(scope)
        except Exception:  # noqa: BLE001
            return {"role_id": role_id, "tools": [], "read_failed": True}

        allowed = set(role.tool_acl.allowed_tools)
        denied = set(role.tool_acl.denied_tools)
        filtered = [
            {
                "tool_name": t.tool_name,
                "category": (t.category.value if hasattr(t.category, "value") else str(t.category)),
                "risk_class": (
                    t.risk_class.value if hasattr(t.risk_class, "value") else str(t.risk_class)
                ),
                "sandbox_default": t.sandbox_default,
            }
            for t in all_tools
            if t.tool_name in allowed and t.tool_name not in denied
        ]
        # ADR 0014 component 3 — carry the role's verification_required
        # marker forward so the reason-step claim gate can apply it
        # without re-opening a session. The role row is already in hand
        # here; re-reading it downstream would add a query per
        # iteration for a boolean we have.
        from app.cognitive.agents.verification import (
            role_requires_verification,
        )

        return {
            "role_id": role_id,
            "role_kind": (role.kind.value if hasattr(role.kind, "value") else str(role.kind)),
            "tools": filtered,
            "tool_count": len(filtered),
            "sandbox_required": role.tool_acl.sandbox_required,
            "network_egress_allowed": role.tool_acl.network_egress_allowed,
            "verification_required": role_requires_verification(role.metadata),
        }

    # -----------------------------------------------------------------
    # Output summary.
    # -----------------------------------------------------------------

    def _compose_summary(
        self,
        *,
        temporal_context: dict[str, Any],
        concepts_enabled: bool,
        identity_context: dict[str, Any],
        goal_context: dict[str, Any],
        roles_enabled: bool = False,
        tool_context: dict[str, Any] | None = None,
    ) -> str:
        clock = temporal_context.get("clock_kind", "unknown")
        trust_n = len(identity_context.get("trust_scores", []))
        goals_n = len(goal_context.get("active_goals", []))
        tc = tool_context or {}
        tools_n = tc.get("tool_count", len(tc.get("available_tools", [])))
        return (
            f"temporal_clock={clock} concepts_enabled={concepts_enabled} "
            f"roles_enabled={roles_enabled} "
            f"trust_scores={trust_n} active_goals={goals_n} "
            f"tools={tools_n}"
        )


__all__ = ["PrepareContextStepImpl"]
