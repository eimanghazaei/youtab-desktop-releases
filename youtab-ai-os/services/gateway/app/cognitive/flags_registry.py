"""Single source of truth for the cognitive feature flag name set.

Mirror copies of this set exist in:

* :mod:`app.db.cognitive_models` (the ORM CHECK constraint).
* ``alembic/versions/0022_cognitive_layer_flags.py`` (the migration CHECK
  constraint that lands the same shape in the DB).

A property test in ``tests/cognitive/test_flags_registry.py`` asserts the
three sets stay in sync. Adding a new flag is a three-file change with a
paired migration.

Lives in its own module so both :mod:`app.cognitive.feature_flags` and
:mod:`app.db.cognitive_models` can import it without creating a cycle.
"""

from __future__ import annotations

KNOWN_FLAG_NAMES: frozenset[str] = frozenset(
    {
        # Phase 6.0 design doc §3 — original 10 siblings.
        "cognitive_memory_adapter_enabled",
        "cognitive_timeline_enabled",
        "cognitive_concepts_enabled",
        "cognitive_loop_enabled",
        "cognitive_roles_enabled",
        "cognitive_learning_capture_enabled",
        "cognitive_reflection_enabled",
        "cognitive_planning_enabled",
        "sovereignty_only",
        "cognitive_code_indexing_enabled",
        # Addendum 6.0.0.2 — three new Tier-1 load-bearing siblings.
        "cognitive_semantic_build_graph_enabled",
        "cognitive_architecture_intent_enabled",
        "cognitive_constraint_aware_execution_enabled",
        # Phase 6.7 Commit 6.7.2 — approval-workflow substrate.
        # Default false (dormant). When True, ApprovalQueueReaderImpl
        # surfaces pending checkpoints and ApprovalDeciderImpl
        # accepts decide() calls. When False, list_pending returns []
        # and decide() raises ApprovalSubstrateDormant.
        "cognitive_approval_enabled",
        # Phase 6.7 Commit 6.7.3 — SafetyReviewerAutoDecider per-tenant
        # auto-approve gate (operator-locked Q1-A gate-1 of 3). Default
        # false (dormant). When True AND warning-only-severity gate AND
        # REVERSIBLE-step gate pass, the auto-decider writes an
        # approval_decision row with decision='auto_approved_by_safety_reviewer'
        # instead of escalating to the human queue. Gate-creep is
        # operator-locked forbidden — expanding the 3 gates requires a
        # PHASE_06_7_DESIGN.md scope-amendment + ADR addendum.
        "safety_reviewer_auto_approve_enabled",
        # Phase 7.U Commit 7.U.1 — youtab_chat Layer 1 substrate gate.
        # Default False (dormant). Gates POST /v1/youtab_chat (lands
        # 7.U.3): when False, short-circuits with HTTP 503 +
        # type_slug='youtab_chat/disabled'. When True, the endpoint
        # runs the six-tuple RoutingContext + DefaultModelSelector.select()
        # + EXECUTORS-registry dispatch path. Production tenants stay
        # False through the 7.U.1 → 7.U.6 chain; flag flips for
        # production tenants happen post-7.U.7 (the closing smoke
        # matrix). Test tenants (ct_*) may have the flag enabled for
        # dev-side prove-local during 7.U.3-7.U.5.
        "youtab_chat_enabled",
        # WP-08 — literal zero-context direct Engine path. Default false and
        # independently reversible; disabling it restores the byte-identical
        # legacy message pipeline without changing the parent Chat flag.
        "youtab_chat_ep0_enabled",
        # Named Brain inference profile; no tenant is enabled by this declaration.
        "simorgh_inference_enabled",
        # Explicit tenant policy for customer business reads; not inferred from Chat admission.
        "simorgh_business_read_enabled",
    }
)
"""The 19 flag names known to the cognitive substrate."""
