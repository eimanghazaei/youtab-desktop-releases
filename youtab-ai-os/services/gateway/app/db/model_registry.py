"""The one canonical list of modules that must be imported for a complete schema.

Why a manifest and not auto-discovery
--------------------------------------
``Base.metadata`` only contains tables whose mapper class has been imported.
**Seven** places independently answered "which modules must be imported?", and a
structural scan of the pre-consolidation tree (commit 371e8f6) recovered all
seven and their exact membership:

===================================================  =======
List                                                 Modules
===================================================  =======
``services/gateway/alembic/env.py``                       39
``.github/workflows/ci.yml`` — migration-dry-run job      39
``.github/workflows/ci.yml`` — tests job                  39
``scripts/ops/bootstrap_schema.py`` ``MODEL_MODULES``     38
``.github/workflows/wp-g02-harness.yml``                  38
``scripts/ops/prove_local_7_u_1.sh``                      27
``scripts/ops/migration_dry_run.sh``                      26
**this manifest**                                     **41**
===================================================  =======

Seven lists, four distinct answers: the three 39-module lists were identical to
each other, the two 38-module lists were identical to each other, and the two
shell bootstraps disagreed with everything including themselves. Five of the
seven claimed completeness and none had it:

* ``app.auth.step_up_models`` and ``app.db.oauth_flow_state_models`` appear in
  **none of the seven**. In the running gateway they reach ``Base.metadata``
  transitively — ``app/auth/step_up_dep.py``, ``app/auth/step_up_service.py``
  and ``app/auth/oauth_service.py`` import them, and routers import those — so
  the application looked fine. Alembic and every bootstrap harness import the
  *list* and nothing else, and there the two tables were simply absent: a fresh
  interpreter importing the 39 modules the old ``env.py`` named produces 92
  tables, this manifest produces 94, and the two extra are exactly
  ``step_up_pending`` and ``oauth_flow_state``. ``alembic check`` could not see
  them at all.
* ``app.db.entitlement_models`` was in three of the five near-complete lists
  (``alembic/env.py`` and both ``ci.yml`` blocks) and missing from the other two
  (``MODEL_MODULES`` and ``wp-g02-harness.yml``), as well as from both shell
  bootstraps.
* The two shell bootstraps were far older than they looked: 26 and 27 of the 41
  modules, omitting 15 and 14 respectively — including
  ``app.youtab_chat.orm`` in ``migration_dry_run.sh``, whose own comment called
  it a "mirror" of the two lists it had already fallen behind.

The fix is one list, not seven. It is deliberately an explicit manifest rather
than a filesystem walk:

* importing every module under ``app/`` at runtime would drag in routers,
  provider clients and settings validation — side effects an Alembic run and a
  migration harness must not have;
* an import that fails for an unrelated reason (a missing optional dependency)
  would break migrations rather than one feature;
* "what gets imported into a production process" should be reviewable in a diff,
  not inferred at run time.

The manifest is not trusted to be right. It is *verified* to be right, by checks
that derive their expectations from somewhere else entirely — an AST sweep of the
application tree, the ``op.create_table`` calls in every Alembic revision, and a
real PostgreSQL catalogue. Those live in the tests, so this module stays
importable with nothing but the standard library and the models themselves.

Nothing else may keep a copy. ``scripts/ops/model_registration_audit.py`` is the
structural guard for that rule; it runs on every pull request in the always-on
``CI`` workflow, not behind a path filter.

Adding a model
--------------
Add its module here. ``tests/ops/test_canonical_model_registry.py`` fails until
you do, and names the table.
"""

from __future__ import annotations

import importlib
from typing import Final

#: Every module that declares at least one concrete mapped table.
#:
#: Sorted, unique, and verified against three independent sources. Derived once
#: from an AST sweep of ``services/gateway/app`` and held there by CI — this is
#: the list, and nothing else may keep a second copy.
MODEL_MODULES: Final[tuple[str, ...]] = (
    "app.agents.db_models",
    "app.agents.goal_db_models",
    "app.agents.idempotency",
    "app.agents.project_models",
    "app.agents.session_models",
    "app.agents.session_run_models",
    "app.agents.shared_enforcement.db_models",
    "app.auth.mfa_models",
    "app.auth.oauth_models",
    "app.auth.pending_registration_models",
    "app.auth.step_up_models",
    "app.db.admin_ip_allowlist_models",
    "app.db.agent_call_wallet_models",
    "app.db.apikey_models",
    "app.db.billing_models",
    "app.db.brain_models",
    "app.db.cognitive_agent_models",
    "app.db.cognitive_concept_models",
    "app.db.cognitive_loop_models",
    "app.db.cognitive_memory_models",
    "app.db.cognitive_models",
    "app.db.cognitive_timeline_models",
    "app.db.commerce_models",
    "app.db.commerce_tax_models",
    "app.db.email_models",
    "app.db.email_verify_models",
    "app.db.entitlement_models",
    "app.db.explanation_models",
    "app.db.file_models",
    "app.db.kill_switch_models",
    "app.db.knowledge_models",
    "app.db.learning_adoption_models",
    "app.db.learning_models",
    "app.db.managed_number_models",
    "app.db.mfa_recovery_models",
    "app.db.model_registry_models",
    "app.db.models",
    "app.db.oauth_flow_state_models",
    "app.db.org_models",
    "app.db.plan_models",
    "app.db.provider_credential_models",
    "app.db.provider_models",
    "app.db.release_models",
    "app.db.routing_models",
    "app.db.subscription_models",
    "app.db.superadmin_control_models",
    "app.db.support_models",
    "app.db.training_models",
    "app.db.usage_ledger_models",
    "app.db.usage_models",
    "app.db.user_models",
    "app.db.verifier_models",
    "app.db.verify_fence_models",
    "app.db.voice_models",
    "app.db.voice_preferences_models",
    "app.db.webauthn_models",
    "app.effects.db_models",
    "app.memory.consolidation_engine.models",
    "app.memory.contradiction.models",
    "app.memory.embedding.models",
    "app.memory.models",
    "app.memory_claims.models",
    "app.office.models",
    "app.voice.memory_grant_models",
    "app.youtab_chat.orm",
)


def register_all_models() -> tuple[str, ...]:
    """Import every module in the manifest. Returns what was imported.

    The single entry point. ``alembic/env.py``, ``scripts/ops/bootstrap_schema.py``
    and every workflow schema bootstrap call this and nothing else.

    Deliberately does no verification of its own. A self-check that compares the
    manifest against ``Base.metadata`` using the manifest's own imports is
    circular: a model the manifest omits is absent from both sides. Completeness
    is proved by tests that derive their expectations independently.
    """
    for name in MODEL_MODULES:
        importlib.import_module(name)
    return MODEL_MODULES


__all__ = ["MODEL_MODULES", "register_all_models"]
