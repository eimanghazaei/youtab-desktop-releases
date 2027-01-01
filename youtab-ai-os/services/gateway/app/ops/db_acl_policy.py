"""The declared privilege matrix for the runtime database identity.

One declaration, three consumers
--------------------------------
``db_acl_reconcile`` grants from it, ``db_role_preflight`` verifies against it,
and the PostgreSQL suite proves both agree with a live server. Writing the
matrix twice — once in SQL inside a provisioning script and again in Python
inside a verifier — is how the two drift, and a verifier that has drifted from
the granter reports a state nobody configured.

Closed classification, not a default grant
------------------------------------------
The tempting shape is ``ALTER DEFAULT PRIVILEGES … GRANT SELECT, INSERT,
UPDATE, DELETE ON TABLES TO runtime`` so that a future migration cannot create a
table the runtime is unable to read. It also silently hands DELETE on the
append-only ledger, on immutable published versions, and on the commercial
catalogue — none of which exist yet — to the identity that parses untrusted HTTP
input. Narrowing statements written today cannot fix that, because they can only
narrow objects that already exist.

So the default is **nothing**, and classification is mandatory:

* a relation in :data:`GOVERNED_TABLE_PRIVILEGES` receives exactly that set;
* a relation in :data:`INFRASTRUCTURE_TABLE_PRIVILEGES` receives exactly that set;
* a relation in :data:`APPLICATION_TABLES` receives
  :data:`APPLICATION_PRIVILEGES`, or the narrower set recorded for it in
  :data:`APPLICATION_PRIVILEGE_OVERRIDES`;
* anything else is **unclassified**: nothing is granted and preflight fails.

A migration that adds a table therefore cannot hand the runtime broad DML by
omission. It fails in CI, by name, long before it can fail quietly in
production.

Equality, not sufficiency
-------------------------
Every comparison in :mod:`app.ops.db_role_preflight` is set equality. A grant
the policy does not declare is a finding exactly like a missing one — "the
privileges we wanted are present" says nothing about what else is.

Not yet on main
---------------
Five governed tables arrive with 0048/0049. They are declared here so the
policy is ready, and marked :data:`FUTURE_GOVERNED_TABLES` so their absence at
schema 0047 is expected rather than a finding — and so their *presence* cannot
be claimed as verified while the schema is still 0047.

What this is not
----------------
ACL is one layer. It cannot express "tenant A may not read tenant B's row",
which is per-request authorization and stays in the application, derived from
the server-side session. Nothing here replaces that; see
``docs/ops/PRODUCTION_DB_ROLE_SEPARATION.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# --------------------------------------------------------------- vocabularies

#: Every privilege PostgreSQL can grant on a table, used to prove a declared set
#: is spelled correctly rather than silently ignored by the server.
ALL_TABLE_PRIVILEGES: Final[frozenset[str]] = frozenset(
    {"SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE", "REFERENCES", "TRIGGER"}
)

#: Every privilege PostgreSQL can grant on a sequence.
ALL_SEQUENCE_PRIVILEGES: Final[frozenset[str]] = frozenset({"USAGE", "SELECT", "UPDATE"})

#: Function execution is closed authority. PostgreSQL grants EXECUTE to
#: PUBLIC by default, so an omitted declaration cannot accept that default.
ALL_FUNCTION_PRIVILEGES: Final[frozenset[str]] = frozenset({"EXECUTE"})
EXPECTED_RUNTIME_FUNCTION_PRIVILEGES: Final[frozenset[str]] = frozenset()
EXPECTED_PUBLIC_FUNCTION_PRIVILEGES: Final[frozenset[str]] = frozenset()
FUNCTION_PRIVILEGE_OVERRIDES: Final[dict[str, dict[str, frozenset[str]]]] = {}


def expected_function_privileges(
    identity: str,
    principal: str,
    *,
    extension: str | None = None,
    security_definer: bool = False,
) -> frozenset[str]:
    """Return the complete grant for one canonical function/principal pair."""
    baseline = {
        "runtime": EXPECTED_RUNTIME_FUNCTION_PRIVILEGES,
        "PUBLIC": EXPECTED_PUBLIC_FUNCTION_PRIVILEGES,
    }
    if principal not in baseline:
        raise ValueError(f"unknown function principal {principal!r}")
    if extension is not None:
        if extension not in ALLOWED_PUBLIC_FUNCTION_EXTENSIONS:
            raise ValueError(f"function {identity!r} belongs to undeclared extension {extension!r}")
        if security_definer:
            raise ValueError(
                f"extension function {identity!r} is SECURITY DEFINER; explicit review required"
            )
        if principal == "PUBLIC":
            return ALL_FUNCTION_PRIVILEGES
    return FUNCTION_PRIVILEGE_OVERRIDES.get(identity, {}).get(principal, baseline[principal])


#: Privileges that let the holder destroy or re-shape data rather than change
#: it. The runtime never holds these on any relation, governed or not.
DESTRUCTIVE_PRIVILEGES: Final[frozenset[str]] = frozenset({"TRUNCATE", "TRIGGER", "REFERENCES"})

#: The schema the application lives in. Anything else is unexpected and fails
#: closed rather than being ignored.
APPLICATION_SCHEMA: Final[str] = "public"

# Dedicated Learning mutation authority. This declaration is consumed by the
# provisioner and its independent verifier; keeping one exact matrix prevents
# a broad grant from being accepted merely because the required grants exist.
LEARNING_ADOPTION_ROLE: Final[str] = "youtab_learning_adoption"
LEARNING_ADOPTION_TABLE_PRIVILEGES: Final[dict[str, frozenset[str]]] = {
    "learning_candidates": frozenset({"SELECT"}),
    "learning_evidence": frozenset({"SELECT"}),
    "learning_evaluations": frozenset({"SELECT"}),
    "learning_eligibility_receipts": frozenset({"SELECT"}),
    "learning_contribution_lineage": frozenset({"SELECT"}),
    # Owner-authorized terminal rights lifecycle changes run through the same
    # Gateway-held adoption authority.  Keeping this INSERT out of the
    # evidence-verifier role prevents the signer from minting the rights state
    # that it later certifies while preserving the #676 withdrawal endpoint.
    "learning_rights_events": frozenset({"SELECT", "INSERT"}),
    "learning_adoption_streams": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "learning_adoption_events": frozenset({"SELECT", "INSERT"}),
}

LEARNING_PRODUCER_ROLE: Final[str] = "youtab_learning_producer"
LEARNING_PRODUCER_TABLE_PRIVILEGES: Final[dict[str, frozenset[str]]] = {
    "learning_candidates": frozenset({"SELECT", "INSERT"}),
    "learning_contribution_lineage": frozenset({"SELECT", "INSERT"}),
    "learning_rights_events": frozenset({"SELECT", "INSERT"}),
}

LEARNING_VERIFIER_ROLE: Final[str] = "youtab_learning_verifier"
LEARNING_VERIFIER_TABLE_PRIVILEGES: Final[dict[str, frozenset[str]]] = {
    # The verifier observes producer-owned intake.  It cannot create or alter
    # the object whose obligations it later certifies.
    "learning_candidates": frozenset({"SELECT"}),
    "learning_evidence": frozenset({"SELECT", "INSERT"}),
    "learning_evaluations": frozenset({"SELECT", "INSERT"}),
    "learning_eligibility_receipts": frozenset({"SELECT", "INSERT"}),
    "learning_contribution_lineage": frozenset({"SELECT"}),
    "learning_rights_events": frozenset({"SELECT"}),
}

LEARNING_AUTHORITY_TABLE_PRIVILEGES: Final[dict[str, dict[str, frozenset[str]]]] = {
    LEARNING_ADOPTION_ROLE: LEARNING_ADOPTION_TABLE_PRIVILEGES,
    LEARNING_PRODUCER_ROLE: LEARNING_PRODUCER_TABLE_PRIVILEGES,
    LEARNING_VERIFIER_ROLE: LEARNING_VERIFIER_TABLE_PRIVILEGES,
}
LEARNING_AUTHORITY_ROLES: Final[tuple[str, ...]] = tuple(LEARNING_AUTHORITY_TABLE_PRIVILEGES)

#: Schemas PostgreSQL itself owns; present in every database and not ours.
SYSTEM_SCHEMAS: Final[frozenset[str]] = frozenset({"pg_catalog", "information_schema", "pg_toast"})

#: Extension-owned schemas tolerated in the inventory. ``vector`` installs into
#: ``public`` in this deployment, so the set is empty and any additional schema
#: is a finding — recorded explicitly so that widening it is a visible decision.
ALLOWED_EXTENSION_SCHEMAS: Final[frozenset[str]] = frozenset()

#: Extension-owned functions are vendor authority, not application authority.
#: They may retain PostgreSQL's normal PUBLIC EXECUTE only when the extension
#: is explicitly named here and the function is not SECURITY DEFINER.
ALLOWED_PUBLIC_FUNCTION_EXTENSIONS: Final[frozenset[str]] = frozenset({"vector"})

#: PostgreSQL's dynamic role representing the current database owner. It owns
#: the PostgreSQL 15+ public schema by default and is the explicit database
#: trust root; unlike broad pg_* exclusion, no other predefined role is trusted.
ALLOWED_SCHEMA_CREATOR_ROLES: Final[frozenset[str]] = frozenset({"pg_database_owner"})


# ------------------------------------------------------------ governed tables

#: Tables whose integrity the usage and commerce subsystems depend on. Each
#: entry is the COMPLETE set the runtime may hold.
#:
#: These sets deliberately mirror the database triggers that protect the same
#: rows. ACL and trigger are complementary, not redundant: the trigger survives
#: a mis-grant, the grant survives a dropped trigger, and neither is the single
#: thing standing in the way.
GOVERNED_TABLE_PRIVILEGES: Final[dict[str, frozenset[str]]] = {
    # Published governed versions. Migrations publish them; the runtime reads
    # them to resolve entitlements. Present at 0047.
    "package_entitlement_versions": frozenset({"SELECT"}),
    # --- arriving with 0048/0049 (see FUTURE_GOVERNED_TABLES) ---------------
    # Append-only. The ledger is the record of what was charged; nothing in the
    # product edits or removes a past event, so UPDATE and DELETE are absent and
    # TRUNCATE is unreachable without ownership.
    "usage_ledger_events": frozenset({"SELECT", "INSERT"}),
    # Coordination state. settle/release/fail update the reservation in place;
    # nothing deletes it, because settlement is bound to the row.
    "usage_reservations": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Runtime can read prepaid credit but cannot mint it; only the Owner
    # commerce-admin writer below may append a funding receipt.
    "usage_credit_funding": frozenset({"SELECT"}),
    # Checkout writes a frozen intent; the verified PSP writer inherits these
    # grants, while the trigger rejects changes to frozen purchase authority.
    "simorgh_api_purchases": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # The runtime may show a verified invoice but cannot issue one.
    "simorgh_api_invoices": frozenset({"SELECT"}),
    # Runtime dispatch reads encrypted provider keys; only the stepped-up
    # Superadmin writer may install, rotate or revoke them.
    "provider_credentials": frozenset({"SELECT"}),
    # Immutable published policy versions, same shape as entitlement versions.
    "pricing_policy_versions": frozenset({"SELECT"}),
    # Commercial catalogue. The Admin path publishes and supersedes by writing a
    # new version and closing the old one — it never deletes either.
    "commercial_packages": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "commercial_package_versions": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "commerce_tax_policy_versions": frozenset({"SELECT"}),
    # --- arriving with 0051-0054: the prepaid Agent Call wallet -------------
    # Every one of these holds money or decides what money is owed, so all
    # four are governed rather than ordinary application tables, and none of
    # them grants DELETE. A balance, a ledger row, a tariff version and a
    # debt notice are all things the product may supersede but must never be
    # able to erase — the row that disappears is the one nobody can explain
    # afterwards.
    #
    # Owner-set tariff. UPDATE is needed only to clear `active` on the row
    # being retired; the new price is always a new row, so a settled call can
    # still be re-priced at what it was billed.
    "agent_call_pricing": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # One prepaid balance per tenant, mutated in place by top-ups and charges.
    "agent_call_wallets": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # The ledger. Charges are insert-only. UPDATE exists for one reason: a
    # top-up is written `pending` before the customer is sent to the PSP and
    # settles to `paid` when the webhook is verified, on the same row — that
    # is what makes the payment idempotent by unique constraint.
    "agent_call_wallet_transactions": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Raised when a call outran its credit. UPDATE records that the invoice
    # was sent and that the Owner considers it settled.
    "agent_call_debt_notices": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # ADR-0039 Workspace Authority. Authority history is retained and no table
    # grants DELETE. Events are append-only; outbox delivery updates attempts
    # and publication time without rewriting the correlated event.
    "organization_workspace_authorities": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "workspaces": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "workspace_memberships": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "workspace_invitations": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "workspace_authority_events": frozenset({"SELECT", "INSERT"}),
    "workspace_outbox": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Recovery security state and delivery coordination commit together.  The
    # runtime may advance delivery state but can never erase its evidence.
    "mfa_recovery_notification_outbox": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # WP-11 journal: immutable evidence plus one retained coordination table.
    # Admission evidence is written only by a separately provisioned admission
    # identity.  No such credential is shipped here, so production remains
    # deliberately dormant and the HTTP-facing runtime cannot fabricate proof.
    "effect_intents": frozenset({"SELECT"}),
    "effect_approval_requests": frozenset({"SELECT"}),
    "effect_approval_consumptions": frozenset({"SELECT"}),
    "effect_authority_fences": frozenset({"SELECT"}),
    "effect_attempts": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "effect_receipts": frozenset({"SELECT", "INSERT"}),
    "effect_compensations": frozenset({"SELECT", "INSERT"}),
}

#: Governed tables that do not exist at schema 0047. Their absence is expected;
#: their presence would mean the schema moved and the caller said otherwise.
FUTURE_GOVERNED_TABLES: Final[frozenset[str]] = frozenset(
    {
        "usage_ledger_events",
        "usage_reservations",
        "usage_credit_funding",
        "simorgh_api_purchases",
        "simorgh_api_invoices",
        "pricing_policy_versions",
        "commercial_packages",
        "commercial_package_versions",
        "commerce_tax_policy_versions",
        # 0051-0054, the Agent Call wallet.
        "agent_call_pricing",
        "agent_call_wallets",
        "agent_call_wallet_transactions",
        "agent_call_debt_notices",
        # Durable MFA recovery notification intent arrives with 0081.
        "mfa_recovery_notification_outbox",
        # ORM arrives before the separately reviewed WP-11 migration.
        "effect_intents",
        "effect_approval_requests",
        "effect_approval_consumptions",
        "effect_authority_fences",
        "effect_attempts",
        "effect_receipts",
        "effect_compensations",
    }
)

#: Tables that are not the application's. ``alembic_version`` is owned by the
#: migration identity and stays readable so the runtime can answer "what
#: revision am I on" without being able to claim a revision it is not on.
#:
#: The migrator needs UPDATE here; it holds it through ownership, not through a
#: grant to the runtime, and not through a column-level grant. See
#: :data:`EXPECTED_COLUMN_PRIVILEGES`.
INFRASTRUCTURE_TABLE_PRIVILEGES: Final[dict[str, frozenset[str]]] = {
    "alembic_version": frozenset({"SELECT"}),
}

#: What an ordinary application table grants: what the existing product surface
#: actually issues. Auth deletes sessions and expired tokens, Chat deletes
#: threads and messages, files delete records, OAuth deletes accounts on unlink,
#: billing deletes line items, Superadmin deletes allowlist entries.
APPLICATION_PRIVILEGES: Final[frozenset[str]] = frozenset({"SELECT", "INSERT", "UPDATE", "DELETE"})

#: Per-table narrowing below :data:`APPLICATION_PRIVILEGES`. An entry here is a
#: claim about a table's write paths, so each cites its evidence: an unevidenced
#: claim that removes DELETE from a table the product deletes from is an outage,
#: not a hardening.
APPLICATION_PRIVILEGE_OVERRIDES: Final[dict[str, frozenset[str]]] = {
    # WP-13 Learning adoption separates request-time observation from the
    # dedicated adoption identity enforced by FORCE RLS in migration 0110.
    # The HTTP runtime may resolve and inspect authority, but it receives no
    # stream/event mutation grant and cannot manufacture an adoption event.
    "learning_candidates": frozenset({"SELECT"}),
    "learning_evidence": frozenset({"SELECT"}),
    "learning_evaluations": frozenset({"SELECT"}),
    "learning_eligibility_receipts": frozenset({"SELECT"}),
    "learning_adoption_streams": frozenset({"SELECT"}),
    "learning_adoption_events": frozenset({"SELECT"}),
    "learning_contribution_lineage": frozenset({"SELECT"}),
    "learning_rights_events": frozenset({"SELECT"}),
    # Learning continuation owns only append-only domain state. Scheduling,
    # leases and mutable delivery remain on the canonical Agent queue.
    "learning_continuation_jobs": frozenset({"SELECT", "INSERT"}),
    "learning_continuation_steps": frozenset({"SELECT", "INSERT"}),
    "learning_legacy_quarantine": frozenset(),
    # Legacy pre-tenant Memory has no trustworthy organization scope.  Keeping
    # it durable for migration does not justify exposing it to request traffic.
    "memory_records": frozenset(),
    "memory_compaction_audit": frozenset(),
    "memory_canonical_identity": frozenset(),
    "memory_graph_projection": frozenset(),
    "memory_consolidation_cursor": frozenset(),
    "memory_consolidation_provenance": frozenset(),
    "memory_learning_stage": frozenset(),
    "memory_embedding_reindex_cursor": frozenset(),
    "memory_legacy_backfill_state": frozenset(),
    "memory_legacy_ownership_quarantine": frozenset(),
    # Request code emits an outbox event atomically; only the dedicated worker
    # may inspect, retry, acknowledge, or reconcile delivery state.
    "memory_outbox": frozenset({"INSERT"}),
    # Single-use OAuth flow state. app/auth/oauth_service.py inserts at
    # authorize, selects by lookup_hash, and marks consumed_at with an UPDATE.
    # Nothing deletes it — rows are consumed in place and aged out by
    # expires_at, which is what ix_oauth_flow_state_expires exists for. The rows
    # carry encrypted access and refresh tokens, so a DELETE grant would let a
    # compromised request path destroy the audit trail of a login.
    "oauth_flow_state": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Step-up MFA challenges. app/auth/step_up_service.py inserts, selects FOR
    # UPDATE, and updates status to abandoned/used. Nothing deletes it: the
    # CHECK constraint ck_step_up_pending_used_audited exists precisely so a
    # used challenge stays on the record. This table gates every destructive
    # Superadmin action.
    "step_up_pending": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Append-only audit trail of authentication events. Written, never edited.
    "auth_audit_log": frozenset({"SELECT", "INSERT"}),
    # Append-only memory audit. app/memory writes entries and reads them back.
    "memory_audit": frozenset({"SELECT", "INSERT"}),
    # Append-only Memory authority evidence. Runtime resolves and inserts a
    # decision in the same transaction as the governed effect; database
    # triggers reject mutation or deletion of an established decision.
    "memory_authority_decisions": frozenset({"SELECT", "INSERT"}),
    # ADR-0068 claim substrate. The request runtime only enqueues extraction jobs
    # (INSERT + a bounded backpressure COUNT) and reads ACTIVE claims (SELECT);
    # all claim mutation is done by the memory-maintenance worker role. Least
    # privilege: the runtime holds nothing on the authority/event/provenance/
    # projection/embedding tables.
    "memory_claim_extraction_jobs": frozenset({"SELECT", "INSERT"}),
    "memory_claim_assertions": frozenset({"SELECT"}),
    "memory_semantic_facts": frozenset({"SELECT"}),
    "memory_claim_authority_decisions": frozenset(),
    "memory_claim_supersession_events": frozenset(),
    "memory_claim_lifecycle_events": frozenset(),
    "memory_claim_derivations": frozenset(),
    "memory_claim_projection_outbox": frozenset(),
    # Per-point projection delivery cursor (ADR-0068 blocker 4): maintenance-only,
    # advanced by the projection worker under FOR UPDATE. The runtime holds nothing.
    "memory_claim_projection_state": frozenset(),
    "memory_claim_embedding_jobs": frozenset(),
    # Erasure requests: the source-forget transaction records a durable erasure
    # request (INSERT only); it never reads, updates or deletes one. The
    # maintenance worker holds the propagation authority.
    "memory_claim_erasure_events": frozenset({"INSERT"}),
    # Reflection renewal coordination is durable authority evidence. Runtime
    # claims and advances it in place but may never delete a consumed cursor;
    # retained rows prevent a signed grant from becoming executable again.
    "memory_reflection_grant_consumptions": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Personal Voice Memory authority is retained: issuance inserts, explicit
    # revoke closes the active row, and the realtime resolver only selects.
    # DELETE would make consent history and incident reconstruction disappear.
    "voice_memory_grants": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Append-only spend ledger: one row per engine invocation, written once at
    # the end of the turn and never revised. No UPDATE and no DELETE, and the
    # omission is the point — this table exists because a provider bill could
    # not be reconciled against the database, so a request path that could
    # rewrite or erase a row would reproduce the original problem with better
    # tooling. It deliberately has no FK to the thread either, so deleting a
    # conversation cannot cascade the cost away.
    "youtab_chat_engine_call": frozenset({"SELECT", "INSERT"}),
    # Cognitive run journal (ADR-0038). app/brain/journal.py inserts the row
    # before inference and updates it once with the terminal outcome; nothing
    # deletes it. A DELETE grant would let a request path erase the record of a
    # turn that failed, which is the one record an incident review needs.
    "brain_run": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Append-only cognitive trace. Written through step by step and read back
    # by tests and operators; never edited, never deleted. The uniqueness
    # constraint on (brain_run_id, step_index) is what makes a step immutable,
    # and an UPDATE or DELETE grant would route around it.
    "brain_trace_event": frozenset({"SELECT", "INSERT"}),
    # Append-only corrections that supersede a trace event without editing it.
    # SELECT + INSERT only: a correction is a new immutable row, and the
    # BEFORE UPDATE trigger already refuses in-place edits — an UPDATE or DELETE
    # grant would route around the append-only guarantee this table exists for.
    "brain_trace_correction": frozenset({"SELECT", "INSERT"}),
    # Append-only signed-root pointers. SELECT + INSERT only; the BEFORE UPDATE
    # trigger refuses edits, so an UPDATE/DELETE grant would route around the
    # tamper-evidence this table anchors.
    "brain_ledger_anchor": frozenset({"SELECT", "INSERT"}),
    # PUBLIC signing-key metadata (never a private key). SELECT + INSERT for
    # registration + UPDATE so rotation/revocation can transition the status;
    # no DELETE — a key's history stays verifiable.
    "brain_ledger_signing_key": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Ledger-owned agent-run step events (converged from agent_replay_log).
    # SELECT + INSERT only: the log is append-only and the (run_id, step_idx)
    # unique index is the zombie fence, which is an INSERT that must fail on a
    # duplicate — not an UPDATE. No code path edits or deletes a run event, so
    # an UPDATE/DELETE grant would only route around the append-only fence. This
    # is narrower than the SELECT/INSERT/UPDATE/DELETE the retired
    # agent_replay_log carried as a plain application table; no exercised path
    # is lost, only unused write authority the fence never wanted.
    "brain_agent_run_event": frozenset({"SELECT", "INSERT"}),
    # Durable Agent goal coordination is mutable but retained. Attempts,
    # checkpoints and verifier decisions are append-only evidence; a request
    # path may neither rewrite nor erase them.
    "agent_goal_runs": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "agent_goal_attempts": frozenset({"SELECT", "INSERT"}),
    "agent_goal_checkpoints": frozenset({"SELECT", "INSERT"}),
    "agent_goal_evidence": frozenset({"SELECT", "INSERT"}),
    # Pre-effect reconciliation and continuation delivery are retained mutable
    # coordination journals. Runtime advances their state but may never erase
    # the evidence needed after worker death.
    "agent_goal_iteration_work": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "agent_goal_queue": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Resumable migration coordination advances in place; ambiguous ownership
    # evidence is append-only. Neither runtime path may erase migration truth.
    "approval_decision": frozenset({"SELECT", "INSERT"}),
    "loop_checkpoint": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # WP-13 knowledge fabric. Domains + grants are mutable metadata (lifecycle,
    # cursor, revoke) but never row-deleted, so no DELETE. Graph nodes are
    # append-only claims (a conflict is a new claim_version, never an UPDATE);
    # DELETE exists only for domain deletion/retention/export. Edges likewise.
    "knowledge_domain": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "knowledge_sharing_grant": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "knowledge_graph_node": frozenset({"SELECT", "INSERT", "DELETE"}),
    "knowledge_graph_edge": frozenset({"SELECT", "INSERT", "DELETE"}),
    # WP-13E sync ledger is idempotent + retry-bearing (state/retry_count/cursor
    # advance in place), so UPDATE but never row-delete. WP-13F audit is strictly
    # append-only: SELECT + INSERT, no UPDATE, no DELETE — the trail is immutable.
    "knowledge_sync_event": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "knowledge_audit_event": frozenset({"SELECT", "INSERT"}),
    # Verifier Mesh (V2 #5): a fused verdict is immutable evidence — append-only,
    # SELECT + INSERT, never UPDATE or DELETE.
    "cognitive_verifier_verdict": frozenset({"SELECT", "INSERT"}),
    # VERIFY-phase fence (V2 #5): authoritative lease/verdict state, updated in
    # place under SELECT..FOR UPDATE, so SELECT + INSERT + UPDATE (never DELETE).
    "verify_phase_fence": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Emergency authority is a retained singleton. Runtime may observe and
    # atomically flip it, but must never create a replacement row or delete the
    # control entirely; a missing row denies WP-11 effect dispatch.
    "platform_kill_switch": frozenset({"SELECT", "UPDATE"}),
}

#: The closed enumeration of ordinary application tables, as declared by the ORM
#: at schema 0047. ``tests/ops/test_db_acl_policy.py`` compares this against the
#: canonical model registry merged in PR #215, so a new model cannot land
#: without being classified here — deliberately, by a human, in a diff.
APPLICATION_TABLES: Final[frozenset[str]] = frozenset(
    {
        "agent_call_tasks",
        "agent_definition_retirement",
        "agent_definitions",
        "agent_goal_attempts",
        "agent_goal_checkpoints",
        "agent_goal_evidence",
        "agent_goal_iteration_work",
        "agent_goal_queue",
        "agent_goal_runs",
        "agent_projects",
        "agent_role_definition",
        "agent_run_idempotency",
        "agent_runs",
        "agent_session_runs",
        "agent_sessions",
        "agent_tool_registry",
        "api_keys",
        "approval_decision",
        "auth_audit_log",
        "brain_agent_run_event",
        "brain_ledger_anchor",
        "brain_ledger_signing_key",
        "brain_run",
        "brain_trace_correction",
        "brain_trace_event",
        "cognitive_layer_flags",
        "cognitive_verifier_verdict",
        "verify_phase_fence",
        "company_phone_numbers",
        "concept_decision_pattern",
        "concept_goal",
        "concept_trust_score",
        "country_channel_capabilities",
        "datasets",
        "email_bounces",
        "email_logs",
        "email_messages",
        "email_verifications",
        "failure_signature_stub",
        "feedback_samples",
        "file_records",
        "invoice_items",
        "invoices",
        "knowledge_audit_event",
        "knowledge_domain",
        "knowledge_graph_edge",
        "knowledge_graph_node",
        "knowledge_sharing_grant",
        "knowledge_sync_event",
        "learning_adoption_events",
        "learning_adoption_streams",
        "learning_candidates",
        "learning_contribution_lineage",
        "learning_continuation_jobs",
        "learning_continuation_steps",
        "learning_eligibility_receipts",
        "learning_evaluations",
        "learning_evidence",
        "learning_legacy_quarantine",
        "learning_rights_events",
        "loop_checkpoint",
        "managed_number_assignments",
        "managed_phone_numbers",
        "memory_artifact",
        "memory_audit",
        "memory_authority_decisions",
        # ADR-0068 structured memory claims (principal-scoped RLS in migration 0117).
        "memory_claim_assertions",
        "memory_claim_authority_decisions",
        "memory_claim_derivations",
        "memory_claim_embedding_jobs",
        "memory_claim_erasure_events",
        "memory_claim_extraction_jobs",
        "memory_claim_lifecycle_events",
        "memory_claim_projection_outbox",
        "memory_claim_projection_state",
        "memory_claim_supersession_events",
        "memory_semantic_facts",
        "memory_compaction_audit",
        "memory_canonical_identity",
        "memory_consolidation_cursor",
        "memory_consolidation_provenance",
        "memory_embedding_identity",
        "memory_embedding_reindex_cursor",
        "memory_emotional_contextual",
        "memory_engineering",
        "memory_entities",
        "memory_episodic",
        "memory_graph_projection",
        "memory_learning_stage",
        "memory_legacy_backfill_state",
        "memory_legacy_ownership_quarantine",
        "memory_lineage_edge",
        "memory_outbox",
        "memory_preference",
        "memory_procedural",
        "memory_project_assignment",
        "memory_records",
        "memory_reflection_link",
        "memory_reflection_grant_consumptions",
        "memory_reflective",
        "memory_relational_evolution",
        "memory_semantic",
        "memory_short_term",
        "memory_supersession",
        "memory_temporal",
        "mfa_recovery_requests",
        "mfa_step_up_grants",
        "model_records",
        "model_versions",
        "oauth_accounts",
        "oauth_flow_state",
        "organizations",
        "otp_codes",
        "password_reset_tokens",
        "pending_registrations",
        "phone_verification_attempts",
        "plans",
        "platform_kill_switch",
        "products",
        "provider_health_events",
        "provider_records",
        "recovery_strategy_stub",
        "regression_signature_stub",
        "release_records",
        "shared_enforcement_counters",
        "step_up_pending",
        "subscriptions",
        "super_admin_ip_allowlist",
        "superadmin_control_records",
        "support_replies",
        "support_tickets",
        "tenant_channel_preferences",
        "timeline_deadline",
        "timeline_event",
        "timeline_unresolved_item",
        "training_jobs",
        "usage_records",
        "user_mfa_totp",
        "user_recovery_codes",
        "user_sessions",
        "user_webauthn_credentials",
        "users",
        "verified_phone_numbers",
        "voice_call_events",
        "voice_calls",
        "voice_memory_grants",
        "voice_preferences",
        "webauthn_challenges",
        "youtab_chat_engine_call",
        "youtab_chat_lifecycle_event",
        "youtab_chat_message",
        "youtab_chat_message_file",
        "youtab_chat_stream_event",
        "youtab_chat_thread",
    }
)

# Every Memory table must have an explicit database-isolation disposition.
# This is intentionally separate from the grant inventory: a CRUD grant can be
# safe behind FORCE RLS, while a table without trustworthy ownership must be
# denied to request traffic entirely.  The model-registry test keeps this list
# closed when the Memory schema grows.
MEMORY_RUNTIME_ISOLATION_DISPOSITIONS: Final[dict[str, str]] = {
    "memory_artifact": "parent_rls",
    "memory_audit": "authority_parent_rls",
    "memory_authority_decisions": "principal_workspace_rls_0096",
    "memory_claim_assertions": "principal_rls_0117",
    "memory_claim_authority_decisions": "principal_rls_0117",
    "memory_claim_derivations": "principal_rls_0117",
    "memory_claim_embedding_jobs": "principal_rls_0117",
    "memory_claim_erasure_events": "principal_rls_0117",
    "memory_claim_extraction_jobs": "principal_rls_0117",
    "memory_claim_lifecycle_events": "principal_rls_0117",
    "memory_claim_projection_outbox": "principal_rls_0117",
    "memory_claim_projection_state": "principal_rls_0117",
    "memory_claim_supersession_events": "principal_rls_0117",
    "memory_semantic_facts": "principal_rls_0117",
    "memory_compaction_audit": "maintenance_only",
    "memory_canonical_identity": "maintenance_only_global_uniqueness_authority",
    "memory_consolidation_cursor": "maintenance_only",
    "memory_consolidation_provenance": "maintenance_only",
    "memory_embedding_identity": "parent_rls",
    "memory_embedding_reindex_cursor": "maintenance_only",
    "memory_emotional_contextual": "direct_rls",
    "memory_engineering": "parent_rls",
    "memory_entities": "semantic_parent_rls",
    "memory_episodic": "canonical_rls_0096",
    "memory_graph_projection": "maintenance_only",
    "memory_learning_stage": "maintenance_only",
    "memory_legacy_backfill_state": "maintenance_only",
    "memory_legacy_ownership_quarantine": "maintenance_only",
    "memory_lineage_edge": "two_parent_rls",
    "memory_outbox": "authority_parent_rls_runtime_insert_only",
    "memory_preference": "direct_rls",
    "memory_procedural": "canonical_rls_0096",
    "memory_project_assignment": "parent_rls",
    "memory_records": "runtime_denied",
    "memory_reflection_grant_consumptions": "direct_rls",
    "memory_reflection_link": "two_parent_rls",
    "memory_reflective": "canonical_rls_0096",
    "memory_relational_evolution": "two_entity_rls",
    "memory_semantic": "canonical_rls_0096",
    "memory_short_term": "canonical_rls_0096",
    "memory_supersession": "direct_rls",
    "memory_temporal": "parent_rls",
}

#: Column-level grants the runtime is expected to hold, per relation.
#:
#: Empty, everywhere, and asserted as empty rather than left unexamined. A
#: column grant is invisible to a table-level ACL check, so a privilege granted
#: on one column of one table would otherwise never be seen. ``alembic_version``
#: is listed in :data:`COLUMN_AUDITED_RELATIONS` explicitly: the migrator needs
#: UPDATE on it and holds that through ownership, so a column-level UPDATE grant
#: to the runtime is a finding, not a requirement.
EXPECTED_COLUMN_PRIVILEGES: Final[dict[str, dict[str, frozenset[str]]]] = {}

#: Relations whose column ACLs are inspected: every classified relation, plus
#: the infrastructure table by name so its coverage cannot be lost to a refactor
#: of the classification sets.
COLUMN_AUDITED_RELATIONS: Final[frozenset[str]] = frozenset(
    APPLICATION_TABLES | set(GOVERNED_TABLE_PRIVILEGES) | set(INFRASTRUCTURE_TABLE_PRIVILEGES)
)


# ------------------------------------------------------- non-relation policy

#: Database-level privileges the runtime holds. CONNECT only: TEMPORARY allows
#: temp-table creation, which is object creation, and CREATE would allow new
#: schemas.
EXPECTED_DATABASE_PRIVILEGES: Final[frozenset[str]] = frozenset({"CONNECT"})

#: Schema-level privileges the runtime holds on ``public``. USAGE only —
#: CREATE would let the runtime add objects it would then own.
EXPECTED_SCHEMA_PRIVILEGES: Final[frozenset[str]] = frozenset({"USAGE"})

#: The migration identity's privileges: exactly what a controlled Alembic run
#: needs and nothing else. CREATE on the schema is the migration privilege;
#: ownership of the relations is what lets it ALTER and DROP them. It is not a
#: superuser and holds no database-level CREATE, so it cannot add a schema the
#: policy would then not classify.
EXPECTED_MIGRATOR_DATABASE_PRIVILEGES: Final[frozenset[str]] = frozenset({"CONNECT"})
EXPECTED_MIGRATOR_SCHEMA_PRIVILEGES: Final[frozenset[str]] = frozenset({"USAGE", "CREATE"})

#: Attributes the migration identity must not have either. It runs DDL, which
#: is dangerous enough; it must not be able to create roles or bypass RLS.
FORBIDDEN_MIGRATOR_ROLE_ATTRIBUTES: Final[frozenset[str]] = frozenset(
    {"rolsuper", "rolcreatedb", "rolcreaterole", "rolreplication", "rolbypassrls"}
)

#: Sequence privileges for a sequence attached to a table the runtime may INSERT
#: into. ``nextval`` needs USAGE; ``currval``/``lastval`` need SELECT. UPDATE
#: would allow ``setval``, which rewrites the sequence position.
EXPECTED_SEQUENCE_PRIVILEGES: Final[frozenset[str]] = frozenset({"USAGE", "SELECT"})

#: PUBLIC must hold nothing on the database or the application schema. A grant
#: to PUBLIC reaches every role, including the runtime, and is invisible to a
#: check that only looks at grants naming the runtime.
EXPECTED_PUBLIC_DATABASE_PRIVILEGES: Final[frozenset[str]] = frozenset()
EXPECTED_PUBLIC_SCHEMA_PRIVILEGES: Final[frozenset[str]] = frozenset()

#: Roles the runtime may be a member of. Empty: membership is inheritance, and
#: inherited privileges are privileges. In particular the runtime is never a
#: member of the migration role.
EXPECTED_RUNTIME_ROLE_MEMBERSHIPS: Final[frozenset[str]] = frozenset()

# Dedicated non-request Memory worker. This is a fixed database identity because
# migration 0095 names it in an exact-role RLS policy; membership is forbidden,
# so neither runtime nor migrator can inherit its policy branch.
MEMORY_MAINTENANCE_ROLE: Final[str] = "youtab_memory_maintenance"
MEMORY_MAINTENANCE_TABLE_PRIVILEGES: Final[dict[str, frozenset[str]]] = {
    "memory_records": frozenset({"SELECT"}),
    "memory_episodic": frozenset({"SELECT", "UPDATE"}),
    "memory_reflective": frozenset({"SELECT", "UPDATE"}),
    "memory_short_term": frozenset({"SELECT"}),
    "memory_authority_decisions": frozenset({"SELECT"}),
    "memory_outbox": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_audit": frozenset({"SELECT", "INSERT"}),
    # ADR-0068: the claim worker role claims/finalizes jobs and writes the
    # assertions, provenance, authority, events and projection/embedding intents.
    "memory_claim_extraction_jobs": frozenset({"SELECT", "UPDATE"}),
    "memory_claim_assertions": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # UPDATE (not DELETE): provenance-aware semantic-fact GC *tombstones in place* a
    # fact whose last valid provenance disappeared on erasure — it redacts the
    # de-identified content rather than hard-deleting, so no maintenance role gains
    # DELETE beyond the one rebuildable graph projection (app/memory_claims/erasure.py).
    "memory_semantic_facts": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_claim_authority_decisions": frozenset({"SELECT", "INSERT"}),
    "memory_claim_supersession_events": frozenset({"SELECT", "INSERT"}),
    "memory_claim_lifecycle_events": frozenset({"SELECT", "INSERT"}),
    "memory_claim_derivations": frozenset({"SELECT", "INSERT"}),
    "memory_claim_projection_outbox": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Per-point projection delivery cursor. The worker creates, locks, and
    # advances it, so reconciliation must preserve this exact authority.
    "memory_claim_projection_state": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_claim_embedding_jobs": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Erasure propagation: the worker leases a PENDING event and advances it
    # (SELECT + UPDATE); it never inserts one — the runtime records the request.
    "memory_claim_erasure_events": frozenset({"SELECT", "UPDATE"}),
    "memory_compaction_audit": frozenset({"SELECT", "INSERT"}),
    "memory_canonical_identity": frozenset({"SELECT"}),
    "memory_embedding_reindex_cursor": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_legacy_backfill_state": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_legacy_ownership_quarantine": frozenset({"SELECT", "INSERT"}),
    "memory_entities": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_semantic": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_procedural": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_consolidation_provenance": frozenset({"SELECT", "INSERT"}),
    "memory_consolidation_cursor": frozenset({"SELECT", "INSERT", "UPDATE"}),
    "memory_learning_stage": frozenset({"SELECT", "INSERT", "UPDATE"}),
    # Rebuildable derived projection: the outbox worker replaces one exact
    # authority partition by deleting stale rows before inserting current
    # canonical state. This DELETE does not reach canonical Memory tables.
    "memory_graph_projection": frozenset({"SELECT", "INSERT", "DELETE"}),
    "workspaces": frozenset({"SELECT"}),
    "workspace_memberships": frozenset({"SELECT"}),
}
MEMORY_MAINTENANCE_SEQUENCE_TABLES: Final[frozenset[str]] = frozenset(
    {
        "memory_audit",
        "memory_outbox",
        "memory_learning_stage",
        # ADR-0068 projection outbox has an autoincrement id the worker inserts.
        "memory_claim_projection_outbox",
    }
)

#: Role attributes the runtime must NOT have. Checked by name so a future
#: PostgreSQL attribute cannot be missed silently — the preflight also asserts
#: this set is exactly the set of attributes it knows how to read.
FORBIDDEN_RUNTIME_ROLE_ATTRIBUTES: Final[frozenset[str]] = frozenset(
    {
        "rolsuper",
        "rolcreatedb",
        "rolcreaterole",
        "rolreplication",
        "rolbypassrls",
    }
)

#: Role attributes the runtime must have.
REQUIRED_RUNTIME_ROLE_ATTRIBUTES: Final[frozenset[str]] = frozenset({"rolcanlogin"})

#: The commerce-admin identity — the Superadmin publish path's privileged writer.
#: It is a MEMBER of the runtime role (one-way inheritance, so it holds every
#: runtime table/schema/database grant without duplicating the matrix) plus
#: exactly the governed write below. The runtime cannot reach it: membership is
#: the OTHER direction, and a runtime that could mint entitlements is the very
#: thing the runtime's SELECT-only grant exists to prevent.
COMMERCE_ADMIN_TABLE_PRIVILEGES: Final[dict[str, frozenset[str]]] = {
    "usage_credit_funding": frozenset({"INSERT"}),
    "simorgh_api_invoices": frozenset({"INSERT"}),
    "provider_credentials": frozenset({"INSERT", "UPDATE", "DELETE"}),
    "package_entitlement_versions": frozenset({"INSERT"}),
    # Owner pricing publication appends a policy and closes only the active
    # policy's effective window; immutable config fields remain trigger-guarded.
    "pricing_policy_versions": frozenset({"INSERT", "UPDATE"}),
    "commerce_tax_policy_versions": frozenset({"INSERT", "UPDATE"}),
}

#: Role attributes the commerce-admin identity must NOT have — the runtime's,
#: because it is just the runtime plus one INSERT.
FORBIDDEN_COMMERCE_ADMIN_ROLE_ATTRIBUTES: Final[frozenset[str]] = FORBIDDEN_RUNTIME_ROLE_ATTRIBUTES

#: The commerce-admin identity must log in, and — unlike the runtime, which is a
#: member of nothing — it must inherit the runtime role's privileges.
REQUIRED_COMMERCE_ADMIN_ROLE_ATTRIBUTES: Final[frozenset[str]] = (
    REQUIRED_RUNTIME_ROLE_ATTRIBUTES | {"rolinherit"}
)

#: PostgreSQL 16 membership edges carry independent options. Commerce-admin
#: inherits runtime grants, may assume the lower-privilege runtime identity, and
#: may never delegate that membership.
EXPECTED_COMMERCE_ADMIN_RUNTIME_MEMBERSHIP_OPTIONS: Final[dict[str, bool]] = {
    "inherit": True,
    "set": True,
    "admin": False,
}

#: Relation kinds the policy understands. Anything else in the application
#: schema is unclassified and fails closed: a materialized view or a foreign
#: table nobody classified is a relation the runtime's access to is unknown.
KNOWN_RELATION_KINDS: Final[dict[str, str]] = {
    "r": "ordinary table",
    "p": "partitioned table",
    "v": "view",
    "m": "materialized view",
    "f": "foreign table",
    "S": "sequence",
    "i": "index",
    "I": "partitioned index",
    "t": "TOAST table",
    "c": "composite type",
}

#: Kinds that carry table-style ACLs and therefore must be classified.
ACL_BEARING_TABLE_KINDS: Final[frozenset[str]] = frozenset({"r", "p", "v", "m", "f"})

#: Kinds that carry no ACL of their own and are not classified.
NON_ACL_KINDS: Final[frozenset[str]] = frozenset({"i", "I", "t", "c"})


# --------------------------------------------------------------- decisions


@dataclass(frozen=True)
class Classification:
    """What the policy says about one relation."""

    relation: str
    kind: str
    category: str
    privileges: frozenset[str]
    reason: str

    @property
    def classified(self) -> bool:
        return self.category != "unclassified"


def classify_table(relation: str, kind: str = "r") -> Classification:
    """Classify one ACL-bearing relation. Unknown means unclassified, not empty.

    The order matters: governed and infrastructure sets win over the ordinary
    application set, so adding a governed table to ``APPLICATION_TABLES`` by
    accident cannot widen it.
    """
    if kind not in ACL_BEARING_TABLE_KINDS:
        return Classification(
            relation,
            kind,
            "unclassified",
            frozenset(),
            f"relation kind {kind!r} ({KNOWN_RELATION_KINDS.get(kind, 'unknown')}) carries "
            "table ACLs but the policy classifies no relation of that kind",
        )
    if relation in GOVERNED_TABLE_PRIVILEGES:
        return Classification(
            relation,
            kind,
            "governed",
            GOVERNED_TABLE_PRIVILEGES[relation],
            "governed relation: the declared set is the complete set",
        )
    if relation in INFRASTRUCTURE_TABLE_PRIVILEGES:
        return Classification(
            relation,
            kind,
            "infrastructure",
            INFRASTRUCTURE_TABLE_PRIVILEGES[relation],
            "infrastructure relation owned by the migration identity",
        )
    if relation in APPLICATION_TABLES:
        privileges = APPLICATION_PRIVILEGE_OVERRIDES.get(relation, APPLICATION_PRIVILEGES)
        reason = (
            "application relation, narrowed by APPLICATION_PRIVILEGE_OVERRIDES"
            if relation in APPLICATION_PRIVILEGE_OVERRIDES
            else "application relation"
        )
        return Classification(relation, kind, "application", privileges, reason)
    return Classification(
        relation,
        kind,
        "unclassified",
        frozenset(),
        "not in GOVERNED_TABLE_PRIVILEGES, INFRASTRUCTURE_TABLE_PRIVILEGES or "
        "APPLICATION_TABLES; classify it in app/ops/db_acl_policy.py",
    )


def expected_sequence_privileges(owning_table: str | None) -> frozenset[str]:
    """A sequence is reachable only if its table is insertable.

    A sequence attached to a read-only governed table would otherwise hand the
    runtime ``nextval`` on a table it cannot write, which is a privilege with no
    corresponding use.
    """
    if owning_table is None:
        return frozenset()
    classification = classify_table(owning_table)
    if not classification.classified:
        return frozenset()
    if "INSERT" not in classification.privileges:
        return frozenset()
    return EXPECTED_SEQUENCE_PRIVILEGES


def declared_relations() -> frozenset[str]:
    """Every relation name the policy has an opinion about."""
    return frozenset(
        set(APPLICATION_TABLES)
        | set(GOVERNED_TABLE_PRIVILEGES)
        | set(INFRASTRUCTURE_TABLE_PRIVILEGES)
    )


def expected_present_relations() -> frozenset[str]:
    """What must exist at schema 0047. Future governed tables are excluded."""
    return frozenset(declared_relations() - FUTURE_GOVERNED_TABLES)


def policy_self_check() -> list[str]:
    """Problems in the declaration itself. Empty means the policy is coherent.

    Run before the policy is used to grant anything: a typo in a privilege name
    is accepted silently by ``frozenset`` and then produces a GRANT the server
    rejects, or worse, a comparison that never matches.
    """
    problems: list[str] = []

    for name, privileges in {
        **GOVERNED_TABLE_PRIVILEGES,
        **INFRASTRUCTURE_TABLE_PRIVILEGES,
    }.items():
        unknown = privileges - ALL_TABLE_PRIVILEGES
        if unknown:
            problems.append(f"{name}: unknown table privilege(s) {sorted(unknown)}")
        destructive = privileges & DESTRUCTIVE_PRIVILEGES
        if destructive:
            problems.append(f"{name}: governed relations may not hold {sorted(destructive)}")

    for name, privileges in COMMERCE_ADMIN_TABLE_PRIVILEGES.items():
        if name not in GOVERNED_TABLE_PRIVILEGES:
            problems.append(
                f"{name}: commerce-admin delta for a relation the policy does not classify"
            )
        unknown = privileges - ALL_TABLE_PRIVILEGES
        if unknown:
            problems.append(f"{name}: unknown commerce-admin privilege(s) {sorted(unknown)}")
        if privileges & DESTRUCTIVE_PRIVILEGES:
            problems.append(
                f"{name}: the commerce-admin delta may not hold {sorted(privileges & DESTRUCTIVE_PRIVILEGES)}"
            )
        if not privileges:
            problems.append(f"{name}: the commerce-admin delta is empty (nothing to grant)")

    for name, privileges in MEMORY_MAINTENANCE_TABLE_PRIVILEGES.items():
        if name not in declared_relations():
            problems.append(f"{name}: Memory-maintenance grant targets an unclassified relation")
        if not privileges <= ALL_TABLE_PRIVILEGES or privileges & DESTRUCTIVE_PRIVILEGES:
            problems.append(f"{name}: invalid Memory-maintenance privileges {sorted(privileges)}")

    for name, privileges in APPLICATION_PRIVILEGE_OVERRIDES.items():
        if name not in APPLICATION_TABLES:
            problems.append(f"{name}: override for a relation that is not an application table")
        if not privileges <= APPLICATION_PRIVILEGES:
            problems.append(
                f"{name}: override {sorted(privileges)} widens beyond APPLICATION_PRIVILEGES"
            )

    overlap = set(APPLICATION_TABLES) & set(GOVERNED_TABLE_PRIVILEGES)
    if overlap:
        problems.append(f"relations classified twice: {sorted(overlap)}")
    overlap = set(APPLICATION_TABLES) & set(INFRASTRUCTURE_TABLE_PRIVILEGES)
    if overlap:
        problems.append(f"relations classified twice: {sorted(overlap)}")

    if not set(GOVERNED_TABLE_PRIVILEGES) >= FUTURE_GOVERNED_TABLES:
        problems.append("FUTURE_GOVERNED_TABLES names a relation the policy does not classify")

    if APPLICATION_PRIVILEGES & DESTRUCTIVE_PRIVILEGES:
        problems.append("APPLICATION_PRIVILEGES includes a destructive privilege")

    if not EXPECTED_SEQUENCE_PRIVILEGES <= ALL_SEQUENCE_PRIVILEGES:
        problems.append("EXPECTED_SEQUENCE_PRIVILEGES contains an unknown sequence privilege")

    if set(EXPECTED_COMMERCE_ADMIN_RUNTIME_MEMBERSHIP_OPTIONS) != {
        "inherit",
        "set",
        "admin",
    }:
        problems.append("commerce-admin membership options do not declare the complete edge")
    if not EXPECTED_COMMERCE_ADMIN_RUNTIME_MEMBERSHIP_OPTIONS.get("inherit", False):
        problems.append("commerce-admin must inherit runtime privileges")
    if EXPECTED_COMMERCE_ADMIN_RUNTIME_MEMBERSHIP_OPTIONS.get("admin", True):
        problems.append("commerce-admin may not delegate runtime membership")

    for identity, grants in FUNCTION_PRIVILEGE_OVERRIDES.items():
        unknown_principals = set(grants) - {"runtime", "PUBLIC"}
        if unknown_principals:
            problems.append(
                f"function {identity!r} declares unknown principal(s) "
                f"{sorted(unknown_principals)}"
            )
        for principal, privileges in grants.items():
            if not privileges <= ALL_FUNCTION_PRIVILEGES:
                problems.append(
                    f"function {identity!r} principal {principal!r} contains an unknown privilege"
                )

    if EXPECTED_COLUMN_PRIVILEGES:
        problems.append(
            "EXPECTED_COLUMN_PRIVILEGES is non-empty; a column-level grant needs a recorded "
            "reason and a matching reconciliation step before it can be declared"
        )

    if ACL_BEARING_TABLE_KINDS & NON_ACL_KINDS:
        problems.append("a relation kind is both ACL-bearing and non-ACL")

    return problems


__all__ = [
    "ACL_BEARING_TABLE_KINDS",
    "ALLOWED_EXTENSION_SCHEMAS",
    "ALLOWED_PUBLIC_FUNCTION_EXTENSIONS",
    "ALLOWED_SCHEMA_CREATOR_ROLES",
    "ALL_FUNCTION_PRIVILEGES",
    "ALL_SEQUENCE_PRIVILEGES",
    "ALL_TABLE_PRIVILEGES",
    "APPLICATION_PRIVILEGES",
    "APPLICATION_PRIVILEGE_OVERRIDES",
    "APPLICATION_SCHEMA",
    "APPLICATION_TABLES",
    "COLUMN_AUDITED_RELATIONS",
    "COMMERCE_ADMIN_TABLE_PRIVILEGES",
    "DESTRUCTIVE_PRIVILEGES",
    "EXPECTED_COLUMN_PRIVILEGES",
    "EXPECTED_COMMERCE_ADMIN_RUNTIME_MEMBERSHIP_OPTIONS",
    "EXPECTED_DATABASE_PRIVILEGES",
    "EXPECTED_MIGRATOR_DATABASE_PRIVILEGES",
    "EXPECTED_MIGRATOR_SCHEMA_PRIVILEGES",
    "EXPECTED_PUBLIC_DATABASE_PRIVILEGES",
    "EXPECTED_PUBLIC_FUNCTION_PRIVILEGES",
    "EXPECTED_PUBLIC_SCHEMA_PRIVILEGES",
    "EXPECTED_RUNTIME_FUNCTION_PRIVILEGES",
    "EXPECTED_RUNTIME_ROLE_MEMBERSHIPS",
    "EXPECTED_SCHEMA_PRIVILEGES",
    "EXPECTED_SEQUENCE_PRIVILEGES",
    "FORBIDDEN_COMMERCE_ADMIN_ROLE_ATTRIBUTES",
    "FORBIDDEN_MIGRATOR_ROLE_ATTRIBUTES",
    "FORBIDDEN_RUNTIME_ROLE_ATTRIBUTES",
    "FUNCTION_PRIVILEGE_OVERRIDES",
    "FUTURE_GOVERNED_TABLES",
    "GOVERNED_TABLE_PRIVILEGES",
    "INFRASTRUCTURE_TABLE_PRIVILEGES",
    "KNOWN_RELATION_KINDS",
    "MEMORY_MAINTENANCE_ROLE",
    "MEMORY_MAINTENANCE_SEQUENCE_TABLES",
    "MEMORY_MAINTENANCE_TABLE_PRIVILEGES",
    "NON_ACL_KINDS",
    "REQUIRED_COMMERCE_ADMIN_ROLE_ATTRIBUTES",
    "REQUIRED_RUNTIME_ROLE_ATTRIBUTES",
    "SYSTEM_SCHEMAS",
    "Classification",
    "classify_table",
    "declared_relations",
    "expected_function_privileges",
    "expected_present_relations",
    "expected_sequence_privileges",
    "policy_self_check",
]
