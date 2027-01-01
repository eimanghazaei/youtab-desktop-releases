"""move every account out of the shared signup tenant and into its own

Revision ID: 0058_per_account_tenants
Revises: 0057_agent_call_invoice_numbers

Every self-signup landed in one tenant, ``_public``. Tenant is the scope
almost everything else is keyed on — memory, files, calls, phone numbers,
wallets — so one shared tenant means every isolation check written as "same
org" separates nobody. The wallet had exactly that bug, and it was only found
because two customers were visibly sharing a balance. The same shape was
waiting in every other table keyed on ``org_id`` alone.

``0056`` split the wallet per customer. This does the same one level up, for
the scope the wallet sits inside.

What moves, and what deliberately does not
------------------------------------------
Twenty-two tables carry both a tenant column and a ``user_id``. Every row in
those is attributable: it says whose it is, so it moves with its owner.

Thirty-four carry a tenant and no ``user_id``. Nothing in those rows says
which of the tenant's customers they belong to, and guessing is the one
outcome worse than leaving them: assigning one customer's memory, invoice or
phone number to another is a data breach performed by a migration. Those are
counted and reported, and anything found is left exactly where it is for a
human to place.

``voice_call_events`` is the exception in that second group — it has no
``user_id``, but it has ``call_id``, and the call it belongs to does. It is
moved through its parent, because that is a fact and not a guess.

Why ``_public`` still exists afterwards
---------------------------------------
It stops being where accounts live; it does not stop existing. Registration
writes audit rows before an account exists — ``registration_started``, a
failed OTP — and those genuinely belong to nobody yet. They stay in the
signup holding tenant, which is what it was always meant to be.

Reversibility
-------------
``downgrade`` puts every moved row back. The mapping is derivable — a personal
tenant is ``org_`` followed by the account's own id — so the reverse needs no
stored bookkeeping and cannot drift from what the forward pass did.
"""

from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

revision = "0058_per_account_tenants"
down_revision = "0057_agent_call_invoice_numbers"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.runtime.migration")

SHARED = "_public"
PREFIX = "org_"

#: (table, tenant column). Every one of these also has ``user_id``, which is
#: what makes the move a fact rather than an assumption. Listed explicitly
#: rather than discovered by reflection: a migration that decides at runtime
#: which tables to rewrite does something different on every database it meets,
#: and this one rewrites the tenant of rows holding money.
ATTRIBUTABLE = (
    ("agent_call_debt_notices", "org_id"),
    ("agent_call_tasks", "org_id"),
    ("agent_call_wallet_transactions", "org_id"),
    ("agent_call_wallets", "org_id"),
    ("api_keys", "org_id"),
    ("auth_audit_log", "org_id"),
    ("concept_decision_pattern", "tenant_id"),
    ("concept_goal", "tenant_id"),
    ("concept_trust_score", "tenant_id"),
    ("email_verifications", "org_id"),
    ("feedback_samples", "org_id"),
    ("file_records", "org_id"),
    ("managed_number_assignments", "tenant_id"),
    ("memory_emotional_contextual", "tenant_id"),
    ("memory_preference", "tenant_id"),
    ("password_reset_tokens", "org_id"),
    ("phone_verification_attempts", "org_id"),
    ("timeline_event", "tenant_id"),
    ("user_sessions", "org_id"),
    ("verified_phone_numbers", "org_id"),
    ("voice_calls", "tenant_id"),
    ("voice_preferences", "tenant_id"),
)

#: Tenant-scoped with no ``user_id``. Counted, never guessed at.
UNATTRIBUTABLE = (
    ("agent_role_definition", "tenant_id"),
    ("agent_tool_registry", "tenant_id"),
    ("approval_decision", "tenant_id"),
    ("cognitive_layer_flags", "tenant_id"),
    ("company_phone_numbers", "org_id"),
    ("datasets", "org_id"),
    ("email_bounces", "org_id"),
    ("email_messages", "org_id"),
    ("failure_signature_stub", "tenant_id"),
    ("invoices", "org_id"),
    ("loop_checkpoint", "tenant_id"),
    ("memory_artifact", "tenant_id"),
    ("memory_compaction_audit", "tenant_id"),
    ("memory_engineering", "tenant_id"),
    ("memory_lineage_edge", "tenant_id"),
    ("memory_project_assignment", "tenant_id"),
    ("memory_reflection_link", "tenant_id"),
    ("memory_relational_evolution", "tenant_id"),
    ("memory_temporal", "tenant_id"),
    ("mfa_recovery_requests", "org_id"),
    ("model_records", "org_id"),
    ("provider_health_events", "org_id"),
    ("recovery_strategy_stub", "tenant_id"),
    ("regression_signature_stub", "tenant_id"),
    ("subscriptions", "org_id"),
    ("tenant_channel_preferences", "org_id"),
    ("timeline_deadline", "tenant_id"),
    ("timeline_unresolved_item", "tenant_id"),
    ("training_jobs", "org_id"),
    ("usage_ledger_events", "tenant_id"),
    ("usage_records", "org_id"),
    ("usage_reservations", "tenant_id"),
)


def _tables(bind) -> set[str]:
    return set(sa.inspect(bind).get_table_names())


def upgrade() -> None:
    bind = op.get_bind()
    present = _tables(bind)

    accounts = bind.execute(
        sa.text("SELECT id FROM users WHERE org_id = :shared"), {"shared": SHARED}
    ).fetchall()
    if not accounts:
        log.info("no accounts in %s; nothing to move", SHARED)
        return

    log.info("moving %d account(s) out of %s", len(accounts), SHARED)

    for (user_id,) in accounts:
        personal = f"{PREFIX}{user_id}"
        moved = 0
        for table, column in ATTRIBUTABLE:
            if table not in present:
                continue
            result = bind.execute(
                sa.text(
                    f"UPDATE {table} SET {column} = :personal "  # noqa: S608 — names are literals above
                    f"WHERE {column} = :shared AND user_id = :user_id"
                ),
                {"personal": personal, "shared": SHARED, "user_id": user_id},
            )
            moved += result.rowcount or 0

        # Through the parent, because the event itself cannot say whose it is
        # but the call it belongs to can.
        if "voice_call_events" in present and "voice_calls" in present:
            result = bind.execute(
                sa.text(
                    "UPDATE voice_call_events SET tenant_id = :personal "
                    "WHERE tenant_id = :shared AND call_id IN "
                    "(SELECT id FROM voice_calls WHERE tenant_id = :personal)"
                ),
                {"personal": personal, "shared": SHARED},
            )
            moved += result.rowcount or 0

        # The account last, so a failure part-way leaves it discoverable in the
        # shared tenant rather than pointing at a tenant nothing else reached.
        bind.execute(
            sa.text("UPDATE users SET org_id = :personal WHERE id = :user_id"),
            {"personal": personal, "user_id": user_id},
        )
        log.info("  %s -> %s (%d rows)", user_id, personal, moved)

    # What is left, named rather than assumed away. Pre-account audit rows and
    # pending registrations belong here — they have no owner yet, which is what
    # the shared tenant is actually for. Anything else wants a human.
    leftovers: list[str] = []
    for table, column in UNATTRIBUTABLE:
        if table not in present:
            continue
        count = bind.execute(
            sa.text(f"SELECT COUNT(*) FROM {table} WHERE {column} = :shared"),  # noqa: S608
            {"shared": SHARED},
        ).scalar()
        if count:
            leftovers.append(f"{table}={count}")

    if leftovers:
        log.warning(
            "rows remain in %s that name no owner and were NOT moved: %s. "
            "Nothing in them says which customer they belong to, and assigning "
            "one customer's data to another is worse than leaving it. Place "
            "them by hand.",
            SHARED,
            ", ".join(leftovers),
        )
    else:
        log.info("nothing unattributable remains in %s", SHARED)


def downgrade() -> None:
    """Put every moved row back.

    The mapping is derivable rather than stored: a personal tenant is ``org_``
    followed by the account's own id, so the reverse is computed from the same
    fact the forward pass used and cannot drift from it.
    """
    bind = op.get_bind()
    present = _tables(bind)

    # `org_id = prefix || id` finds exactly the accounts this migration moved,
    # computed from the row itself. An account given a personal tenant by some
    # other route would match too, which is correct — the definition of "moved
    # by this" is "its tenant is its own id", not a list written down at the
    # time and since gone stale.
    accounts = bind.execute(
        sa.text("SELECT id FROM users WHERE org_id = :prefix || id"), {"prefix": PREFIX}
    ).fetchall()

    for (user_id,) in accounts:
        personal = f"{PREFIX}{user_id}"
        if "voice_call_events" in present:
            bind.execute(
                sa.text(
                    "UPDATE voice_call_events SET tenant_id = :shared WHERE tenant_id = :personal"
                ),
                {"shared": SHARED, "personal": personal},
            )
        for table, column in ATTRIBUTABLE:
            if table not in present:
                continue
            bind.execute(
                sa.text(
                    f"UPDATE {table} SET {column} = :shared "  # noqa: S608
                    f"WHERE {column} = :personal AND user_id = :user_id"
                ),
                {"shared": SHARED, "personal": personal, "user_id": user_id},
            )
        bind.execute(
            sa.text("UPDATE users SET org_id = :shared WHERE id = :user_id"),
            {"shared": SHARED, "user_id": user_id},
        )
