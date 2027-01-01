"""agent call wallet: one balance per customer, not one per tenant

Revision ID: 0056_agent_call_wallet_per_user
Revises: 0055_chat_engine_call_ledger

What was wrong
--------------
``agent_call_wallets.org_id`` was declared ``unique=True`` — one balance per
tenant — and ``app.auth.register_service`` puts every self-registered account
in the single tenant ``_public``. So the whole product had **one wallet**, and
three unrelated customers were reported seeing the same credit: when one topped
up, the others were funded, and any of them could spend it.

For a prepaid product that is not only a privacy failure. One account draining
another's balance produces carrier spend that the payer never authorised.

Why the split can be computed rather than decided
-------------------------------------------------
The balance is mutated in exactly two places in ``agent_call_wallet/service``
— ``charge_for_call`` (``balance_cents -= amount``) and ``credit_topup``
(``balance_cents += amount``) — and both write an
``agent_call_wallet_transactions`` row carrying ``user_id``. No money moves
without a ledger row. So each customer's share is not a judgement call, it is
a sum over rows they own:

    paid top-ups  −  settled calls

``exempt_call`` rows are recorded for the Owner's visibility and never moved
the balance, so they are not priced here. Top-ups that are pending, expired,
failed or canceled are money that never arrived.

Verified against production before this was written (2026-08-13): one wallet,
``balance_cents = 3288``; ledger 5950 paid − 2662 settled = **3288**. The
derivation reproduces the stored figure exactly.

The refusal that makes this safe
--------------------------------
The split is checked before it is committed: the sum of every new per-customer
balance must equal the balance the tenant row held. If it does not — an
unattributed ledger row, a balance moved by some path this migration does not
know about — it raises and **nothing is written**. A money migration that
cannot prove it conserved the money must not run.

Two shapes of the same uniqueness
--------------------------------
The old uniqueness on ``org_id`` is carried by a unique **index**, not a
unique constraint: ``0051_agent_call_wallet`` created it with
``op.create_index(..., unique=True)``. PostgreSQL does not record that in
``pg_constraint``, so an inspection that asks only for constraints finds
nothing and leaves the index in place — and the very INSERT below, the second
customer in a tenant, then aborts on it. Both forms are therefore checked.

Downgrade folds the balances back into a single tenant row and restores the
unique index — the form 0051 built, not a constraint — so the schema and the
totals both return to their previous shape.
"""

from __future__ import annotations

import uuid

import sqlalchemy as sa
from alembic import op

revision = "0056_agent_call_wallet_per_user"
down_revision = "0055_chat_engine_call_ledger"
branch_labels = None
depends_on = None


WALLETS = "agent_call_wallets"
LEDGER = "agent_call_wallet_transactions"

#: Mirrors app.db.agent_call_wallet_models. Duplicated deliberately: a
#: migration must describe the database as it was at this revision, not import
#: a model that will keep changing underneath it.
KIND_TOPUP = "topup"
KIND_CALL = "call"
STATUS_PAID = "paid"
STATUS_SETTLED = "settled"


#: What 0051 actually created. Named here because it is dropped and rebuilt
#: below, and because the name is the only thing tying the two forms together.
ORG_INDEX = "ix_agent_call_wallets_org_id"


def _unique_constraint_on_org_id(bind) -> str | None:
    """Find a unique CONSTRAINT on ``org_id``, by inspection not by name.

    ``unique=True`` on a Column produces a constraint whose name is generated
    by the backend. Hard-coding ``agent_call_wallets_org_id_key`` would work on
    PostgreSQL today and fail silently the moment it did not.

    Returns ``None`` on production, and that is not a bug — see below.
    """
    inspector = sa.inspect(bind)
    for constraint in inspector.get_unique_constraints(WALLETS):
        if list(constraint.get("column_names") or []) == ["org_id"]:
            return constraint.get("name")
    return None


def _unique_index_on_org_id(bind) -> bool:
    """True when the uniqueness is carried by a unique INDEX instead.

    This is the form production is actually in, and looking only for a
    constraint missed it entirely. ``0051_agent_call_wallet`` built it with
    ``op.create_index(ORG_INDEX, ..., unique=True)`` — a bare
    ``CREATE UNIQUE INDEX``, which PostgreSQL does not record in
    ``pg_constraint``, so ``get_unique_constraints`` returns nothing for it.

    Both forms are checked because the two are genuinely reachable: a database
    built by replaying 0051 has the index, and one built from an intermediate
    downgrade had a real constraint. Handling only the constraint left the
    unique index in place, and the very INSERT this migration exists to
    perform — the second customer in a tenant — would then abort with
    ``duplicate key value violates unique constraint``, on the one tenant that
    has more than one customer.
    """
    for index in sa.inspect(bind).get_indexes(WALLETS):
        if index.get("name") == ORG_INDEX:
            return bool(index.get("unique"))
    return False


def _ledger_shares(bind, org_id: str) -> dict[str, dict[str, int]]:
    """Each customer's figures in this tenant, derived from rows they own.

    The lifetime totals come back alongside the balance rather than being left
    on whichever row inherits the tenant's id. They are the Owner's report —
    "what has this account ever paid us, and what have we earned from them" —
    so leaving one customer holding the whole tenant's history would make the
    superadmin panel attribute everybody's spending to one person, which is
    the same misattribution as the shared balance, one screen over.
    """
    rows = bind.execute(
        sa.text(
            f"""
            SELECT user_id,
                   COALESCE(SUM(CASE WHEN kind = :topup AND status = :paid
                                     THEN amount_cents ELSE 0 END), 0)
                 - COALESCE(SUM(CASE WHEN kind = :call AND status = :settled
                                     THEN amount_cents ELSE 0 END), 0) AS balance,
                   COALESCE(SUM(CASE WHEN kind = :topup AND status = :paid
                                     THEN gross_cents ELSE 0 END), 0) AS topups,
                   COALESCE(SUM(CASE WHEN kind = :topup AND status = :paid
                                     THEN commission_cents ELSE 0 END), 0) AS commission,
                   COALESCE(SUM(CASE WHEN kind = :call AND status = :settled
                                     THEN amount_cents ELSE 0 END), 0) AS spent
            FROM {LEDGER}
            WHERE org_id = :org_id AND user_id IS NOT NULL
            GROUP BY user_id
            """
        ),
        {
            "org_id": org_id,
            "topup": KIND_TOPUP,
            "paid": STATUS_PAID,
            "call": KIND_CALL,
            "settled": STATUS_SETTLED,
        },
    ).fetchall()
    return {
        row[0]: {
            "balance": int(row[1]),
            "topups": int(row[2]),
            "commission": int(row[3]),
            "spent": int(row[4]),
        }
        for row in rows
    }


def upgrade() -> None:
    bind = op.get_bind()

    op.add_column(WALLETS, sa.Column("user_id", sa.String(), nullable=True))
    op.create_index("ix_agent_call_wallets_user_id", WALLETS, ["user_id"])

    # Both forms, and before the loop below writes anything: the whole point
    # of this migration is to put a second row in a tenant, which whichever
    # form is present would refuse.
    existing = _unique_constraint_on_org_id(bind)
    if existing:
        op.drop_constraint(existing, WALLETS, type_="unique")
    if _unique_index_on_org_id(bind):
        # No ALTER INDEX ... SET UNIQUE exists; dropping and rebuilding is the
        # only way. Rebuilt rather than simply dropped because the model still
        # declares `index=True` on org_id, and an index the ORM expects but
        # the database does not have is a difference the next autogenerate
        # would report against whoever touches this table next.
        op.drop_index(ORG_INDEX, table_name=WALLETS)
        op.create_index(ORG_INDEX, WALLETS, ["org_id"])

    wallets = bind.execute(
        sa.text(
            f"SELECT id, org_id, balance_cents, currency, billing_exempt, created_at "
            f"FROM {WALLETS}"
        )
    ).fetchall()

    for wallet_id, org_id, balance_cents, currency, billing_exempt, created_at in wallets:
        shares = _ledger_shares(bind, org_id)
        if not shares:
            # A wallet nobody has transacted on. Its balance can only be zero,
            # because no path moves money without writing a ledger row — but
            # that is asserted rather than assumed.
            if int(balance_cents or 0) != 0:
                raise RuntimeError(
                    f"wallet {wallet_id} holds {balance_cents} cents with an empty "
                    "ledger. Money moved by a path this migration does not know "
                    "about; refusing to split it."
                )
            continue

        total = sum(share["balance"] for share in shares.values())
        if total != int(balance_cents or 0):
            raise RuntimeError(
                f"wallet {wallet_id} (org {org_id!r}) holds {balance_cents} cents "
                f"but its ledger accounts for {total}. Refusing to split a balance "
                "this migration cannot prove it would conserve. Reconcile "
                f"{LEDGER} against {WALLETS} first."
            )

        owners = sorted(shares)
        first, rest = owners[0], owners[1:]

        # The existing row keeps its id — its ledger rows point at it — and
        # becomes the first owner's wallet. Its lifetime totals are reset to
        # this owner's own, not left holding the tenant's: they were the sum
        # over everybody, and one customer inheriting all of it is the shared
        # balance's misattribution moved to the Owner's report.
        bind.execute(
            sa.text(
                f"UPDATE {WALLETS} SET user_id = :user_id, balance_cents = :balance, "
                "lifetime_topup_cents = :topups, lifetime_commission_cents = :commission, "
                "lifetime_spent_cents = :spent WHERE id = :id"
            ),
            {
                "user_id": first,
                "balance": shares[first]["balance"],
                "topups": shares[first]["topups"],
                "commission": shares[first]["commission"],
                "spent": shares[first]["spent"],
                "id": wallet_id,
            },
        )

        for owner in rest:
            # Minted the way the application mints them, not derived from the
            # row being split. The derived form this used to build —
            # ``f"acw_{wallet_id[-8:]}_{owner[:8]}"`` — is only as unique as
            # eight leading characters of a user id, and two customers in one
            # tenant who share those eight collide on a PRIMARY KEY. That
            # aborts the whole migration rather than corrupting anything, so it
            # is loud, not silent — but loud here means the security fix cannot
            # deploy, and it would strike on the tenant with the most
            # customers, which is the one it exists to fix.
            new_id = f"acw_{uuid.uuid4().hex}"

            # Every NOT NULL column is named explicitly. The short form relied
            # on server defaults, and whether this table has them depends on
            # how the database was built: `create_all` puts those defaults in
            # Python, so the column is NOT NULL with nothing behind it and the
            # INSERT fails with a NotNullViolation. Naming them makes the
            # migration independent of a difference between two environments
            # that both look correct. Caught by running this against a real
            # PostgreSQL built the create_all way.
            #
            # `billing_exempt` is carried from the row being split rather than
            # defaulted to false: if this tenant's calling was free, it was
            # free for these customers, and defaulting would quietly start
            # billing an account that was deliberately exempted.
            bind.execute(
                sa.text(
                    f"INSERT INTO {WALLETS} (id, org_id, user_id, balance_cents, currency, "
                    "billing_exempt, lifetime_topup_cents, lifetime_commission_cents, "
                    "lifetime_spent_cents, created_at, updated_at) "
                    "VALUES (:id, :org_id, :user_id, :balance, :currency, :exempt, "
                    ":topups, :commission, :spent, :created_at, :created_at)"
                ),
                {
                    "id": new_id,
                    "org_id": org_id,
                    "user_id": owner,
                    "balance": shares[owner]["balance"],
                    "currency": currency or "EUR",
                    "exempt": bool(billing_exempt),
                    "topups": shares[owner]["topups"],
                    "commission": shares[owner]["commission"],
                    "spent": shares[owner]["spent"],
                    "created_at": created_at,
                },
            )

            # Their ledger rows still name the wallet the tenant used to share.
            # Nothing resolves a wallet through ``wallet_id`` today — every
            # lookup is by ``(org_id, user_id)`` — so leaving them would leak
            # nothing. It would leave a column asserting that this customer's
            # top-up belongs to another customer's wallet, which is the exact
            # claim this migration exists to stop being true anywhere.
            bind.execute(
                sa.text(
                    f"UPDATE {LEDGER} SET wallet_id = :new_id "
                    "WHERE org_id = :org_id AND user_id = :user_id"
                ),
                {"new_id": new_id, "org_id": org_id, "user_id": owner},
            )

    op.create_unique_constraint(
        "uq_agent_call_wallets_org_user", WALLETS, ["org_id", "user_id"]
    )


def downgrade() -> None:
    bind = op.get_bind()

    op.drop_constraint("uq_agent_call_wallets_org_user", WALLETS, type_="unique")

    # Fold every customer's balance back into one row per tenant, so the
    # totals survive the round trip even though the attribution does not.
    tenants = bind.execute(sa.text(f"SELECT DISTINCT org_id FROM {WALLETS}")).fetchall()
    for (org_id,) in tenants:
        rows = bind.execute(
            sa.text(
                f"SELECT id, balance_cents FROM {WALLETS} WHERE org_id = :org_id "
                "ORDER BY id"
            ),
            {"org_id": org_id},
        ).fetchall()
        if len(rows) <= 1:
            continue
        keep = rows[0][0]
        total = sum(int(r[1] or 0) for r in rows)
        bind.execute(
            sa.text(f"UPDATE {WALLETS} SET balance_cents = :total WHERE id = :id"),
            {"total": total, "id": keep},
        )
        bind.execute(
            sa.text(f"DELETE FROM {WALLETS} WHERE org_id = :org_id AND id <> :id"),
            {"org_id": org_id, "id": keep},
        )

    op.drop_index("ix_agent_call_wallets_user_id", table_name=WALLETS)
    op.drop_column(WALLETS, "user_id")

    # Restore the form 0051 actually built — a unique INDEX — not a unique
    # constraint. This line used to create a constraint, and that asymmetry is
    # what hid the bug above: the create_all -> downgrade -> upgrade round trip
    # was self-consistent, because upgrade found the constraint downgrade had
    # just made. Only replaying 0051's real body reproduced the index that
    # production has, and then upgrade found nothing to drop.
    op.drop_index(ORG_INDEX, table_name=WALLETS)
    op.create_index(ORG_INDEX, WALLETS, ["org_id"], unique=True)
