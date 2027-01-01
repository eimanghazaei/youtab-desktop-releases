#!/usr/bin/env python3
"""Grant or revoke free calling for one account, from the box.

``PUT /v1/superadmin/agent-call/wallets/{org_id}/billing-exempt`` is the
normal way to do this and stays the normal way. But it needs a superadmin
bearer token, and the moment this is most needed is the moment that token
is hardest to come by: a freshly deployed wallet, where the Owner's own
account is already being billed for calls it should never be billed for.
Telling an operator to go mint a token first is how the Owner ends up
paying themselves for a week.

    docker exec youtab-gateway-api python -m app.agent_call_wallet.exempt \
        eiman.ghazaei@gmail.com on

It lives inside the package rather than under ``scripts/`` for the same
reason :mod:`app.agent_call_wallet.live_check` does — only ``app/`` is
copied into the gateway image.

NAMING THE ACCOUNT
------------------
The first argument is an **email, a username, or a raw tenant id**, and
the distinction matters more than it looks. Wallets are keyed by tenant,
and a person is not a tenant:

* the Owner is the bootstrap super-admin, and
  :func:`app.auth.bootstrap.ensure_bootstrap_admin` puts that row in
  ``_platform``;
* every self-registered customer landed in one shared tenant
  (``SIGNUP_PUBLIC_TENANT_ID`` in :mod:`app.auth.register_service`).

So the command this file used to document — ``exempt _public on`` —
exempted the entire public signup tenant and left the Owner's own
account billed, which is the exact opposite of both intentions. Passing
an email resolves the tenant from the ``users`` table instead of asking
an operator to know which synthetic tenant they are in, and the resolved
tenant is printed before anything is written.

Because ``users.email`` is not unique across tenants, an email that
matches more than one account is refused with the candidates listed
rather than resolved to whichever row sorted first — picking one of two
wallets at random is not a thing a money switch may do.

WHAT EXEMPTION MEANS
--------------------
The account is still metered at the real tariff: every exempt call is
recorded, priced, and visible in the transaction history. It is simply
never charged, and it can never go into debt. A giveaway that left no
trace would be a giveaway nobody could audit.

This command flips one boolean. It creates a wallet row if the account
has none, and it never removes one — there is no delete path here.
"""

from __future__ import annotations

import sys

from app.agent_call_wallet import service
from app.db.database import SessionLocal
from app.db.user_models import User
from sqlalchemy import func

USAGE = (
    "usage: python -m app.agent_call_wallet.exempt <email|username|org_id> <on|off> "
    "[--force-shared-tenant]"
)

# Spelled out rather than accepting true/1/yes. This grants free calling on
# a production account; the operator should have to type the word.
STATES = {"on": True, "off": False}

#: Kept only so an old runbook still parses. It used to be the override for
#: exempting the whole self-signup tenant; that invocation no longer exists,
#: because :func:`resolve_target` refuses every bare tenant id. Still accepted,
#: and answered with an explanation rather than an error.
FORCE_FLAG = "--force-shared-tenant"


class TargetError(RuntimeError):
    """The account could not be named unambiguously. Nothing was written."""


def resolve_target(database, token: str) -> tuple[str, str, str]:
    """Map what the operator typed to (org_id, user_id, human description).

    An email is looked up as an email and nothing else: an address that
    matches no account is an operator mistake worth stopping on, never a
    tenant id to be created on the spot.

    A bare tenant id is no longer accepted. A balance belongs to a customer,
    so there is nothing for "the tenant's exemption" to mean — and the raw
    form this command used to accept is precisely how one would have granted
    free calling to every self-registered account at once. That used to be
    caught by a special-case refusal for ``_public``; it is now structural,
    which is better: it holds for any shared tenant, not the one we happened
    to name.
    """
    token = token.strip()
    lowered = func.lower(User.email) if "@" in token else func.lower(User.username)
    matches = database.query(User).filter(lowered == token.lower()).all() if token else []

    if "@" in token and not matches:
        raise TargetError(f"no account has the email {token!r}")

    orgs = sorted({str(u.org_id) for u in matches})
    if len(orgs) > 1:
        listing = "\n".join(
            f"  {u.org_id:<12} username={u.username} role={u.role}" for u in matches
        )
        raise TargetError(
            f"{token!r} matches accounts in {len(orgs)} tenants:\n{listing}\n"
            "Re-run with the tenant id of the one you mean."
        )
    if orgs:
        who = matches[0]
        return (
            orgs[0],
            str(who.id),
            f"{who.username} <{who.email or 'no email'}> role={who.role}",
        )

    # No special case for any particular tenant id any more. There is no
    # longer a tenant that several customers share, so there is no single
    # dangerous name left to warn about — and a guard that names one is a
    # guard that stops working the moment somebody invents another.
    raise TargetError(
        f"{token!r} does not name an account. Exemption is granted to a "
        "customer, not to a tenant — name them by email or username."
    )


def main(argv: list[str]) -> int:
    forced = FORCE_FLAG in argv
    argv = [a for a in argv if a != FORCE_FLAG]
    if len(argv) != 2:
        print(USAGE, file=sys.stderr)
        return 2

    token, word = argv[0].strip(), argv[1].strip().lower()
    if not token:
        print("account is empty", file=sys.stderr)
        return 2
    if word not in STATES:
        print(f"unknown state {word!r} — expected 'on' or 'off'\n{USAGE}", file=sys.stderr)
        return 2
    exempt = STATES[word]

    if forced:
        # Accepted rather than rejected: an operator working from the old
        # runbook should be told why the flag is moot, not stopped by an
        # unknown-argument error on a command they were right to reach for.
        print(
            f"{FORCE_FLAG} is no longer needed and was ignored — exemption is "
            "granted to one named account, so no invocation can reach a whole "
            "tenant any more.",
            file=sys.stderr,
        )

    database = SessionLocal()
    try:
        try:
            org_id, target_user_id, who = resolve_target(database, token)
        except TargetError as exc:
            print(exc, file=sys.stderr)
            return 2

        # Printed before the write, so an operator who typed the wrong
        # thing sees the wrong tenant rather than a success message.
        print(f"{token} -> tenant {org_id}  ({who})")

        # The `_public` special case that used to live here is gone, and its
        # job is done better upstream: `resolve_target` refuses a bare tenant
        # id outright, so there is no longer a way to name a tenant and
        # exempt everybody in it. The old check protected one tenant we had
        # thought of; this protects every shared tenant, including ones that
        # do not exist yet.

        wallet = service.get_or_create_wallet(database, org_id, target_user_id)
        was = bool(wallet.billing_exempt)
        if was == exempt:
            print(f"{org_id}: billing_exempt is already {word} — nothing to do")
            return 0

        wallet.billing_exempt = exempt
        database.commit()

        # Read the account back through the owner's own view rather than
        # trusting the write: this is the same shape the superadmin panel
        # shows, so what is printed here is what the panel will show.
        view = service.owner_view(database, org_id, target_user_id)
    finally:
        database.close()

    print(f"{org_id}: billing_exempt {was} -> {view['billing_exempt']}")
    if exempt:
        print("Calls on this account are now metered at the full tariff but never charged.")
    else:
        print("This account is billed again. Existing balance and history are untouched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
