"""Name the constraint that actually failed, instead of the one you predicted.

Why this exists
---------------
Migration 0064 ran on production, moved 43 rows and left the rest. It reported
every row it could not move as *"destination row already exists"*. For 727 chat
rows that label was wrong: the real error was a **foreign-key violation** from
four composite ``(child_key, tenant_id)`` keys with no ``ON UPDATE`` clause.

The reason string was a constant, chosen from *whether a retry had happened*
rather than read off the error. That single mislabel is why nobody looked at the
constraints for a full deploy cycle — 0065 had to be written to find out what
0064's own log should have said.

So the rule this module exists to enforce is narrow and worth stating plainly:

    A migration that catches ``IntegrityError`` must report what the database
    said, not what its author expected.

Reading ``pgcode`` costs one attribute lookup and distinguishes a foreign-key
violation from a unique violation, a not-null violation and a check violation.
``diag.constraint_name`` then names *which* constraint, and
``diag.message_detail`` carries the offending key.

Status
------
**Nothing calls this yet, and that is deliberate rather than an oversight.** The
migrations that would have benefited — 0064 through 0067 — are deployed or merged
and must not be edited. This is here for the next data migration, with
:func:`write` as the wrapper that makes the correct report unavoidable rather
than something each call site has to remember.

Importing from a migration is the same shape four migrations already use
(``0047``, ``0048``, ``0049``, ``0060`` import ``app.*``), and
``prepend_sys_path = .`` in ``alembic.ini`` is what makes it resolve::

    from app.db.migration_errors import write

    write(
        bind,
        "UPDATE some_table SET tenant_id = :dest WHERE id = :id",
        {"dest": dest, "id": row_id},
        f"moving {row_id!r} to {dest!r}",
    )
"""

from __future__ import annotations

from sqlalchemy.exc import IntegrityError

__all__ = ["SQLSTATE_MEANING", "diagnose", "write"]

#: The four integrity violations a data migration actually meets, by SQLSTATE.
#: An unknown code is reported *with its code* rather than folded into a generic
#: label — an unrecognised failure is exactly the case where guessing did the
#: damage, so the code has to survive into the message.
SQLSTATE_MEANING: dict[str, str] = {
    "23502": "not-null violation",
    "23503": "foreign-key violation",
    "23505": "unique violation",
    "23514": "check violation",
}


def diagnose(exc: BaseException) -> str:
    """Describe an integrity error from the error, not from an expectation.

    Returns a one-line description: the kind of violation, the constraint that
    raised it when the driver names one, and the offending key when it carries
    one. Safe on any exception — an object with no ``orig`` yields
    ``"integrity violation (SQLSTATE unknown)"`` rather than raising, because a
    diagnostic that fails while diagnosing is worse than a vague one.
    """
    orig = getattr(exc, "orig", None)
    pgcode = getattr(orig, "pgcode", None) or ""
    kind = SQLSTATE_MEANING.get(pgcode, f"integrity violation (SQLSTATE {pgcode or 'unknown'})")
    diag = getattr(orig, "diag", None)
    constraint = getattr(diag, "constraint_name", None)
    detail = getattr(diag, "message_detail", None)
    parts = [kind]
    if constraint:
        parts.append(f"on {constraint}")
    if detail:
        parts.append(f"— {detail.strip()}")
    return " ".join(parts)


def write(bind, sql: str, params: dict, what: str) -> None:
    """Execute one migration statement, reporting the real error if it fails.

    ``what`` describes the intent in the migration's own words — "moving flag
    'x' to '_platform'" — so the deploy log says what was being attempted as
    well as what the database refused.

    Raises :class:`RuntimeError` rather than re-raising ``IntegrityError``: the
    message is the point, and the original is kept as ``__cause__`` for anyone
    who needs the traceback. A wrapper is used instead of a documented
    convention because a convention is the thing 0064's author also had.
    """
    try:
        bind.execute(_as_text(sql), params)
    except IntegrityError as exc:
        raise RuntimeError(
            f"{what} violated an integrity constraint: {diagnose(exc)}. "
            "Nothing was committed. This is a genuine conflict in the data and "
            "needs a decision, not a retry."
        ) from exc


def _as_text(sql: str):
    """Wrap a string in ``sa.text``, imported lazily.

    Keeps ``import sqlalchemy`` out of module import time so this module stays
    importable from a migration that has not set anything up yet.
    """
    import sqlalchemy as sa

    return sa.text(sql)
