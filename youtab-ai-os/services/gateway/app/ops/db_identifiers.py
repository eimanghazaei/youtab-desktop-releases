"""Safe SQL identifiers, because GRANT cannot take a bound parameter.

``GRANT SELECT ON x TO $1`` is not valid SQL — role, schema and relation names
are identifiers, and identifiers are part of the statement text. Everything that
builds DDL therefore has to interpolate *something*, which is exactly where an
injection lives if the something is unchecked.

Two rules, both enforced here and nowhere else:

1. an identifier must match :data:`SAFE_IDENTIFIER` before it is used at all —
   a name that does not is rejected, never escaped-and-hoped;
2. what is emitted is always double-quoted with embedded quotes doubled, so a
   name that passes rule 1 cannot change the shape of the statement even if the
   pattern is later widened.

Rule 1 is the load-bearing one. Rule 2 exists so that widening rule 1 is not
instantly a vulnerability. Literals (passwords, comparison values) are never
built here — they go through bound parameters at the call site.
"""

from __future__ import annotations

import re
from typing import Final

#: Lowercase, ASCII, starts with a letter or underscore. PostgreSQL folds
#: unquoted identifiers to lowercase, so a name that is not already lowercase
#: would be quoted into an identifier that does not match the one an operator
#: typed unquoted. Length is capped at PostgreSQL's own NAMEDATALEN-1: a longer
#: name is silently truncated by the server, which means the object created is
#: not the object named.
SAFE_IDENTIFIER: Final[re.Pattern[str]] = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class UnsafeIdentifierError(ValueError):
    """Raised for any identifier that is not provably safe to emit."""


def quote_identifier(name: str, *, kind: str = "identifier") -> str:
    """Validate ``name`` and return it double-quoted.

    ``quote_identifier("youtab_app")`` returns ``\'"youtab_app"\'``; anything
    that does not match :data:`SAFE_IDENTIFIER` — a name carrying a quote, a
    semicolon, a space, an uppercase letter or 64 characters — raises
    :class:`UnsafeIdentifierError` rather than being escaped into something that
    merely looks safe.
    """
    if not isinstance(name, str):
        raise UnsafeIdentifierError(f"{kind} must be a string, got {type(name).__name__}")
    if not SAFE_IDENTIFIER.match(name):
        raise UnsafeIdentifierError(
            f"unsafe {kind} {name!r}: expected 1-63 characters matching "
            f"{SAFE_IDENTIFIER.pattern} (lowercase ASCII). Rejected rather than escaped."
        )
    return '"' + name.replace('"', '""') + '"'


def quote_qualified(schema: str, relation: str) -> str:
    """``"schema"."relation"``, both validated."""
    return (
        f"{quote_identifier(schema, kind='schema')}.{quote_identifier(relation, kind='relation')}"
    )


def assert_distinct_roles(
    runtime_role: str, migration_role: str, commerce_admin_role: str | None = None
) -> None:
    """The separation is the whole point; equal names are not a configuration.

    Checked before anything is granted rather than after, because a reconcile
    run with one name for two identities would hand the runtime everything the
    migrator holds and report success.
    """
    quote_identifier(runtime_role, kind="runtime role")
    quote_identifier(migration_role, kind="migration role")
    roles = [runtime_role, migration_role]
    if commerce_admin_role:
        quote_identifier(commerce_admin_role, kind="commerce-admin role")
        roles.append(commerce_admin_role)
    if len(set(roles)) != len(roles):
        raise UnsafeIdentifierError(
            f"role identities must be distinct, got {roles!r}; role separation "
            "requires distinct identities"
        )


__all__ = [
    "SAFE_IDENTIFIER",
    "UnsafeIdentifierError",
    "assert_distinct_roles",
    "quote_identifier",
    "quote_qualified",
]
