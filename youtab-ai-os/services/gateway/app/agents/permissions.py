class PermissionDeniedError(Exception):
    pass


def require_permission(agent: dict, permission: str):
    permissions = agent.get("permissions", [])

    if permission not in permissions:
        raise PermissionDeniedError(f"Agent '{agent.get('name')}' lacks permission '{permission}'")

    return True


# ---------------------------------------------------------------------------
# Backward-compatibility aliases (pre-#551 public names).
#
# The canonical names carry the ``Error`` suffix (ruff N818 / PEP 8). The
# historical names below are retained INDEFINITELY as aliases bound to the
# exact same class object: ``Old is NewError`` is True, so old imports keep
# resolving and ``except Old`` catches an instance raised as ``NewError`` and
# vice versa. Do not remove these aliases.
# ---------------------------------------------------------------------------
PermissionDenied = PermissionDeniedError
