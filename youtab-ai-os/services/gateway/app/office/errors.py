"""Non-enumerating errors for the Workspace Authority boundary."""


class WorkspaceAuthorityError(ValueError):
    """Base class for deterministic, safe contract failures."""


class InvalidWorkspaceContractError(WorkspaceAuthorityError):
    """A supplied authority contract violates a structural invariant."""


class WorkspaceAccessDeniedError(WorkspaceAuthorityError):
    """Access is unavailable; intentionally does not disclose which predicate failed."""


class OrganizationWorkspaceIneligibleError(WorkspaceAccessDeniedError):
    """Organization teamwork is unavailable under current verified authority."""
