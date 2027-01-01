"""Immutable WorkspaceScope value contract for trusted internal resolvers."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, model_validator

from .enums import WorkspaceCapability, WorkspaceKind
from .errors import InvalidWorkspaceContractError

AuthorityIdentifier = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        strip_whitespace=True,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$",
    ),
]


class WorkspaceScope(BaseModel):
    """Authority values whose trust must be established by the server resolver.

    This inert contract deliberately makes no forgeable ``trusted`` or ``server_derived`` claim.
    Runtime construction and current-state validation belong to a later authorized work packet.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    tenant_id: AuthorityIdentifier
    workspace_id: AuthorityIdentifier
    user_id: AuthorityIdentifier
    membership_id: AuthorityIdentifier
    membership_generation: StrictInt = Field(ge=1)
    authorization_version: StrictInt = Field(ge=1)
    workspace_epoch: StrictInt = Field(ge=1)
    workspace_kind: WorkspaceKind
    capabilities: frozenset[WorkspaceCapability]

    @model_validator(mode="after")
    def _private_scope_cannot_carry_team_management(self) -> "WorkspaceScope":
        if self.workspace_kind is WorkspaceKind.PRIVATE and self.capabilities & {
            WorkspaceCapability.MANAGE_MEMBERS,
            WorkspaceCapability.MANAGE_INVITATIONS,
            WorkspaceCapability.TRANSFER_OWNERSHIP,
        }:
            raise InvalidWorkspaceContractError(
                "private workspace cannot carry teamwork capabilities"
            )
        return self
