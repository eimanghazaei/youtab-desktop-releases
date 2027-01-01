"""Server-owned resolution boundary for verified goal profiles.

Public callers may select a profile identifier, but they never supply the
``GoalContract`` that decides when a run is complete.  Production remains
fail-closed until a trusted resolver is deliberately wired here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Protocol

from app.agents.goal_contracts import GoalContract
from pydantic import StringConstraints

GoalProfileId = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$",
    ),
]


@dataclass(frozen=True, slots=True)
class GoalProfileResolutionRequest:
    """Authenticated execution facts available to a trusted resolver."""

    profile_id: str
    tenant_id: str
    user_id: str
    agent_id: str
    agent_name: str
    agent_version: int
    task: str


class GoalProfileResolver(Protocol):
    async def resolve(self, request: GoalProfileResolutionRequest) -> GoalContract | None:
        """Return a server-owned contract, or ``None`` when no exact profile exists."""


class RefusingGoalProfileResolver:
    """Safe production default while no trusted profile catalogue is configured."""

    async def resolve(self, request: GoalProfileResolutionRequest) -> None:
        del request


_REFUSING_RESOLVER = RefusingGoalProfileResolver()


def get_goal_profile_resolver() -> GoalProfileResolver:
    """Return the production resolver; deliberately contains no registrations."""

    return _REFUSING_RESOLVER
