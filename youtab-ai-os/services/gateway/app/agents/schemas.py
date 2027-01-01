from typing import Annotated

from app.agents.goal_profiles import GoalProfileId
from pydantic import BaseModel, ConfigDict, StringConstraints

BoundedText = Annotated[str, StringConstraints(min_length=1, max_length=100_000)]


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = "default"
    agent: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    task: BoundedText
    goal_profile_id: GoalProfileId | None = None
    # Optional Agent Workspace Session this run belongs to. Validated against the
    # caller's owned sessions in the route; stamped onto the run row after start.
    session_id: Annotated[str, StringConstraints(max_length=64)] | None = None


class AgentDefinition(BaseModel):
    name: str
    description: str
    permissions: list[str]
