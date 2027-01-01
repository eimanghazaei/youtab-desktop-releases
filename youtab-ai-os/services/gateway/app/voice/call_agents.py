"""Which agents may drive a phone call.

The seed set in ``app.agents.registry`` serves the whole product, and most of it
is written for text. Two of the three are unusable on a phone line and one of
them reached one:

    planner   "You are Youtab, a highly natural AI phone assistant..."   phone
    research  "You are a research agent... Always include source IDs."   text
    coding    "You propose code diffs in unified-diff format..."         text

Call ``e6fc51cf`` ran with ``coding``. The model was told it emits unified diffs
and then put on a call to a real person. It improvised a scenario — a friend
named Sarah arriving at 3 PM — and delivered it as fact.

The identity floor in ``_resolve_instructions`` now means such a prompt can no
longer *replace* who the agent is. That fixes the severity and not the
absurdity: "always include source IDs" is still nonsense spoken aloud, and a
prompt written for emitting diffs has no business on a phone line at all.

So selectability is enforced here, server-side, rather than by the panel's
dropdown. The panel is one client; the API is the boundary that matters, and
this call arrived carrying ``coding`` whatever the dropdown offered.

Adding an agent to this set is a deliberate act with a test attached:
``tests/voice/test_only_phone_agents_can_take_calls.py`` fails if a selectable
agent's prompt does not carry the phone identity, and fails if it stops being
able to see the agent definitions at all.
"""

from __future__ import annotations

#: Agents whose persona is written for a spoken phone call.
#:
#: Deliberately a closed set rather than a flag on the agent record. A tenant
#: can create its own agents through the agents API, and "this text prompt is
#: now on the phone" must not be one edit away — it is the exact failure this
#: file exists to prevent, and it would arrive from a request body.
CALL_CAPABLE_AGENTS: frozenset[str] = frozenset({"planner"})

#: The default when a caller states no agent. Must be in the set above.
DEFAULT_CALL_AGENT = "planner"


def is_call_capable(agent_name: str) -> bool:
    return (agent_name or "").strip() in CALL_CAPABLE_AGENTS
