"""agents: reserve the Session/run association revision.

The pre-merge draft put ``session_id`` on gateway ``agent_runs`` here and then
created ``agent_session_runs`` in 0108.  Those were two competing authorities,
and the former was especially incorrect for engine-owned runs that need not
have a gateway ``agent_runs`` row.  Before either migration reached production,
the model was consolidated onto the owner-scoped durable association in 0108.

This revision intentionally has no schema effect.  Keeping its revision id in
the unpublished linear chain avoids re-parenting 0108 and any reviewed
downstream work while ensuring only one association representation lands.

Revision ID: 0107_agent_run_session_id
Revises: 0106_agent_sessions
Create Date: 2026-08-24
"""

from __future__ import annotations

revision = "0107_agent_run_session_id"
down_revision = "0106_agent_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
