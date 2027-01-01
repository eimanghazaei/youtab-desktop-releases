"""Structural and lineage guards for ADR-0039 persistence migration."""

from __future__ import annotations

import ast
from pathlib import Path

MIGRATION = Path(__file__).resolve().parents[2] / "alembic/versions/0068_workspace_authority.py"
SOURCE = MIGRATION.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _assignment(name: str) -> str:
    for node in TREE.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise AssertionError(f"missing {name}")


def test_revision_is_the_reserved_linear_successor() -> None:
    assert _assignment("revision") == "0068_workspace_authority"
    assert _assignment("down_revision") == "0067_shared_tenant_is_empty"


def test_all_six_canonical_authority_records_are_created() -> None:
    for table in (
        "organization_workspace_authorities",
        "workspaces",
        "workspace_memberships",
        "workspace_invitations",
        "workspace_authority_events",
        "workspace_outbox",
    ):
        assert f'"{table}"' in SOURCE


def test_postgresql_guards_cover_private_sharing_last_owner_and_append_only_events() -> None:
    for guard in (
        "workspace_membership_invariant_guard",
        "workspace_invitation_private_guard",
        "organization_workspace_eligibility_guard",
        "workspace_authority_event_immutable",
        "organization workspace must retain an owner",
        "private workspace cannot be invited into",
        "workspace invitation exceeds 72 hour maximum",
        "workspace invitation inviter authority is stale or mismatched",
        "organization membership grant exceeds grantor authority",
        "workspace invitation exceeds inviter authority",
    ):
        assert guard in SOURCE


def test_downgrade_drops_children_before_parents_and_preserves_user_rows() -> None:
    start = SOURCE.index("def downgrade()")
    body = SOURCE[start:]
    order = [
        body.index('op.drop_table("workspace_outbox")'),
        body.index('op.drop_table("workspace_authority_events")'),
        body.index('op.drop_table("workspace_invitations")'),
        body.index('op.drop_table("workspace_memberships")'),
        body.index('op.drop_table("workspaces")'),
        body.index('op.drop_table("organization_workspace_authorities")'),
    ]
    assert order == sorted(order)
    assert "DELETE FROM users" not in body
