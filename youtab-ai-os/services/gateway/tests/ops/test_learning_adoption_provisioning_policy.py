from __future__ import annotations

from app.ops.db_acl_policy import (
    LEARNING_ADOPTION_ROLE,
    LEARNING_ADOPTION_TABLE_PRIVILEGES,
)


def test_learning_adoption_role_has_closed_least_privilege_matrix() -> None:
    assert LEARNING_ADOPTION_ROLE == "youtab_learning_adoption"
    assert LEARNING_ADOPTION_TABLE_PRIVILEGES == {
        "learning_candidates": frozenset({"SELECT"}),
        "learning_evidence": frozenset({"SELECT"}),
        "learning_evaluations": frozenset({"SELECT"}),
        "learning_eligibility_receipts": frozenset({"SELECT"}),
        "learning_contribution_lineage": frozenset({"SELECT"}),
        "learning_rights_events": frozenset({"SELECT", "INSERT"}),
        "learning_adoption_streams": frozenset({"SELECT", "INSERT", "UPDATE"}),
        "learning_adoption_events": frozenset({"SELECT", "INSERT"}),
    }
    assert all(
        "DELETE" not in grants and "TRUNCATE" not in grants
        for grants in LEARNING_ADOPTION_TABLE_PRIVILEGES.values()
    )
