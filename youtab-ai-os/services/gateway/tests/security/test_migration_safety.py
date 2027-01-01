"""Dependency-free behavioral tests for legacy task-link migration safety."""

import unittest

from app.db.migration_safety import (
    plan_legacy_duplicate_detachments,
    plan_legacy_duplicate_restore,
    validate_no_reserved_migration_provenance,
)

REVISION = "0059_agent_call_claim_lease"


class MigrationSafetyTests(unittest.TestCase):
    def test_detach_preserves_unreserved_provenance_and_only_older_calls(self) -> None:
        calls = [
            {
                "id": "newest",
                "tenant_id": "tenant-a",
                "user_id": "user-a",
                "provenance": {"source": "new"},
            },
            {
                "id": "older",
                "tenant_id": "tenant-a",
                "user_id": "user-a",
                "provenance": {"source": "old", "billing_ref": "kept"},
            },
        ]
        updates = plan_legacy_duplicate_detachments(
            calls=calls,
            task_id="task-a",
            task_owner=("tenant-a", "user-a"),
            revision=REVISION,
        )
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0]["id"], "older")
        self.assertIsNone(updates[0]["agent_call_task_id"])
        self.assertEqual(updates[0]["provenance"]["source"], "old")
        self.assertEqual(updates[0]["provenance"]["billing_ref"], "kept")
        self.assertEqual(updates[0]["provenance"]["legacy_agent_call_task_id"], "task-a")
        self.assertEqual(updates[0]["provenance"]["legacy_duplicate_canonical_call_id"], "newest")

    def test_detach_rejects_reserved_key_on_canonical_even_if_value_matches(self) -> None:
        calls = [
            {
                "id": "newest",
                "tenant_id": "tenant-a",
                "user_id": "user-a",
                "provenance": {"legacy_agent_call_task_id": "task-a"},
            },
            {
                "id": "older",
                "tenant_id": "tenant-a",
                "user_id": "user-a",
                "provenance": {},
            },
        ]
        with self.assertRaisesRegex(RuntimeError, "reserved migration provenance"):
            plan_legacy_duplicate_detachments(
                calls=calls,
                task_id="task-a",
                task_owner=("tenant-a", "user-a"),
                revision=REVISION,
            )

    def test_global_preflight_rejects_reserved_key_on_unrelated_call(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "reserved migration provenance"):
            validate_no_reserved_migration_provenance(
                [
                    {
                        "id": "unrelated",
                        "provenance": {
                            "legacy_duplicate_detached_by_revision": REVISION,
                        },
                    }
                ]
            )

    def test_detach_rejects_cross_owner_data(self) -> None:
        calls = [
            {"id": "newest", "tenant_id": "tenant-a", "user_id": "user-a", "provenance": {}},
            {"id": "older", "tenant_id": "tenant-b", "user_id": "user-b", "provenance": {}},
        ]
        with self.assertRaisesRegex(RuntimeError, "ownership mismatch"):
            plan_legacy_duplicate_detachments(
                calls=calls,
                task_id="task-a",
                task_owner=("tenant-a", "user-a"),
                revision=REVISION,
            )

    def test_downgrade_restores_exact_original_link_and_provenance(self) -> None:
        detached = plan_legacy_duplicate_detachments(
            calls=[
                {"id": "newest", "tenant_id": "tenant-a", "user_id": "user-a", "provenance": {}},
                {
                    "id": "older",
                    "tenant_id": "tenant-a",
                    "user_id": "user-a",
                    "provenance": {"source": "old", "billing_ref": "kept"},
                },
            ],
            task_id="task-a",
            task_owner=("tenant-a", "user-a"),
            revision=REVISION,
        )[0]
        restored = plan_legacy_duplicate_restore(call=detached, revision=REVISION)
        self.assertEqual(restored["agent_call_task_id"], "task-a")
        self.assertEqual(restored["provenance"], {"source": "old", "billing_ref": "kept"})

    def test_json_null_provenance_round_trips_exactly(self) -> None:
        detached = plan_legacy_duplicate_detachments(
            calls=[
                {"id": "newest", "tenant_id": "tenant-a", "user_id": "user-a", "provenance": {}},
                {"id": "older", "tenant_id": "tenant-a", "user_id": "user-a", "provenance": None},
            ],
            task_id="task-a",
            task_owner=("tenant-a", "user-a"),
            revision=REVISION,
        )[0]
        restored = plan_legacy_duplicate_restore(call=detached, revision=REVISION)
        self.assertIsNone(restored["provenance"])

    def test_downgrade_rejects_a_link_changed_after_upgrade(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no longer detached"):
            plan_legacy_duplicate_restore(
                call={
                    "id": "older",
                    "agent_call_task_id": "another-task",
                    "provenance": {
                        "legacy_agent_call_task_id": "task-a",
                        "legacy_duplicate_canonical_call_id": "newest",
                        "legacy_duplicate_detached_by_revision": REVISION,
                    },
                },
                revision=REVISION,
            )


if __name__ == "__main__":
    unittest.main()
