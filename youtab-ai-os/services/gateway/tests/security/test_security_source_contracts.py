"""Dependency-free security contracts for environments without project packages.

These guards complement the FastAPI integration tests: they make unsafe route
wiring and unscoped vector access fail before an application can be packaged.
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"


class SecuritySourceContracts(unittest.TestCase):
    def source(self, relative: str) -> str:
        return (APP / relative).read_text(encoding="utf-8")

    def test_legacy_org_router_has_explicit_role_gates(self) -> None:
        source = self.source("orgs/routes.py")
        self.assertIn("require_super_admin()", source)
        self.assertIn("require_tenant_admin_or_above()", source)
        self.assertIn("ASSIGNABLE_ROLES", source)

    def test_legacy_org_mutations_require_permission_step_up_and_atomic_audit(self) -> None:
        source = self.source("orgs/routes.py")
        create_user_model = source[
            source.index("class CreateUserRequest") : source.index('@router.post(\n    "/create"')
        ]
        self.assertNotIn("hashed_password:", create_user_model)
        self.assertNotIn("password:", create_user_model)
        self.assertIn("def _audit(", source)
        self.assertGreaterEqual(source.count("_audit("), 5)
        self.assertGreaterEqual(source.count("require_step_up(SCOPE_ADMIN_WRITE)"), 4)
        self.assertIn("PERM_ORGS_CREATE", source)
        self.assertIn("PERM_USERS_CREATE", source)
        self.assertIn("PERM_USERS_UPDATE", source)
        self.assertIn("PERM_USERS_DELETE", source)

    def test_legacy_memory_endpoint_uses_authenticated_principal(self) -> None:
        source = self.source("main.py")
        block = source[
            source.index('@app.get("/v1/memory/{user_id}")') : source.index(
                '@app.post("/v1/rag/ingest")'
            )
        ]
        self.assertIn("Depends(get_current_user)", block)
        self.assertIn('user["tenant_id"]', block)
        self.assertIn('user["user_id"]', block)
        self.assertNotIn("retrieve_context(user_id)", block)

    def test_legacy_vector_store_cannot_act_as_authority(self) -> None:
        source = self.source("vector/store.py")
        self.assertIn("def search_memory(tenant_id: str, user_id: str, query: str)", source)
        self.assertIn("DirectVectorAuthorityRemovedError", source)
        self.assertNotIn("client.upsert", source)
        self.assertNotIn("client.query_points", source)

    def test_relational_memory_recall_requires_tenant_and_user_filters(self) -> None:
        bus = self.source("memory/bus.py")
        store = self.source("memory/store.py")
        self.assertGreaterEqual(bus.count("user_id=query.scope.user_id"), 2)
        self.assertIn("user_id=scope.scope.user_id", bus)
        self.assertIn("user_scope_predicate(MemoryEpisodic, user_id)", store)
        self.assertIn("user_scope_predicate(MemoryReflection, user_id)", store)
        self.assertIn("return model.user_id == user_id", store)
        self.assertIn("return model.user_id.is_(None)", store)

    def test_inference_does_not_depend_on_unused_vector_results(self) -> None:
        source = self.source("inference/service.py")
        self.assertNotIn("search_memory(", source)

    def test_chat_and_rag_ignore_client_controlled_identity(self) -> None:
        source = self.source("main.py")
        self.assertNotIn("req.user_id", source)
        self.assertIn("api_key.org_id", source)
        self.assertIn("api_key.user_id", source)

    def test_call_task_operations_are_tenant_scoped_and_authenticated(self) -> None:
        source = self.source("learning/routes.py")
        creation = source[
            source.index('@router.post("/agent-call-tasks")') : source.index(
                '@router.post("/agent-call-tasks/{task_id}/execute")'
            )
        ]
        execute = source[
            source.index('@router.post("/agent-call-tasks/{task_id}/execute")') : source.index(
                '@router.get("/agent-call-tasks")'
            )
        ]
        listing = source[
            source.index('@router.get("/agent-call-tasks")') : source.index(
                '@router.post("/telephony/webhook/status")'
            )
        ]
        self.assertIn("Depends(get_current_user)", execute)
        self.assertIn('tenant_id=user["tenant_id"]', execute)
        self.assertIn('user_id=user["user_id"]', execute)
        self.assertIn("Depends(get_current_user)", listing)
        self.assertIn('AgentCallTask.org_id == user["tenant_id"]', listing)
        self.assertNotIn("simulate_call", source)
        self.assertIn("require_permission(PERM_AGENT_CALLS_EXECUTE)", creation)
        self.assertIn("claim_agent_call_task", execute)

    def test_scheduler_reauthorizes_and_atomically_claims_before_calling(self) -> None:
        source = self.source("workers/call_scheduler.py")
        self.assertIn("is_agent_call_authorized", source)
        self.assertIn("claim_agent_call_task", source)
        self.assertIn("place_agent_call_task", source)
        self.assertIn("agent_call_recovery_status", source)
        self.assertIn("transition_agent_call_task_status", source)
        for status in ('"calling"', '"initiated"', '"ringing"', '"in-progress"'):
            self.assertIn(status, source)
        self.assertIn("VoiceCall", source)
        self.assertIn("VoiceCall.user_id == candidate.user_id", source)
        self.assertIn("AgentCallTask.recording_url", source)
        self.assertIn("AgentCallTask.transcript", source)
        self.assertIn("AgentCallTask.report", source)
        self.assertNotIn("execute_call(", source)

    def test_agent_calls_use_deterministic_voice_idempotency_key(self) -> None:
        source = self.source("learning/call_provider.py")
        self.assertIn('idempotency_key=f"agent-call-task:{task.id}"', source)

    def test_support_routes_use_authenticated_identity(self) -> None:
        source = self.source("support/routes.py")
        self.assertIn("get_current_user", source)
        self.assertNotIn("req.user_id", source)
        self.assertIn('user["user_id"]', source)

    def test_voice_call_reads_are_tenant_and_user_scoped(self) -> None:
        routes = self.source("voice/routes.py")
        service = self.source("voice/service.py")
        get_call_route = routes[
            routes.index('@router.get("/calls/{call_id}")') : routes.index(
                '@router.get("/calls/{call_id}/report")'
            )
        ]
        self.assertIn("user_id=read_scope_user_id(user)", get_call_route)
        self.assertIn("staff=is_call_staff(user)", get_call_route)
        self.assertIn("def call_is_visible_to", service)
        self.assertIn("row.user_id == user_id", service)
        self.assertIn("if not call_is_visible_to", service)

    def test_voice_call_task_links_require_tenant_user_ownership(self) -> None:
        routes = self.source("voice/routes.py")
        place = routes[
            routes.index('@router.post("/calls"') : routes.index('@router.get("/calls")')
        ]
        self.assertIn("AgentCallTask.id == req.agent_call_task_id", place)
        self.assertIn("AgentCallTask.org_id == tenant_id", place)
        self.assertIn("AgentCallTask.user_id == user_id", place)
        self.assertIn('AgentCallTask.status == "calling"', place)
        self.assertIn('detail="agent_call_task_not_found"', place)
        self.assertIn('idempotency_key = f"agent-call-task:{owned_claim.id}"', place)
        self.assertIn("req.to_number != owned_claim.phone_number", place)
        self.assertIn("req.message != owned_claim.message", place)
        self.assertIn("req.call_instructions is not None", place)
        service = self.source("voice/service.py")
        idempotency_check = service[service.index("def _assert_same_idempotent_request") :]
        self.assertIn("call_instructions: str | None", idempotency_check)
        self.assertIn("row.call_instructions != call_instructions", idempotency_check)

        voice_models = self.source("db/voice_models.py")
        self.assertIn('"uq_voice_calls_agent_call_task_id"', voice_models)
        self.assertIn("exactly one billable call attempt", voice_models)
        self.assertNotIn("may produce many call attempts", voice_models)
        migration = (ROOT / "alembic/versions/0059_agent_call_claim_lease.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('"uq_voice_calls_agent_call_task_id"', migration)
        self.assertIn("_reconcile_legacy_duplicate_task_links", migration)
        self.assertIn("plan_legacy_duplicate_detachments", migration)
        self.assertIn("plan_legacy_duplicate_restore", migration)
        self.assertIn("_validate_reserved_provenance_is_absent", migration)
        self.assertIn("validate_no_reserved_migration_provenance", migration)
        migration_safety = self.source("db/migration_safety.py")
        self.assertIn('"legacy_agent_call_task_id"', migration_safety)
        self.assertIn('"legacy_original_provenance_was_json_null"', migration_safety)
        self.assertIn("legacy call/task ownership mismatch", migration_safety)
        self.assertIn("reserved migration provenance key already exists", migration_safety)
        self.assertIn("legacy duplicate call is no longer detached", migration_safety)
        self.assertIn("_restore_legacy_duplicate_task_links", migration)

    def test_voice_side_effects_require_permission_and_legacy_registration_is_disabled(
        self,
    ) -> None:
        routes = self.source("voice/routes.py")
        place = routes[
            routes.index('@router.post("/calls"') : routes.index('@router.get("/calls")')
        ]
        self.assertIn("require_permission(PERM_AGENT_CALLS_EXECUTE)", place)
        self.assertNotIn("verified: bool", routes)
        user_phone = routes[
            routes.index('@router.post("/user-phone")') : routes.index(
                '@router.post("/company-phone")'
            )
        ]
        company_phone = routes[
            routes.index('@router.post("/company-phone")') : routes.index("class PlaceCallRequest")
        ]
        self.assertIn("status_code=410", user_phone)
        self.assertIn("status_code=410", company_phone)
        self.assertNotIn("active=True", company_phone)

    def test_claims_have_expiring_recovery_and_provider_metadata_is_eventual(self) -> None:
        model = self.source("db/learning_models.py")
        safety = self.source("learning/call_safety.py")
        scheduler = self.source("workers/call_scheduler.py")
        provider = self.source("learning/call_provider.py")
        webhooks = self.source("voice/webhooks.py")
        routes = self.source("learning/routes.py")
        voice_routes = self.source("voice/routes.py")
        voice_service = self.source("voice/service.py")
        self.assertIn("claimed_at", model)
        self.assertIn("is_agent_call_claim_expired", safety)
        self.assertIn("AgentCallTask.claimed_at", scheduler)
        self.assertIn('result.get("transcription")', provider)
        self.assertNotIn("voice_id: str", provider[provider.index("def place_agent_call_task") :])
        self.assertIn("voice_id=task.voice_id", provider)
        self.assertIn("sync_agent_call_task_from_call", webhooks)
        self.assertIn("generate_and_persist_report(db=db, call=row)", webhooks)
        self.assertIn('"dispatch_unknown"', scheduler)
        self.assertIn('"completed"', scheduler)
        self.assertIn("AgentCallTask.report.is_(None)", scheduler)
        self.assertIn("generate_and_persist_report(db=database, call=voice_call)", scheduler)
        self.assertNotIn('task.status = "failed"', routes)
        execute_route = routes[
            routes.index('@router.post("/agent-call-tasks/{task_id}/execute")') :
        ]
        self.assertNotIn("voice_id: str | None", execute_route)
        self.assertIn("place_agent_call_task(task)", execute_route)
        self.assertNotIn('task.status = "failed"', scheduler)
        simulated = voice_service[
            voice_service.index("def _dispatch_simulated") : voice_service.index(
                "def _dispatch_sip_stub"
            )
        ]
        self.assertIn("except Exception as exc", simulated)
        report_route = voice_routes[
            voice_routes.index('@router.get("/calls/{call_id}/report")') : voice_routes.index(
                "# Managed-number tier"
            )
        ]
        self.assertIn("sync_agent_call_task_from_call", report_route)

    def test_voice_failures_do_not_log_or_persist_raw_exceptions(self) -> None:
        service = self.source("voice/service.py")
        provider_failure = service[
            service.index("def _dispatch_twilio") : service.index("def get_call")
        ]
        webhooks = self.source("voice/webhooks.py")
        database = self.source("db/database.py")
        self.assertNotIn("row.error_message = str(exc)", provider_failure)
        self.assertNotIn('"message": str(exc)', provider_failure)
        self.assertNotIn('call %s: %s", row.id, exc', webhooks)
        self.assertIn("hide_parameters=True", database)

    def test_chat_logs_exclude_message_content(self) -> None:
        source = self.source("main.py")
        self.assertNotIn('details={"message": req.message}', source)
        self.assertNotIn(": {req.message}", source)
        self.assertNotIn("search_memory(", source)

        memory_source = self.source("core/memory.py")
        self.assertNotIn('MemoryRecord insert failed: %s", exc', memory_source)


if __name__ == "__main__":
    unittest.main()
