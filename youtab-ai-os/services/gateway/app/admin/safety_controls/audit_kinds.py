"""Phase 5.F — audit_log ``kind`` constants for admin safety controls.

Reusing the auth_audit_log table (Phase 5.0). String constants only —
no enum — to keep the column type stable and to allow forward-compatible
additions without a migration.
"""

from __future__ import annotations

SAFETY_CONTROLS_CHANGED: str = "safety_controls_changed"
"""Emitted when a super_admin successfully PATCHes
``production_safety_strict`` or ``jurisdiction_override`` for a tenant.
Payload: ``{previous, next, justification, ticket_id, fields_changed}``."""

SAFETY_CONTROLS_PATCH_REJECTED: str = "safety_controls_patch_rejected"
"""Emitted when a PATCH is rejected (412 etag mismatch, 422 invalid
jurisdiction, 422 short justification). Payload: ``{reason, body_repr}``."""

SAFETY_STRICT_ENFORCEMENT_BLOCK: str = "safety_strict_enforcement_block"
"""Emitted when ``production_safety_strict`` enforcement blocks an
operation (e.g. attempt to set ``consent_mode=bypass`` on a strict
tenant). Payload: ``{site, attempted_value}``."""


# ---------------------------------------------------------------------------
# Phase 5.F.1.2 — admin MFA recovery (super_admin force-disable of a
# strict-tenant user's MFA, with audit + email notification).
# ---------------------------------------------------------------------------

MFA_ADMIN_RECOVERED: str = "mfa_admin_recovered"
"""Emitted when a super_admin successfully completes an MFA recovery
on a target user. Payload includes ``target_user_id``,
``justification``, ``ticket_id``, ``previous_status``,
``actions_taken`` list. The audit row's ``actor_user_id`` is the
super_admin; ``user_id`` is the target."""

MFA_ADMIN_RECOVERY_RATE_LIMITED: str = "mfa_admin_recovery_rate_limited"
"""Emitted when an MFA recovery attempt is rejected because the
super_admin has hit their hourly or daily quota. Payload includes
``window`` (``hourly``/``daily``), ``cap``, ``observed``."""

MFA_ADMIN_RECOVERY_EMAIL_FAILED: str = "mfa_admin_recovery_email_failed"
"""Legacy recovery-email failure event. New recovery execution commits its
security transition with a durable notification intent before SMTP; delivery
failure/indeterminacy lives on that outbox row and never rewinds MFA state."""

MFA_ADMIN_RECOVERY_STEP_UP_MISSING: str = "mfa_admin_recovery_step_up_missing"
"""Emitted when an MFA recovery attempt is rejected because the
super_admin actor has no valid ``mfa_recovery`` step-up grant.
Payload includes ``required_scope`` and ``ticket_id``. Separate
from rate-limit rejection so dashboards can distinguish 'no
fresh TOTP' from 'over quota'."""


# ---------------------------------------------------------------------------
# Phase 5.F.1.3 — dual-control MFA recovery (four-eye approval)
# ---------------------------------------------------------------------------

MFA_ADMIN_RECOVERY_REQUESTED: str = "mfa_admin_recovery_requested"
"""Emitted when a super_admin submits a recovery request and a
``pending`` row is created in ``mfa_recovery_requests``. Payload:
``request_id``, ``target_user_id``, ``justification``, ``ticket_id``,
``expires_at``."""

MFA_ADMIN_RECOVERY_APPROVED: str = "mfa_admin_recovery_approved"
"""Emitted when a SECOND super_admin approves a pending request,
just BEFORE execution. Payload: ``request_id``, ``approved_by``,
``requested_by``. The downstream ``MFA_ADMIN_RECOVERED`` (or
``MFA_ADMIN_RECOVERY_EMAIL_FAILED``) follows in the same flow."""

MFA_ADMIN_RECOVERY_DENIED: str = "mfa_admin_recovery_denied"
"""Emitted when a second super_admin explicitly denies the request.
Payload: ``request_id``, ``denied_by``, ``deny_reason``."""

MFA_ADMIN_RECOVERY_EXPIRED: str = "mfa_admin_recovery_expired"
"""Emitted when a pending request is lazily marked expired on
read (past its 24h TTL). Payload: ``request_id``, ``requested_at``,
``expires_at``."""

MFA_ADMIN_RECOVERY_SELF_APPROVAL_BLOCKED: str = "mfa_admin_recovery_self_approval_blocked"
"""Emitted when an actor attempts to approve their own request.
Two-actor invariant defence — see Phase 5.F.1.3 §2.3."""

MFA_ADMIN_RECOVERY_ALREADY_RESOLVED: str = "mfa_admin_recovery_already_resolved"
"""Emitted when an approve/deny attempt loses the CAS race because
another approver beat us to a terminal state. Phase 5.F.1.3 §2.8."""

MFA_ADMIN_RECOVERY_TARGET_MISMATCH: str = "mfa_admin_recovery_target_mismatch"
"""Emitted when the approve body's ``confirmed_target_user_id`` does
NOT equal the path ``{user_id}``. Anti-rubber-stamp defence — see
Phase 5.F.1.3 §2.7. Payload includes both values for tampering vs
typo distinction."""

MFA_ADMIN_RECOVERY_NOTIFICATION_FAILED: str = "mfa_admin_recovery_notification_failed"
"""Phase 5.F.1.4.a — emitted when the requester-notification email
for a denied/expired recovery request fails to send. Payload contains
ALL of (per operator requirement 2026-05-14): ``request_id``,
``requested_by_user_id``, ``terminal_state`` ('denied'|'expired'),
``failure_class``
(``no_email_on_file``/``smtp_relay_error``/``user_not_found``/``unexpected_exception``),
``failure_message``, ``timestamp_utc``, ``to_email_present``. The
terminal-state transition is NOT rolled back (denial is a negative
outcome; rollback would re-open the request)."""


# ---------------------------------------------------------------------------
# Phase 5.F.1.4.b — super_admin IP allow-list
# ---------------------------------------------------------------------------

ADMIN_IP_ALLOWLIST_BLOCKED: str = "admin_ip_allowlist_blocked"
"""Privileged request rejected because source IP not in actor's
allow-list. Payload: client_ip, actor_user_id, route, failure_class."""

ADMIN_IP_ALLOWLIST_ALLOWED: str = "admin_ip_allowlist_allowed"
"""Privileged request allowed; matched_cidr identifies which entry
matched. Payload: client_ip, actor_user_id, route, matched_cidr,
entry_id."""

ADMIN_IP_ALLOWLIST_BOOTSTRAP_USED: str = "admin_ip_allowlist_bootstrap_used"
"""First privileged call for a super_admin with zero allow-list rows.
After this fires once, the user must have AT LEAST one entry to
re-use bootstrap grace (invariant §5 #2). Payload: client_ip,
actor_user_id, route."""

ADMIN_IP_ALLOWLIST_LOCALHOST_BYPASS: str = "admin_ip_allowlist_localhost_bypass"
"""Request from 127.0.0.1 or ::1 was allowed without consulting the
allow-list. Documented break-glass per §2.3 Layer 1."""

ADMIN_IP_ALLOWLIST_ENFORCEMENT_DISABLED: str = "admin_ip_allowlist_enforcement_disabled"
"""Enforcement env flag is OFF; every privileged call short-circuits
to allow. Emitted on every such call so operators have visibility
that protection is off."""

ADMIN_IP_ALLOWLIST_ENTRY_ADDED: str = "admin_ip_allowlist_entry_added"
"""A new allow-list entry was added via POST. Payload: entry_id,
target_user_id, created_by_user_id, cidr, label."""

ADMIN_IP_ALLOWLIST_ENTRY_DISABLED: str = "admin_ip_allowlist_entry_disabled"
"""An entry was soft-disabled (status → disabled). Payload: entry_id,
target_user_id, disabled_by_user_id, disabled_reason."""

ADMIN_IP_ALLOWLIST_ENTRY_EXPIRED: str = "admin_ip_allowlist_entry_expired"
"""Lazy sweep flipped a row past expires_at to status='expired'.
Payload: entry_id, target_user_id, expires_at."""

ADMIN_IP_ALLOWLIST_LAST_ENTRY_EXPIRY_SKIPPED: str = "admin_ip_allowlist_last_entry_expiry_skipped"
"""§5 #9 last-entry sweep protection fired. The user's last active
entry would have expired; the row keeps status=active but gets
expires_at_overdue=true. Payload: entry_id, target_user_id,
expires_at."""


# ---------------------------------------------------------------------------
# Phase 5.F.1.4.c — WebAuthn / hardware-token step-up
#
# These constants land in Commit 1 (infrastructure-only). The service
# module that emits them is shipped in Commit 2, and the routes that
# trigger emission in Commit 3. Defining the strings now means the
# list_history kinds tuple in service.py can include them from day
# one without a follow-up migration.
# ---------------------------------------------------------------------------

WEBAUTHN_CREDENTIAL_REGISTERED: str = "webauthn_credential_registered"
"""Emitted when a user successfully completes a WebAuthn registration
ceremony and a new credential row is created in
``user_webauthn_credentials``. Payload includes ``credential_pk``,
``user_id``, ``label``, ``aaguid_hex`` (if present), ``transports``,
``step_up_method`` (the method that authorised the registration —
either ``totp`` for first-credential bootstrap per §2.5, or
``webauthn`` for subsequent enrolments)."""

WEBAUTHN_CREDENTIAL_REGISTRATION_FAILED: str = "webauthn_credential_registration_failed"
"""Emitted when a registration ceremony fails verification —
attestation invalid, challenge expired/replayed, cross-user user.id
mismatch, etc. Payload includes ``user_id``, ``failure_class``
(``invalid_attestation``/``challenge_expired``/``challenge_already_used``/``cross_user_registration_blocked``/``credential_cap_exceeded``/``unexpected_exception``),
``failure_message``."""

WEBAUTHN_CREDENTIAL_DISABLED: str = "webauthn_credential_disabled"
"""Emitted when a credential is soft-disabled — by the user
explicitly, by the system on counter-rollback, or by an admin via
the disable endpoint. Payload includes ``credential_pk``, ``user_id``,
``disabled_by_user_id``, ``disabled_reason``
(``user_request``/``counter_rollback``/``admin_action``/``policy_downgrade``)."""

WEBAUTHN_STEP_UP_GRANTED: str = "webauthn_step_up_granted"
"""Emitted when a successful WebAuthn assertion grants a step-up via
``grant_step_up``. Payload includes ``user_id``, ``scope``,
``credential_pk``, ``sign_count_observed`` (the counter value the
authenticator presented; useful for forensics)."""

WEBAUTHN_STEP_UP_FAILED: str = "webauthn_step_up_failed"
"""Emitted when an authentication finish fails — invalid signature,
unknown credential_id, expired/replayed challenge, etc. Payload
includes ``user_id`` (if known), ``failure_class``
(``invalid_assertion``/``challenge_expired``/``challenge_already_used``/``credential_not_found``/``unexpected_exception``)."""

WEBAUTHN_COUNTER_ROLLBACK_DETECTED: str = "webauthn_counter_rollback_detected"
"""§2.3 cloned-authenticator defence — emitted when an assertion
succeeds at the signature level but the presented sign_count is
``<=`` the stored sign_count. The credential is auto-disabled
(``status=disabled``, ``disabled_reason='counter_rollback'``) and
the assertion is REJECTED. Payload includes ``user_id``,
``credential_pk``, ``stored_count``, ``presented_count``."""

WEBAUTHN_ORIGIN_REJECTED: str = "webauthn_origin_rejected"
"""§2.9 origin-binding defence — emitted when the
``clientDataJSON.origin`` from a successful ceremony does NOT appear
in ``WEBAUTHN_ALLOWED_ORIGINS``. The ceremony is REJECTED. Payload
includes ``user_id``, ``ceremony_type``, ``observed_origin``,
``allowed_origins`` (the configured allow-list at decision time)."""

WEBAUTHN_RP_ID_MISMATCH: str = "webauthn_rp_id_mismatch"
"""§2.10 RP-ID-mismatch defence — emitted when the stored
``rp_id_hash`` for a credential does not match the server's
configured ``WEBAUTHN_RP_ID`` at use time (typically caused by
operator misconfiguration after credentials were registered). The
ceremony is REJECTED to avoid silent mis-authentication."""

WEBAUTHN_CHALLENGE_EXPIRED: str = "webauthn_challenge_expired"
"""Emitted when a ceremony finish presents a challenge whose
``expires_at`` is in the past. Lazy sweep flips the row to consumed.
Payload includes ``user_id``, ``challenge_id``, ``expires_at``."""

WEBAUTHN_CHALLENGE_REPLAY_BLOCKED: str = "webauthn_challenge_replay_blocked"
"""§2.6 replay defence — emitted when a finish attempt presents a
challenge whose ``consumed_at`` is already set (i.e. a previous
finish already used it). Payload includes ``user_id``,
``challenge_id``, ``first_consumed_at``, ``replay_attempt_at``."""


# ---------------------------------------------------------------------------
# Phase 5.F.1.4.c Commit 3a — TOTP step-up refused because user.webauthn_policy
# requires WebAuthn AND user has ≥1 active credential. Defence-in-depth signal
# so dashboards / alerts can flag users who may be confused about which
# step-up method they should use. The refusal itself is HTTP 403
# `webauthn_required_for_this_user`.
# ---------------------------------------------------------------------------

MFA_STEP_UP_REFUSED_WEBAUTHN_REQUIRED: str = "mfa_step_up_refused_webauthn_required"
"""Emitted when a TOTP step-up request at /v1/auth/mfa/verify is
refused because the user's webauthn_policy is 'webauthn_required'
AND the user has at least one active WebAuthn credential. Payload
includes ``user_id``, ``scope``, ``active_credential_count``,
``policy``."""


# ---------------------------------------------------------------------------
# Phase 5.F.1.4.c Commit 3b — webauthn_policy admin PATCH events.
#
# `webauthn_policy` is treated as a HIGH-RISK security control (NOT
# a routine profile field). Every flip and every rejection is audit-
# logged with full payload so dashboards can detect:
#
#   * unusual escalation patterns (lots of flips → 'required' in a
#     short window),
#   * repeated rejections (suggesting credential-stealer probing),
#   * who flipped whom, when, from where.
#
# OWASP A09 (Security Logging and Monitoring Failures): every
# privileged mutation MUST leave an audit trail. The 'rejected'
# variant carries the same context as the successful one so the
# attacker-vs-typo distinction can be made later.
# ---------------------------------------------------------------------------

WEBAUTHN_POLICY_CHANGED: str = "webauthn_policy_changed"
"""Emitted when an admin PATCH successfully changes
``users.webauthn_policy``. Payload includes ``target_user_id``,
``actor_user_id``, ``previous_policy``, ``new_policy``,
``active_credential_count`` (the FOR-UPDATE-locked count observed
during the §5 #9 validation if applicable; null for non-required
targets), ``ip_address``, ``user_agent``."""

WEBAUTHN_POLICY_CHANGE_REJECTED: str = "webauthn_policy_change_rejected"
"""Emitted when an admin PATCH attempting to change ``webauthn_policy``
is rejected. Payload includes ``target_user_id``, ``actor_user_id``,
``failure_class``
(``super_admin_required``/``step_up_required``/``webauthn_required_needs_two_credentials``/``invalid_policy_value``),
``attempted_policy``, ``active_credential_count`` (if relevant for
the failure class), ``policy_current``. Surface for dashboards
tracking access-control attempts."""


# ---------------------------------------------------------------------------
# Phase 5.G.1 — Regional SMS providers (foundation). Eight new audit kinds
# defined here so they're available to every sub-phase (5.G.1 ships AT;
# 5.G.2/3/4 add Vonage / Aliyun / Infobip and reuse these). Each provider
# implementation emits the right kind from the same code path so dashboards
# have a single source of truth across providers.
#
# OWASP A09 (Security Logging / Monitoring Failures): every successful send,
# every cost-cap hit, every routing-avoidance event must be auditable. SMS
# cost/fraud abuse is the larger real-world risk than provider downtime
# (per operator threat-model emphasis 2026-05-14), so the audit surface
# treats cost / velocity / prefix flagging as first-class events, not
# afterthought log lines.
# ---------------------------------------------------------------------------

SMS_PROVIDER_CONFIGURED: str = "sms_provider_configured"
"""Emitted at gateway startup the first time a regional SMS provider's
required env vars are detected + the provider is registered with the
verification registry. Payload: ``provider`` (str: 'sms_at' / 'sms_vonage'
/ 'sms_aliyun' / 'sms_infobip'), ``enabled_via`` (env var name)."""

SMS_PROVIDER_SEND: str = "sms_provider_send"
"""Emitted on every successful OTP send. Payload includes
``provider``, ``tenant_id``, ``destination_country`` (E.164 prefix
+ ISO country code if derivable), ``cost_estimate_usd`` (optional;
provider-dependent), ``request_sid``."""

SMS_PROVIDER_SEND_FAILED: str = "sms_provider_send_failed"
"""Emitted on every provider-side OTP send failure. Payload includes
``provider``, ``tenant_id``, ``destination_country``,
``failure_class`` (``invalid_number``/``rate_limited``/``provider_5xx``/``timeout``/``auth_failure``/``unknown``),
``provider_error_code`` (provider-specific), ``failure_message``."""

SMS_PROVIDER_AUTH_FAILURE: str = "sms_provider_auth_failure"
"""Emitted when a provider returns HTTP 401, 403, or a signature-
rejected response. Payload includes ``provider``,
``consecutive_failures`` (count within the 5-minute window). Three
in 5 minutes trips the per-provider circuit-breaker for 60 min;
the trip event emits one additional ``SMS_PROVIDER_SEND_FAILED`` row
with ``failure_class='auth_failure'``."""

SMS_PROVIDER_COST_CAP_HIT: str = "sms_provider_cost_cap_hit"
"""Emitted when one of the three cost guardrails (per-provider daily
cap, per-tenant daily cap, per-route rate-limit) blocks an OTP send.
Payload: ``provider`` (or 'any' for tenant-cap which is provider-
agnostic), ``cap_kind`` ('provider_daily' / 'tenant_daily' /
'rate_limit'), ``tenant_id`` (when relevant), ``observed_count``,
``cap_limit``. First hit per UTC day per (provider, tenant) is
THE row to alert on."""

SMS_DESTINATION_PREFIX_FLAGGED: str = "sms_destination_prefix_flagged"
"""Logging-only signal (v1) — emitted when an OTP send targets a
destination prefix that matches an entry in
``docs/ops/SMS_HIGH_RISK_PREFIXES.md`` (premium-rate / known-IRSF
prefixes). The send still proceeds in v1; the audit row gives
dashboards a heads-up so operators can investigate. Real IRSF
auto-block is deferred to 5.G.fraud per design doc §11. Payload:
``provider``, ``tenant_id``, ``destination_prefix`` (digits after
the '+'), ``flagged_reason`` (free text from the prefix list)."""

SMS_DESTINATION_VELOCITY_ANOMALY: str = "sms_destination_velocity_anomaly"
"""Logging-only signal (v1) — emitted when a single tenant ships
more than ``N`` SMS to a single destination prefix within ``W``
seconds (default N=10, W=60; tunable via env). The send still
proceeds in v1; dashboards alert. Real auto-block deferred. Payload:
``tenant_id``, ``destination_prefix``, ``count_in_window``,
``window_seconds``."""

SMS_NO_ELIGIBLE_CHANNEL: str = "sms_no_eligible_channel"
"""§5 #7 invariant signal — emitted when the router would have
selected an SMS channel but every SMS channel was filtered out by
strict-mode, NL-only routing, cost cap, Aliyun-not-eligible, or
circuit-breaker. The verification request fail-closes into
WhatsApp / email per the locked invariant. Payload: ``tenant_id``,
``destination_country``, ``filter_reasons`` (list of strings),
``fallback_chosen`` (the channel name the router proceeded with —
'email' / 'whatsapp' / 'none')."""


# ---------------------------------------------------------------------------
# Phase 6.0 Commit 6.0.1 — cognitive substrate scaffolding.
# Only #9 of the design doc §8.2 ten-kind list fires from 6.0.1 itself
# (capability_graph invariant check at module import). The remaining 9
# audit kinds register in Commit 6.0.8 alongside the admin PATCH endpoint.
# ---------------------------------------------------------------------------

COGNITIVE_CAPABILITY_GRAPH_INVARIANT_FAILED: str = "cognitive_capability_graph_invariant_failed"
"""Emitted from :func:`app.cognitive.capability_graph._check_invariants`
when the 13-sibling manifest fails an invariant: cycle, missing
dependency, self-loop, load-bearing-set mismatch, or count mismatch.

Payload: ``{reason, detail}``. ``org_id="_system_"`` because the check
runs at module import time before any tenant context exists.

The CI smoke gate ``python -c "import app.cognitive"`` consumes this:
any invariant failure raises :class:`CapabilityGraphInvariantFailed`
which fails the import and the CI step that runs it. The audit row is
emitted on a best-effort basis (DB may not be available at module-import
time during some CI configurations) — see capability_graph._emit_audit
for the graceful-degradation logic."""


# ---------------------------------------------------------------------------
# Phase 6.0 Commit 6.0.9 — cognitive substrate operator surface +
# downstream-wired audit kinds (per design doc §8.2).
#
# Of the 10 kinds in §8.2, #9 (cognitive_capability_graph_invariant_failed)
# already shipped in Commit 6.0.1. The remaining 9 register here so
# downstream phases (6.4 loop, 6.7 approval workflow, 6.8 cost-aware
# router, 7.6 Project Edit Mode, 8 evaluation infra) have audit-kind
# plumbing waiting for them.
#
# Plus one extra: COGNITIVE_FLAG_CHANGE_REJECTED for PATCH refusals,
# mirroring the WEBAUTHN_POLICY_CHANGE / WEBAUTHN_POLICY_CHANGE_REJECTED
# pair pattern from Commit 5.F.1.4.c.
# ---------------------------------------------------------------------------


COGNITIVE_FLAG_CHANGE: str = "cognitive_flag_change"
"""Emitted when the cognitive_flags PATCH endpoint successfully flips
a per-tenant cognitive feature flag. Payload: ``{tenant_id, flag_name,
old_value, new_value, reason}``. Four-gate enforcement (super_admin
RBAC + cognitive_flag_change step-up grant + SELECT FOR UPDATE +
audit-in-same-transaction) mirrors the 5.F.1.4.c webauthn_policy_change
pattern."""


COGNITIVE_FLAG_CHANGE_REJECTED: str = "cognitive_flag_change_rejected"
"""Emitted when the cognitive_flags PATCH endpoint refuses a flip
attempt. Payload: ``{tenant_id, flag_name, attempted_value, actor_user_id,
failure_class}``. failure_class values: ``super_admin_required`` /
``step_up_required`` / ``flag_name_unknown`` / ``concurrent_modification``.
Dashboards alert on rejection spikes."""


COGNITIVE_ROUTING_POLICY_PROPOSED: str = "cognitive_routing_policy_proposed"
"""Reserved for Phase 6.8 — emitted when a super_admin proposes a
TenantRoutingPolicy change via the cognitive/model_router admin
surface. Not fired in 6.0 itself."""


COGNITIVE_REFLECTION_WRITTEN: str = "cognitive_reflection_written"
"""Reserved for Phase 6.4 — emitted when the cognitive loop's reflect
step writes a typed ReflectionRow via cognitive/reflection +
cognitive/learning.ReflectionSink. Not fired in 6.0 itself."""


COGNITIVE_LEARNING_SINK_CALLED: str = "cognitive_learning_sink_called"
"""Reserved for Phase 6.4/6.7/6.8/7.6 — generic sink-call telemetry
for any of the 7 cognitive/learning planes. Payload includes
sink_kind. Not fired in 6.0 itself."""


COGNITIVE_DATASET_MANIFEST_ASSEMBLED: str = "cognitive_dataset_manifest_assembled"
"""Reserved for Phase 8 + future fine-tuning phases — emitted when
DatasetGovernanceGate.assemble succeeds. Payload: ``{dataset_id,
manifest_version, tenant_provenance}``. Not fired in 6.0 itself."""


COGNITIVE_ERASURE_CARRIED_THROUGH: str = "cognitive_erasure_carried_through"
"""Reserved for Phase 7.M GDPR Art. 17 erasure path — emitted when
``forget()`` is called on any learning sink row. Per Amendment §C
invariant #3 (right-to-erasure carries through to fine-tuned models).
Not fired in 6.0 itself."""


COGNITIVE_SOVEREIGNTY_BLOCK_TRIGGERED: str = "cognitive_sovereignty_block_triggered"
"""Reserved for Phase 6.8 — emitted when cognitive/model_router's
SovereigntyGate raises CloudRouteBlocked for a sovereignty_only=true
tenant. Per Amendment §B invariant #2 (sovereignty by construction).
Phase 7.R router-dashboard surfaces frequency. Not fired in 6.0
itself."""


COGNITIVE_CROSS_TENANT_LEAK_BLOCKED: str = "cognitive_cross_tenant_leak_blocked"
"""Reserved for Phase 6.4/6.7/6.8 — emitted when a learning sink
raises CrossTenantLearningLeak (Amendment §C invariant #1). Highest-
severity defensive signal — every emission is investigated. Not
fired in 6.0 itself (default sinks raise locally; downstream
production sinks emit the audit row)."""


COGNITIVE_LOOP_STEP_EMITTED: str = "cognitive_loop_step_emitted"
"""Reserved for Phase 6.4 — emitted by the cognitive loop's
Observable.record on every step transition. Payload includes step
name + status. Used by Phase 7.A agent dashboard. Not fired in 6.0
itself."""


# ---------------------------------------------------------------------------
# Phase 6.1 Commit 6.1.1 — memory engine expansion audit kinds.
#
# Five new kinds register here so the bus methods landing in 6.1.4 /
# 6.1.5 / 6.1.6 / 6.1.8 have audit-kind plumbing waiting for them.
# All five are tenant-scoped, no super_admin step-up involved.
#
# Per design doc §18.2 + the operator caution 2026-05-16
# ("continuity quality + false-drop rate are monitored via audit-row
# aggregation"), the COGNITIVE_MEMORY_WRITE_DROPPED_LOW_IMPORTANCE
# row is the load-bearing signal Phase 8 dashboards consume to detect
# "system is over-filtering / dropping high-signal memory" patterns.
# ---------------------------------------------------------------------------


COGNITIVE_MEMORY_LINEAGE_RECORDED: str = "cognitive_memory_lineage_recorded"
"""Emitted by ``MemoryBus.record_consumption`` for every edge written
to ``memory_lineage_edge``. Payload: ``{consumer_id, source_ids,
agent_id, run_id, consumption_kind}``. Phase 6.1.4 wires this from
the bus. Phase 8 dashboards aggregate to surface lineage-graph
density per tenant."""


COGNITIVE_MEMORY_ARTIFACT_ATTACHED: str = "cognitive_memory_artifact_attached"
"""Emitted by ``MemoryBus.attach_artifact`` for every row written to
``memory_artifact``. Payload: ``{memory_id, artifact_kind, mime_type,
size_bytes}``. Phase 6.1.5 wires this. Surface for storage-cost
attribution + per-tenant multimodal-volume dashboards."""


COGNITIVE_MEMORY_COMPACTION_COMPLETED: str = "cognitive_memory_compaction_completed"
"""Emitted by the memory compaction job when a run completes
successfully. Payload: ``{job_run_id, tenant_id, rows_examined,
rows_compacted, rows_forgotten, high_signal_preserved}``. Phase
6.1.8 wires this.

The ``high_signal_preserved`` field is the load-bearing
continuity-validation signal — dashboards alert if this drops
suspiciously, addressing the operator caution 2026-05-16 ('the
goal is not minimal memory; the goal is high-signal memory')."""


COGNITIVE_MEMORY_COMPACTION_REJECTED: str = "cognitive_memory_compaction_rejected"
"""Emitted when a compaction request is refused. Payload:
``{tenant_id, job_run_id, failure_class, failure_message}``.
``failure_class`` values:
``cross_tenant_attempt`` / ``rate_limited`` / ``tenant_under_freeze``
/ ``unexpected_exception``. Phase 6.1.8 wires this."""


COGNITIVE_MEMORY_WRITE_DROPPED_LOW_IMPORTANCE: str = "cognitive_memory_write_dropped_low_importance"
"""Emitted when a memory write is dropped at the gate because its
LLM-judged importance fell below
:data:`app.memory.limits.IMPORTANCE_WRITE_THRESHOLD` AND the writer
did NOT set ``force_persist=True``. Payload: ``{tenant_id,
intended_kind, importance_score, threshold, payload_size_bytes,
high_signal_classes_observed}``.

Phase 6.1.8 wires this. The operator caution 2026-05-16 hinges on
this audit kind — dashboards aggregate the row to validate that
selective-memory discipline is not pruning continuity-critical
signal. False-drop investigations start here."""


# ---------------------------------------------------------------------------
# Phase 6.2 Commit 6.2.1 — Timeline Intelligence Engine audit kinds.
#
# Four new kinds register here so the production paths landing in
# 6.2.2 / 6.2.3 / 6.2.4 have audit-kind plumbing waiting. All four
# are tenant-scoped, no super_admin step-up involved.
# ---------------------------------------------------------------------------


COGNITIVE_TIMELINE_EVENT_APPENDED: str = "cognitive_timeline_event_appended"
"""Emitted by every ``TimelineWriter.append`` call. Payload:
``{tenant_id, event_id, kind, project_id, actor, parent_event_id}``.
Phase 6.2.2 wires this. Phase 8 dashboards aggregate event volumes
per tenant + per kind."""


COGNITIVE_TIMELINE_DEADLINE_DECLARED: str = "cognitive_timeline_deadline_declared"
"""Emitted by every ``TimelineWriter.declare_deadline`` call. Payload:
``{tenant_id, deadline_id, due_at, severity, project_id}``. Phase
6.2.2 wires this. Phase 7.T deadline-dashboard surfaces severity
distributions."""


COGNITIVE_TIMELINE_UNRESOLVED_MARKED: str = "cognitive_timeline_unresolved_marked"
"""Emitted by every ``TimelineWriter.mark_unresolved`` call. Payload:
``{tenant_id, item_id, kind, raised_at, age_score}``. Phase 6.2.2
wires this."""


COGNITIVE_TIMELINE_CAUSAL_LINK_INFERRED: str = "cognitive_timeline_causal_link_inferred"
"""Emitted when ``CausalLinkResolver.infer_new_links`` produces a new
link with confidence > 0.5. Payload: ``{tenant_id, link_id,
from_event_id, to_event_id, relation, confidence, heuristic}``.
Phase 6.2.4 wires this. Phase 8 dashboards track inference accuracy
drift via confidence distribution + downstream evidence-ref
correlation."""

# ---------------------------------------------------------------------------
# Phase 6.4 Commit 6.4.1 — cognitive-loop substrate audit kinds.
#
# Four new kinds register here so the production loop wiring landing
# in 6.4.2 / 6.4.3 / 6.4.4 / 6.4.5 has audit-kind plumbing waiting
# for it. All four are tenant-scoped, no super_admin step-up
# involved.
#
# A fifth kind (``cognitive_loop_step_emitted``) was reserved in
# Phase 6.0.9 and covers per-step transition emission.
#
# Per PHASE_06_4_DESIGN.md §6 + Operating Principle 7 (per-iteration
# + per-step observability).
# ---------------------------------------------------------------------------


COGNITIVE_LOOP_ITERATION_STARTED: str = "cognitive_loop_iteration_started"
"""Emitted at the start of every :meth:`CognitiveLoop.iterate` call
on the flag-ON path. Payload: ``{tenant_id, iteration_id, ctx_summary,
prepared_at}``. Phase 6.4.2 wires this."""


COGNITIVE_LOOP_ITERATION_COMPLETED: str = "cognitive_loop_iteration_completed"
"""Emitted at iteration return when ``decision=COMPLETE``. Payload:
``{tenant_id, iteration_id, step_count, wall_clock_seconds,
summary}``. Phase 6.4.2 wires this. Phase 7.A agent dashboard
surfaces completion-rate trends."""


COGNITIVE_LOOP_ITERATION_ESCALATED: str = "cognitive_loop_iteration_escalated"
"""Emitted at iteration return when ``decision=ESCALATE``. Payload:
``{tenant_id, iteration_id, checkpoint_id, reason, awaiting_approval}``.
Phase 6.4.4 wires this (act-step approval-gate). Phase 6.7 approval
workflow consumes this signal to enqueue the human-in-the-loop
review."""


COGNITIVE_LOOP_ITERATION_STALLED: str = "cognitive_loop_iteration_stalled"
"""Emitted at iteration return when ``decision=STALL``. Payload:
``{tenant_id, iteration_id, reason, exception_class}``. The
``reason`` field distinguishes flag-off (``"cognitive_loop_disabled"``),
budget exhaustion (``"loop_steps_per_iteration_exceeded"`` /
``"loop_wall_clock_exceeded"``), and blocker-detected stalls.
Phase 6.4.2 wires the budget-stall paths; flag-off short-circuit
is wired in this commit via DefaultCognitiveLoop."""


COGNITIVE_LOOP_ITERATION_CONTINUED: str = "cognitive_loop_iteration_continued"
"""Emitted at iteration return when the governed VERIFY→completion transition
downgrades a proposed COMPLETE to ``decision=CONTINUE`` (WP-11). Payload:
``{tenant_id, iteration_id, reason, checkpoint_id, verdict_id, verify_verdict,
resumable}``. A CONTINUE means every step succeeded but VERIFY withheld
completion (no proven PASS backing the applied effect); the iteration writes a
resumable ``loop_checkpoint`` (current_step='verify', ACT preserved as done so a
resume never re-applies the effect) and records this observable terminal event
with the bound verdict/marker identity — never raw payloads. Fail-closed for
completion: CONTINUE is never silently converted to COMPLETE or an unobservable
stall."""

# ---------------------------------------------------------------------------
# Phase 6.3 Commit 6.3.1 — Human Concept Understanding audit kinds.
#
# 5 new kinds register here so the production wiring landing in
# 6.3.2 / 6.3.3 / 6.3.4 has audit-kind plumbing waiting for it.
# All five are tenant-scoped, no super_admin step-up involved.
#
# Per PHASE_06_3_DESIGN.md §6 + Operating Principle 7
# (observability + behavioural-pattern discipline).
# ---------------------------------------------------------------------------


COGNITIVE_CONCEPT_GOAL_DECLARED: str = "cognitive_concept_goal_declared"
"""Emitted by every :meth:`GoalStackWriter.declare_goal` call.
Payload: ``{tenant_id, goal_id, user_id, provenance, priority,
deadline_id}``. Phase 6.3.2 wires this. Phase 7.A agent dashboard
groups by provenance for inferred-vs-user-asserted ratio."""


COGNITIVE_CONCEPT_GOAL_STATUS_CHANGED: str = "cognitive_concept_goal_status_changed"
"""Emitted by every :meth:`GoalStackWriter.update_status` call.
Payload: ``{tenant_id, goal_id, old_status, new_status, user_id}``.
Phase 6.3.2 wires this."""


COGNITIVE_CONCEPT_INTENT_SIGNAL_DETECTED: str = "cognitive_concept_intent_signal_detected"
"""Emitted when :meth:`IntentSignalDetector.detect` returns a non-None
signal. Payload: ``{tenant_id, signal_id, user_id, shape, confidence,
evidence_refs_count}``. Phase 6.3.3 wires this. Behavioural-pattern
discipline: ``shape`` describes the observable pattern, not an
emotional state."""


COGNITIVE_CONCEPT_STRESS_SIGNAL_DETECTED: str = "cognitive_concept_stress_signal_detected"
"""Emitted when :meth:`StressSignalDetector.detect` returns a non-None
signal. Payload: ``{tenant_id, signal_id, user_id, pattern,
confidence, evidence_refs_count}``. Phase 6.3.3 wires this.
Behavioural-pattern discipline: ``pattern`` describes the observable
urgency/overload shape, NOT a claim that the agent or user "feels"
anything. ADR 0011 §3 + design doc §8."""


COGNITIVE_CONCEPT_TRUST_SCORE_UPDATED: str = "cognitive_concept_trust_score_updated"
"""Emitted on Bayesian trust-score update. Payload: ``{tenant_id,
user_id, action_class, old_score, new_score, observed_outcome,
sample_size}``. Phase 6.3.4 wires the update path; Phase 6.7
approval workflow + Phase 7.6 Project Edit Mode are the authorised
update sources in v1."""

# ---------------------------------------------------------------------------
# Phase 6.5 Commit 6.5.1 — Multi-agent roles audit kinds.
#
# 5 new kinds register here so the production wiring in 6.5.2 / 6.5.3
# / 6.5.4 / 6.5.5 has audit-kind plumbing waiting. All tenant-scoped.
#
# Per PHASE_06_5_DESIGN.md section 6 + Operating Principle 7
# (observability + behavioural-discipline patterns).
# ---------------------------------------------------------------------------


COGNITIVE_ROLE_DECLARED: str = "cognitive_role_declared"
"""Emitted by every :meth:`RoleRegistry.declare_role` call.
Payload: ``{tenant_id, role_id, kind, name, declared_by}``.
Phase 6.5.2 wires this."""


COGNITIVE_ROLE_AUTO_SEEDED: str = "cognitive_role_auto_seeded"
"""Emitted ONCE per tenant when lazy auto-seed populates the 11
canonical roles on first :meth:`list_roles` call. Payload:
``{tenant_id, seeded_role_count}``. Phase 6.5.2 wires this.
Phase 7.M admin dashboard surfaces auto-seed events for
tenant-onboarding telemetry."""


COGNITIVE_TOOL_REGISTERED: str = "cognitive_tool_registered"
"""Emitted when a tool catalog row is inserted (seed or admin
surface). Payload: ``{tenant_id, tool_id, tool_name, category,
risk_class, sandbox_default}``. Phase 6.5.3 wires this."""


COGNITIVE_ROLE_RESOLVED_FOR_ACTION: str = "cognitive_role_resolved_for_action"
"""Emitted by :meth:`RoleResolver.resolve_role_for_action` on
non-None resolution. Payload: ``{tenant_id, action_class,
resolved_role_kind, resolver_version}``. Phase 6.5.2 wires this.
Phase 7.A agent dashboard surfaces action-to-role distribution."""


COGNITIVE_DECISION_PATTERN_FILTERED_BY_ROLE: str = "cognitive_decision_pattern_filtered_by_role"
"""RESERVED for Phase 6.6 emission. The role_id filter seam ships
in 6.5.5 as no-op (returns all patterns unfiltered). Phase 6.6
permission engine wires actual filtering + emits this audit row
per pattern dropped. Payload (when wired):
``{tenant_id, user_id, role_id, dimension, dropped_count}``."""


# ---------------------------------------------------------------------------
# Phase 6.6.1 — agent permission engine audit kinds.
# ---------------------------------------------------------------------------


COGNITIVE_ROLE_TOOL_NOT_IN_ACL_BLOCKED: str = "cognitive_role_tool_not_in_acl_blocked"
"""Emitted by the cognitive-loop act-step when the resolved role's
:class:`ToolACL` does not permit the attempted tool. Refusal is
structural — the act-step returns
``LoopStepResult(status=LoopStepStatus.STALL)`` with
``metadata[FAIL_CLOSED_MARKER_KEY]`` populated. Payload:
``{tenant_id, role_id, role_kind, tool_id, tool_category, risk_class,
iteration_id}``. Phase 6.6.4 wires emission. Phase 7.K approval-queue
UI surfaces blocked-tool events for operator review."""


COGNITIVE_CLAIM_UNVERIFIED_BLOCKED: str = "cognitive_claim_unverified_blocked"
"""RESERVED for Phase 6.8 emission. Registered in 6.6.1 so downstream
consumers (Phase 6.7 approval queue, Phase 7.M memory inspector) can
plan around the named audit surface from Phase 6.6 onward. Phase 6.8
cost-aware model router consumes the ``verification_required`` marker
on the 4 seed roles (RESEARCHER / CURATOR / APPROVER /
SAFETY_REVIEWER) + emits this audit kind when real-time search or
verified knowledge-base lookup fails to substantiate a claim. Payload
(when wired): ``{tenant_id, role_id, role_kind, claim_id,
claim_summary, verification_path, iteration_id}``. The audit row
records the fail-closed event; the response surface signals the user
via ``fail_closed_marker.trigger="claim_unverified_pending_6_8"``.

See :doc:`adr/0014-strict-accuracy-fail-closed-protocol` + Operating
Principle 11 in :doc:`ROADMAP` for the non-negotiable doctrine binding
this audit kind."""


# ---------------------------------------------------------------------------
# Phase 6.7 Commit 6.7.1 — approval-workflow audit kinds.
# Per PHASE_06_7_DESIGN.md §7. REGISTERED ONLY — emission lives in 6.7.2
# (granted / rejected / expired) and 6.7.3 (auto_decided_by_safety_reviewer).
# ---------------------------------------------------------------------------

COGNITIVE_APPROVAL_GRANTED: str = "cognitive_approval_granted"
"""Emitted when a human reviewer approves a checkpoint via
``ApprovalDecider.decide(decision=APPROVED, ...)``. Wired in
Phase 6.7.2. Payload: ``checkpoint_id``, ``decided_by_role_id``,
``decision_rationale``, ``decided_at``."""

COGNITIVE_APPROVAL_REJECTED: str = "cognitive_approval_rejected"
"""Emitted when a human reviewer rejects a checkpoint via
``ApprovalDecider.decide(decision=REJECTED, ...)``. Wired in
Phase 6.7.2. Payload: ``checkpoint_id``, ``decided_by_role_id``,
``decision_rationale``, ``decided_at``."""

COGNITIVE_APPROVAL_AUTO_DECIDED_BY_SAFETY_REVIEWER: str = (
    "cognitive_approval_auto_decided_by_safety_reviewer"
)
"""Emitted when ``SafetyReviewerAutoDecider`` auto-decides per the
Phase 6.7 Q1-A three-gate AND chain (per-tenant flag + warning-only
severity + REVERSIBLE step). Wired in Phase 6.7.3. Payload includes
gate-evaluation rationale so the audit row is self-explanatory."""

COGNITIVE_APPROVAL_EXPIRED: str = "cognitive_approval_expired"
"""Emitted on lazy on-read expiry when
``captured_at + approval_timeout_hours < now``. Wired in Phase 6.7.2
(queue reader writes the expired ``approval_decision`` row + emits
the audit + drops from pending list). Payload: ``checkpoint_id``,
``captured_at``, ``approval_timeout_hours``, ``expired_at``."""
