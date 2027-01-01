"""Phase 6.1 Commit 6.1.1 — memory engine expansion.

Lands the three-axis composition model on the durable memory layer:

* Adds ``cognitive_category`` to the 4 existing storage-layer tables
  (``memory_episodic``, ``memory_semantic``, ``memory_procedural``,
  ``memory_reflective``) with a backfill that maps storage layer →
  default category, then enforces ``NOT NULL`` + CHECK constraint to
  the 8 cognitive categories.

* Creates 10 production tables for the new substrate:

  - ``memory_engineering``         — engineering-kind overlay rows
  - ``memory_lineage_edge``        — first-class lineage edges
  - ``memory_artifact``            — multimodal artifact association
  - ``memory_reflection_link``     — first-class reflection→consumer edges
  - ``memory_preference``          — preference cognitive-category rows
  - ``memory_temporal``            — temporal cognitive-category rows
  - ``memory_relational_evolution``— relational evolution rows
  - ``memory_emotional_contextual``— emotional-contextual rows (governed)
  - ``memory_project_assignment``  — project cognitive-category links
  - ``memory_compaction_audit``    — compaction-job audit rows

* Creates 3 reserved Tier-2 stub tables. Per doctrine §16.5, **no
  Phase 6.1 code path writes to these tables** — they exist as schema
  foundations only. Property test in 6.1.7 asserts zero writes from 6.1
  code:

  - ``failure_signature_stub``
  - ``recovery_strategy_stub``
  - ``regression_signature_stub``

**Anti-collapse invariant** (ADR 0008): the 8 cognitive categories are
foundational; the 9 engineering kinds are an OPTIONAL overlay that
composes on top of the foundational layer. Every row in
``memory_engineering`` cites a parent ``memory_id`` whose foundational
``cognitive_category`` is set.

**High-signal preservation** (operator caution 2026-05-16): schema-
level defaults preserve continuity-critical signals:

* ``memory_preference.force_persist`` DEFAULT TRUE — preferences
  survive compaction by default.
* ``memory_preference.decay_floor`` DEFAULT 0.5 — high decay floor
  resists composite-score erosion.
* ``memory_emotional_contextual.ttl_at`` REQUIRED + 7-day hard cap —
  emotional layer remains tightly bounded per operator §14.3.
* ``memory_engineering.force_persist`` DEFAULT FALSE; application layer
  flips to TRUE for ``architectural_decision`` / ``constraint_history``
  / ``human_preference`` engineering kinds.
* ``memory_compaction_audit.high_signal_preserved`` column —
  observability surface for "compaction did not drop continuity-
  critical rows".

**Bounded execution** (operator invariant #5): all limit enforcement
lives in ``app/memory/limits.py`` (constants + typed exceptions). The
schema reflects only what the DB itself enforces (CHECK constraints
on enums, NOT NULL on continuity-critical columns, TTL hard cap is
enforced in app code at write time).

**Operator-locked answers to design-doc §23.2 open questions**:

  Q1 (cognitive_category storage choice): COLUMN on existing tables.
     Implemented via ALTER TABLE + backfill + NOT NULL.
  Q2 (IMPORTANCE_WRITE_THRESHOLD): 2.0 initial default — env-
     configurable in ``app/memory/limits.py``; not a schema concern.
  Q3 (MAX_ACTIVE_MEMORIES_PER_TENANT): 10M as storage upper bound;
     ``MAX_RECALL_CANDIDATE_POOL=200`` + ``MAX_RECALL_FINAL_K=12``
     bound the active recall window separately. Not schema-enforced.
  Q4 (memory_temporal vs cognitive/timeline overlap): 6.1 owns the
     persistence layer; 6.2 consumes/reads.
  Q5 (engineering ``human_preference`` vs cognitive ``preference``):
     intentional distinction. ``memory_preference`` carries the
     cognitive-category row; ``memory_engineering`` with
     ``engineering_kind='human_preference'`` carries the engineering-
     domain payload.

**SQL safety** (5.F migration 0018 / 0021 / 0022 lesson): uses only
``op.create_table()``, ``op.add_column()``, ``op.create_index()``,
``op.execute()`` for the backfill (literal SQL with no user input),
and ``sa.CheckConstraint`` objects. Backfill SQL hard-codes the
storage-layer → category mapping; no user data is interpolated.

**Reversibility**: ``downgrade()`` drops all 13 new tables in reverse
dependency order, then drops the ``cognitive_category`` column from
the 4 existing tables. Data on the new tables is lost on rollback;
Phase 6.1 ships dormant-by-flag so no production traffic flows
through the new substrate under Phase A.

Per Commit 0.1 ratchet note (2026-05-14), this migration MUST be
exercised via ``scripts/ops/dry_run_0023_on_vps.sh`` against a
production-schema sandbox before push.

Revision ID: 0023_memory_engine_expansion
Revises: 0022_cognitive_layer_flags
Create Date: 2026-05-16
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0023_memory_engine_expansion"
down_revision = "0022_cognitive_layer_flags"
branch_labels = None
depends_on = None


# ---------------------------------------------------------------------------
# Cognitive categories — operator-locked at 2026-05-16 (anti-collapse
# invariant; 8 foundational categories must remain first-class equal).
# Mirrored in app.memory.types.MemoryCategory and the ORM in
# app.db.cognitive_memory_models. Property test in
# tests/cognitive/test_memory_schema.py asserts the three copies stay
# in lockstep.
# ---------------------------------------------------------------------------

_COGNITIVE_CATEGORIES: tuple[str, ...] = (
    "semantic",
    "episodic",
    "procedural",
    "project",
    "preference",
    "temporal",
    "relational",
    "emotional_contextual",
)

_ENGINEERING_KINDS: tuple[str, ...] = (
    "repository",
    "operational",
    "failure",
    "reasoning_lineage",
    "architectural_decision",
    "deployment",
    "causal_event",
    "human_preference",
    "constraint_history",
)

_ARTIFACT_KINDS: tuple[str, ...] = (
    "text",
    "document",
    "audio",
    "image",
    "video",
    "code",
    "structured",
)

_CONSUMPTION_KINDS: tuple[str, ...] = (
    "recalled",
    "consolidated_from",
    "reflected_from",
    "cited_in_response",
    "used_in_plan_step",
    "fed_to_constraint_check",
    "supplied_artifact",
)

_EMOTIONAL_SIGNAL_KINDS: tuple[str, ...] = (
    "interaction_tone",
    "frustration_indicator",
    "urgency_indicator",
    "conversational_pacing",
)

# Storage-layer → default cognitive_category mapping used by the
# backfill. Storage layer "reflective" maps to "semantic" because
# reflections are higher-order semantic beliefs per memory.md.
_BACKFILL_CATEGORY: dict[str, str] = {
    "memory_episodic": "episodic",
    "memory_semantic": "semantic",
    "memory_procedural": "procedural",
    "memory_reflective": "semantic",
}


def _quoted_in(values: tuple[str, ...]) -> str:
    """Return ``'a', 'b', ...`` SQL fragment for an IN clause."""
    return ", ".join(f"'{v}'" for v in sorted(values))


def _check_in(column: str, values: tuple[str, ...], name: str) -> sa.CheckConstraint:
    return sa.CheckConstraint(
        f"{column} IN ({_quoted_in(values)})",
        name=name,
    )


def upgrade() -> None:
    # -----------------------------------------------------------------
    # Part 1 — add cognitive_category to the 4 existing storage-layer
    # tables. ALTER TABLE + backfill + NOT NULL + CHECK constraint.
    # -----------------------------------------------------------------
    for table_name, default_category in _BACKFILL_CATEGORY.items():
        op.add_column(
            table_name,
            sa.Column(
                "cognitive_category",
                sa.String(length=32),
                nullable=True,
            ),
        )
        # Backfill — literal storage-layer-to-category mapping.
        # No user-controlled values interpolated; safe SQL.
        op.execute(
            f"UPDATE {table_name} "
            f"SET cognitive_category = '{default_category}' "
            f"WHERE cognitive_category IS NULL"
        )
        op.alter_column(
            table_name,
            "cognitive_category",
            existing_type=sa.String(length=32),
            nullable=False,
        )
        op.create_check_constraint(
            f"ck_{table_name}_cognitive_category",
            table_name,
            f"cognitive_category IN ({_quoted_in(_COGNITIVE_CATEGORIES)})",
        )
        op.create_index(
            f"ix_{table_name}_tenant_category",
            table_name,
            ["tenant_id", "cognitive_category"],
        )

    # -----------------------------------------------------------------
    # Part 2 — engineering-kind overlay table.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_engineering",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("memory_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column(
            "engineering_kind",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "cognitive_category",
            sa.String(length=32),
            nullable=False,
            comment=(
                "Anti-collapse: every engineering row also carries the "
                "foundational cognitive_category of its parent memory."
            ),
        ),
        sa.Column(
            "payload",
            sa.JSON(),
            nullable=False,
        ),
        sa.Column(
            "force_persist",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
            comment=(
                "High-signal preservation: architectural_decision / "
                "constraint_history / human_preference engineering kinds "
                "have this flipped to TRUE at write time."
            ),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        _check_in(
            "engineering_kind",
            _ENGINEERING_KINDS,
            "ck_memory_engineering_kind",
        ),
        _check_in(
            "cognitive_category",
            _COGNITIVE_CATEGORIES,
            "ck_memory_engineering_category",
        ),
    )
    op.create_index(
        "ix_memory_engineering_tenant_kind_time",
        "memory_engineering",
        ["tenant_id", "engineering_kind", "created_at"],
    )
    op.create_index(
        "ix_memory_engineering_memory",
        "memory_engineering",
        ["memory_id"],
    )

    # -----------------------------------------------------------------
    # Part 3 — first-class lineage edges.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_lineage_edge",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("consumer_id", sa.String(length=64), nullable=False),
        sa.Column("source_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column(
            "consumption_kind",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column("agent_id", sa.String(length=64), nullable=True),
        sa.Column("run_id", sa.String(length=64), nullable=True),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        _check_in(
            "consumption_kind",
            _CONSUMPTION_KINDS,
            "ck_memory_lineage_edge_kind",
        ),
    )
    op.create_index(
        "ix_memory_lineage_edge_consumer",
        "memory_lineage_edge",
        ["consumer_id", "recorded_at"],
    )
    op.create_index(
        "ix_memory_lineage_edge_source",
        "memory_lineage_edge",
        ["source_id", "recorded_at"],
    )
    op.create_index(
        "ix_memory_lineage_edge_tenant",
        "memory_lineage_edge",
        ["tenant_id"],
    )

    # -----------------------------------------------------------------
    # Part 4 — multimodal artifact association.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_artifact",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("memory_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column(
            "artifact_kind",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "storage_ref",
            sa.String(length=1024),
            nullable=False,
            comment="MinIO path / URL / inline-structured payload pointer.",
        ),
        sa.Column("mime_type", sa.String(length=128), nullable=True),
        sa.Column("size_bytes", sa.BigInteger(), nullable=True),
        sa.Column(
            "artifact_metadata",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        _check_in(
            "artifact_kind",
            _ARTIFACT_KINDS,
            "ck_memory_artifact_kind",
        ),
    )
    op.create_index(
        "ix_memory_artifact_memory",
        "memory_artifact",
        ["memory_id"],
    )
    op.create_index(
        "ix_memory_artifact_tenant_kind",
        "memory_artifact",
        ["tenant_id", "artifact_kind"],
    )

    # -----------------------------------------------------------------
    # Part 5 — first-class reflection links.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_reflection_link",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("source_memory_id", sa.String(length=64), nullable=False),
        sa.Column("reflection_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_memory_reflection_link_source",
        "memory_reflection_link",
        ["source_memory_id"],
    )
    op.create_index(
        "ix_memory_reflection_link_reflection",
        "memory_reflection_link",
        ["reflection_id"],
    )
    op.create_index(
        "ix_memory_reflection_link_tenant",
        "memory_reflection_link",
        ["tenant_id"],
    )

    # -----------------------------------------------------------------
    # Part 6 — preference cognitive-category rows.
    # High-signal preservation defaults applied here.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_preference",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=True),
        sa.Column("preference_axis", sa.String(length=128), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.Column(
            "confidence",
            sa.Float(),
            nullable=False,
            server_default="1.0",
        ),
        sa.Column("provenance", sa.Text(), nullable=True),
        sa.Column("superseded_by", sa.String(length=64), nullable=True),
        sa.Column(
            "revision_history",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "decay_floor",
            sa.Float(),
            nullable=False,
            server_default="0.5",
            comment="High-signal preservation: preferences resist decay.",
        ),
        sa.Column(
            "force_persist",
            sa.Boolean(),
            nullable=False,
            server_default=sa.true(),
            comment="High-signal preservation default.",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "last_accessed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "access_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.create_index(
        "ix_memory_preference_tenant_axis",
        "memory_preference",
        ["tenant_id", "preference_axis"],
    )
    op.create_index(
        "ix_memory_preference_user",
        "memory_preference",
        ["user_id"],
    )

    # -----------------------------------------------------------------
    # Part 7 — temporal cognitive-category rows.
    # 6.1 owns the persistence layer; Phase 6.2 consumes.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_temporal",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("memory_id", sa.String(length=64), nullable=True),
        sa.Column(
            "event_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "related_event_ids",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "temporal_anchor",
            sa.String(length=255),
            nullable=True,
            comment="e.g. 'before deploy_5', 'during outage_2026_05_14'",
        ),
        sa.Column("duration_seconds", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_memory_temporal_tenant_event_at",
        "memory_temporal",
        ["tenant_id", "event_at"],
    )

    # -----------------------------------------------------------------
    # Part 8 — relational evolution rows.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_relational_evolution",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("subject_entity_id", sa.String(length=64), nullable=False),
        sa.Column("predicate", sa.String(length=128), nullable=False),
        sa.Column("object_entity_id", sa.String(length=64), nullable=False),
        sa.Column(
            "valid_from",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "valid_to",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="None = currently true.",
        ),
        sa.Column(
            "confidence",
            sa.Float(),
            nullable=False,
            server_default="1.0",
        ),
        sa.Column("superseded_by", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_memory_relational_evolution_tenant_subject",
        "memory_relational_evolution",
        ["tenant_id", "subject_entity_id", "valid_from"],
    )
    op.create_index(
        "ix_memory_relational_evolution_tenant_object",
        "memory_relational_evolution",
        ["tenant_id", "object_entity_id", "valid_from"],
    )

    # -----------------------------------------------------------------
    # Part 9 — emotional-contextual rows (GOVERNED per operator §14).
    # 4-value signal_kind allow-list enforced via CHECK + Pydantic.
    # TTL required; 7-day hard cap enforced in app code at write time.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_emotional_contextual",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=True),
        sa.Column(
            "signal_kind",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "observed_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "evidence_refs",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "ttl_at",
            sa.DateTime(timezone=True),
            nullable=False,
            comment=(
                "Mandatory expiry — short retention by design. App-layer "
                "writers enforce 7-day hard cap per limits.py."
            ),
        ),
        sa.Column(
            "decay_floor",
            sa.Float(),
            nullable=False,
            server_default="0.0",
            comment="No pinning permitted — emotional signals always decay.",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        _check_in(
            "signal_kind",
            _EMOTIONAL_SIGNAL_KINDS,
            "ck_memory_emotional_contextual_signal_kind",
        ),
        sa.CheckConstraint(
            "decay_floor = 0.0",
            name="ck_memory_emotional_contextual_no_pinning",
        ),
    )
    op.create_index(
        "ix_memory_emotional_contextual_tenant_ttl",
        "memory_emotional_contextual",
        ["tenant_id", "ttl_at"],
    )
    op.create_index(
        "ix_memory_emotional_contextual_user_observed",
        "memory_emotional_contextual",
        ["user_id", "observed_at"],
    )

    # -----------------------------------------------------------------
    # Part 10 — project-scoped context links.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_project_assignment",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column("memory_id", sa.String(length=64), nullable=False),
        sa.Column(
            "scope",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column(
            "related_memories",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "last_active_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "scope IN ("
            "'current_focus', 'in_flight_work', 'goal', "
            "'blocked_item', 'completed'"
            ")",
            name="ck_memory_project_assignment_scope",
        ),
    )
    op.create_index(
        "ix_memory_project_assignment_tenant_project",
        "memory_project_assignment",
        ["tenant_id", "project_id"],
    )
    op.create_index(
        "ix_memory_project_assignment_memory",
        "memory_project_assignment",
        ["memory_id"],
    )

    # -----------------------------------------------------------------
    # Part 11 — compaction audit rows.
    # high_signal_preserved column = operator continuity-validation signal.
    # -----------------------------------------------------------------
    op.create_table(
        "memory_compaction_audit",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("job_run_id", sa.String(length=64), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "rows_examined",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
        sa.Column(
            "rows_compacted",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
        sa.Column(
            "rows_forgotten",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
        sa.Column(
            "high_signal_preserved",
            sa.Integer(),
            nullable=False,
            server_default="0",
            comment=(
                "Operator caution 2026-05-16: count of force_persist / "
                "preference / architectural_decision rows surviving "
                "compaction. Continuous-validation observability surface "
                "for 'goal is high-signal memory, not minimal memory'."
            ),
        ),
        sa.Column(
            "summary",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
    )
    op.create_index(
        "ix_memory_compaction_audit_tenant_started",
        "memory_compaction_audit",
        ["tenant_id", "started_at"],
    )
    op.create_index(
        "ix_memory_compaction_audit_job",
        "memory_compaction_audit",
        ["job_run_id"],
    )

    # -----------------------------------------------------------------
    # Part 12 — RESERVED Tier-2 stub tables (no production logic).
    # Property test in 6.1.7 asserts zero writes from 6.1 code.
    # -----------------------------------------------------------------
    op.create_table(
        "failure_signature_stub",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("signature_hash", sa.String(length=128), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column(
            "observed_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
        sa.Column(
            "last_observed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_failure_signature_stub_tenant_kind",
        "failure_signature_stub",
        ["tenant_id", "kind"],
    )

    op.create_table(
        "recovery_strategy_stub",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column(
            "applies_to_kinds",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "steps",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "success_rate",
            sa.Float(),
            nullable=False,
            server_default="0.0",
        ),
        sa.Column(
            "sample_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_recovery_strategy_stub_tenant",
        "recovery_strategy_stub",
        ["tenant_id"],
    )

    op.create_table(
        "regression_signature_stub",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("regression_kind", sa.String(length=64), nullable=False),
        sa.Column(
            "test_targets",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "observed_in_runs",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_regression_signature_stub_tenant_kind",
        "regression_signature_stub",
        ["tenant_id", "regression_kind"],
    )


def downgrade() -> None:
    # Reserved stubs first.
    op.drop_index(
        "ix_regression_signature_stub_tenant_kind",
        table_name="regression_signature_stub",
    )
    op.drop_table("regression_signature_stub")
    op.drop_index(
        "ix_recovery_strategy_stub_tenant",
        table_name="recovery_strategy_stub",
    )
    op.drop_table("recovery_strategy_stub")
    op.drop_index(
        "ix_failure_signature_stub_tenant_kind",
        table_name="failure_signature_stub",
    )
    op.drop_table("failure_signature_stub")

    # Production tables.
    op.drop_index(
        "ix_memory_compaction_audit_job",
        table_name="memory_compaction_audit",
    )
    op.drop_index(
        "ix_memory_compaction_audit_tenant_started",
        table_name="memory_compaction_audit",
    )
    op.drop_table("memory_compaction_audit")

    op.drop_index(
        "ix_memory_project_assignment_memory",
        table_name="memory_project_assignment",
    )
    op.drop_index(
        "ix_memory_project_assignment_tenant_project",
        table_name="memory_project_assignment",
    )
    op.drop_table("memory_project_assignment")

    op.drop_index(
        "ix_memory_emotional_contextual_user_observed",
        table_name="memory_emotional_contextual",
    )
    op.drop_index(
        "ix_memory_emotional_contextual_tenant_ttl",
        table_name="memory_emotional_contextual",
    )
    op.drop_table("memory_emotional_contextual")

    op.drop_index(
        "ix_memory_relational_evolution_tenant_object",
        table_name="memory_relational_evolution",
    )
    op.drop_index(
        "ix_memory_relational_evolution_tenant_subject",
        table_name="memory_relational_evolution",
    )
    op.drop_table("memory_relational_evolution")

    op.drop_index(
        "ix_memory_temporal_tenant_event_at",
        table_name="memory_temporal",
    )
    op.drop_table("memory_temporal")

    op.drop_index(
        "ix_memory_preference_user",
        table_name="memory_preference",
    )
    op.drop_index(
        "ix_memory_preference_tenant_axis",
        table_name="memory_preference",
    )
    op.drop_table("memory_preference")

    op.drop_index(
        "ix_memory_reflection_link_tenant",
        table_name="memory_reflection_link",
    )
    op.drop_index(
        "ix_memory_reflection_link_reflection",
        table_name="memory_reflection_link",
    )
    op.drop_index(
        "ix_memory_reflection_link_source",
        table_name="memory_reflection_link",
    )
    op.drop_table("memory_reflection_link")

    op.drop_index(
        "ix_memory_artifact_tenant_kind",
        table_name="memory_artifact",
    )
    op.drop_index(
        "ix_memory_artifact_memory",
        table_name="memory_artifact",
    )
    op.drop_table("memory_artifact")

    op.drop_index(
        "ix_memory_lineage_edge_tenant",
        table_name="memory_lineage_edge",
    )
    op.drop_index(
        "ix_memory_lineage_edge_source",
        table_name="memory_lineage_edge",
    )
    op.drop_index(
        "ix_memory_lineage_edge_consumer",
        table_name="memory_lineage_edge",
    )
    op.drop_table("memory_lineage_edge")

    op.drop_index(
        "ix_memory_engineering_memory",
        table_name="memory_engineering",
    )
    op.drop_index(
        "ix_memory_engineering_tenant_kind_time",
        table_name="memory_engineering",
    )
    op.drop_table("memory_engineering")

    # Drop cognitive_category column from existing tables.
    for table_name in reversed(list(_BACKFILL_CATEGORY)):
        op.drop_index(
            f"ix_{table_name}_tenant_category",
            table_name=table_name,
        )
        op.drop_constraint(
            f"ck_{table_name}_cognitive_category",
            table_name,
            type_="check",
        )
        op.drop_column(table_name, "cognitive_category")
