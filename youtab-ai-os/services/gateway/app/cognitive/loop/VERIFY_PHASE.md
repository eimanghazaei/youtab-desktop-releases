# VERIFY phase — evidence-gated completion for the cognitive loop

Wires the Verifier Mesh (PR #553) into the cognitive execution lifecycle as an
explicit VERIFY phase: `observe → plan → reason → act → verify → reflect`. VERIFY
decides whether an action/claim is *supported* by evidence; REFLECT (a distinct
step) interprets the verified outcome. No completion is claimed without proof.

## Decision / implementation / evidence status

- **Decision status:** Accepted. VERIFY is the evidence-gated completion authority.
- **Implementation status (this slice, code-only):** IMPLEMENTED and
  PostgreSQL-proven —
  - `app/cognitive/loop/verify_phase.py`: `VerifyPhase` (consumes the Verifier
    Mesh; records the fused verdict durably *before* the decision; recovery via
    `resume`; stale-worker fencing; tenant-scoped reads; idempotent) and the
    un-bypassable `gate_completion` completion gate.
  - Fencing authority is a **typed, structured PostgreSQL row** —
    `verify_phase_fence` (migration `0115_verify_phase_fence`, additive, off
    `0114_verifier_mesh`) — one per `(tenant_id, run_id, subject_ref)` holding the
    highest lease *generation* and the id/value/reason of the verdict
    authoritative at that generation. The stale-worker check and verdict
    persistence run in **one transaction under `SELECT ... FOR UPDATE`** on that
    row (no in-memory lock is ever the authority). The fence generation is
    **separate** from the content-addressed verdict id, so a newer lease advances
    durably even when the fused verdict content is identical; and verifier-supplied
    `evidence_refs` are stored verbatim and **never parsed** as fence metadata (the
    two namespaces are fully separate).
- **Evidence status:** 16 adversarial fence proofs + 12 `VerifyPhase` proofs + a
  real-PG VERIFY-in-the-loop proof + pure completion-gate proofs — all on real
  PostgreSQL (concurrency proven with a deterministic lock-held barrier, no sleeps):
  older-PASS-after-newer-FAIL/UNCERTAIN, identical-verdict lease0→lease5, same-lease
  retry and same-generation conflict resolved by the commutative severity
  order FAIL>UNCERTAIN>PASS (all 6 ordered pairs, both arrival orders), concurrent old/new and equal leases, cross-tenant
  same run id, `evidence_ref="lease:5"` non-interference, malformed/negative/overflow/
  missing lease, resume-after-restart, and authoritative-highest-generation reads.

## Runtime behaviour proved

`PASS` permits completion (only with required evidence); `FAIL` blocks and routes
to correction; `UNCERTAIN`/empty/missing-required/contradiction block completion
(never a silent PASS); the verdict is persisted before the decision; a crash
after the action but before the verdict leaves no completion and re-verifies
idempotently; a crash after persistence resumes from the durable verdict; retries
are idempotent; stale workers are fenced; reads are tenant-isolated; the action
outcome/evidence/provenance is never erased on a failed verification; there is no
shortcut/flag to force completion.

## Deferred: registering VERIFY as a canonical loop step (schema-coupled)

Making VERIFY a **canonical** entry in `ALL_LOOP_STEPS` (so `LoopRunner` executes
it in-sequence and can checkpoint through it) is **blocked on a migration** and is
therefore *not* in this slice. The loop step names are a 3-way lockstep:

```text
LoopStepName enum  ==  cognitive_loop_models.LOOP_STEP_NAMES  ==  migration 0025 _LOOP_STEP_NAMES
```

and `loop_checkpoint.current_step` / `completed_steps` carry a `CheckConstraint IN
(...)` over exactly those names. Adding `"verify"` requires altering that CHECK
constraint — a real schema change. That CHECK-constraint migration, and the
in-sequence execution of VERIFY by `LoopRunner`, are **#556's scope** (WP-11
ACT→VERIFY→REFLECT), not this slice.

### Canonical-registration plan (belongs to #556)

1. New migration (the next actual free revision after `0115_verify_phase_fence`)
   altering `ck_loop_checkpoint_current_step` / `ck_loop_checkpoint_completed_steps` to add
   `verify`, in lockstep with `LOOP_STEP_NAMES` (ORM) and `LoopStepName` (enum).
2. Insert `LoopStepName.VERIFY` into `ALL_LOOP_STEPS` between `OBSERVE` and
   `UPDATE_MEMORY`; update the anti-shrink sentinel (9 → 10) and the 3-way
   lockstep test.
3. Add a `VerifyStepImpl` interceptor (delegating to `VerifyPhase`) + `verify=`
   runner kwarg + `_STEP_ATTR` entry; the runner passes the observation to VERIFY
   (as it does for REFLECT); `next_step` consults `gate_completion`.
4. Re-prove on real PostgreSQL: full-sequence run with VERIFY, checkpoint/resume
   through VERIFY, fencing, tenant isolation, and no capability regression.

## Dependency & merge order

PR #551 (Agent Runtime) and PR #553 (Verifier Mesh, merged as squash
`60cec734…`, migration `0114_verifier_mesh`) are already on `main`. This PR (#555)
is reconciled directly onto `main`; it adds migration `0115_verify_phase_fence`
(single linear head `0114_verifier_mesh → 0115_verify_phase_fence`). Merge needs
its own exact-SHA Owner authorization. This slice touches none of
`app/knowledge/**` (WP-13), `app/agents/project_*|session_*` (#551) or
`app/cognitive_benchmark/**` (#544), and depends on no pending Knowledge Fabric API.

**#556 rechain note:** PR #556 (WP-11 ACT→VERIFY→REFLECT) carries a migration
`0114_verify_loop_step` whose `down_revision` still points at the **retired**
`0113_verifier_mesh` id. After #555 is finalized, #556 must rechain its migration
to the next actual free revision after `0115_verify_phase_fence` and rebase onto
`main`. That is #556's own later task — **not** performed here.

## Not in this slice: live runner wiring (remains #556)

VERIFY is implemented and proven as a standalone phase + un-bypassable
`gate_completion`. Registering it as a canonical `ALL_LOOP_STEPS` entry and making
`LoopRunner`/`next_step` invoke it in-sequence is **#556's scope** and is not wired
here. The verifier runtime is therefore **not** fully integrated by #555 alone.
