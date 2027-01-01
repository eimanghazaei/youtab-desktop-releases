"""ADD-1 module-boundary AST guard for ``app/youtab_chat/``.

Per ROADMAP §13 line 725:

    "pytest guard parametrized over ``app/youtab_chat/**/*.py`` walks
    each module's imports via Python ``ast`` and asserts NONE match
    a host-specific denylist (no ``apps.web_console``, no
    ``apps.user_chat``, no host-specific UI deps). Same lineage as
    the anti-emotion-simulation AST guard already extended to
    ``cognitive/agents/`` + ``cognitive/concepts/``. Test goes RED on
    the first leak."

Operator-locked 2026-06-10 Q1 (c) — **both denylist AND allowlist**:

1. **Denylist** (documented intent from PHASE_07_U_DESIGN §9.1):
   forbids ``apps``, ``apps.web_console``, ``apps.user_chat`` — the
   patterns the design names for the future YoutabSocial / web_console
   embedders. Currently a no-op against this repo's `app/` (not
   `apps/`) layout — it's a future-proofing pin so the test goes RED
   the first time a host adapter accidentally reaches the wrong way.

2. **Allowlist** (real enforcement on this repo): every import in
   ``app/youtab_chat/**/*.py`` must be in the curated allowlist of
   stdlib + 3rd-party + ``app.*`` substrate paths. This is the same
   allowlist I (Claude) have been ad-hoc enforcing during the Cap
   1-5 review audits; promoting it to a test makes the discipline
   structural.

Operator-locked Q5/Q6 (a)+(b): the deployed module is FLAT (no
``core/`` + ``adapters/`` split). The core→adapter direction-check
from PHASE_07_U_DESIGN §9.3 is stubbed with a skip until Phase 7.5
introduces ``adapters/`` (backlog #229).

OWASP coverage:

* **A04 Insecure design.** Prevents architectural drift where
  ``youtab_chat`` silently couples to a specific host.
* **A05 Security misconfiguration.** Forbidden imports of host-side
  auth/middleware that could create a parallel-path bypass.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

# ---------------------------------------------------------------------------
# Module-under-guard discovery.
# ---------------------------------------------------------------------------


_THIS_FILE = pathlib.Path(__file__).resolve()
# tests/youtab_chat/test_module_boundary_add1.py → repo root → gateway services
_GATEWAY_ROOT = _THIS_FILE.parents[2]
_YOUTAB_CHAT_DIR = _GATEWAY_ROOT / "app" / "youtab_chat"

assert _YOUTAB_CHAT_DIR.is_dir(), (
    f"app/youtab_chat/ not found at {_YOUTAB_CHAT_DIR} — has the layout "
    "moved? Update _GATEWAY_ROOT derivation in this test."
)


def _discover_py_files() -> list[pathlib.Path]:
    """Return every ``.py`` file under ``app/youtab_chat/``, sorted."""
    return sorted(_YOUTAB_CHAT_DIR.rglob("*.py"))


_PY_FILES: list[pathlib.Path] = _discover_py_files()


# ---------------------------------------------------------------------------
# Denylist (PHASE_07_U_DESIGN §9.1 verbatim — design intent pin).
# ---------------------------------------------------------------------------


HOST_DENYLIST: frozenset[str] = frozenset(
    {
        # Original PHASE_07_U_DESIGN §9.1 patterns. Currently no-op against this
        # repo (we have `app/` not `apps/`), but pinned for the future when a
        # second-host adapter (YoutabSocial, web_console) might land — the
        # boundary must be tested BEFORE growth so leaks fail fast.
        "apps",
        "apps.web_console",
        "apps.user_chat",
    }
)


# ---------------------------------------------------------------------------
# Allowlist (real enforcement on this repo — Cap 1-5 audit pattern).
# ---------------------------------------------------------------------------


# Standard-library top-level packages that any module is free to import.
# Curated, not exhaustive — additions land here when youtab_chat actually
# needs them (forces review).
ALLOWED_STDLIB: frozenset[str] = frozenset(
    {
        "__future__",  # PEP 563 annotations.
        "abc",
        "ast",  # Existing expression parser; no code execution.
        "decimal",  # Independent exact arithmetic/readback and rendering.
        "fractions",  # Canonical rational verification.
        "ipaddress",  # Pinned read-source peer validation.
        "unicodedata",  # Local presentation normalization.
        "base64",  # Existing bounded export/artifact wire encoding.
        "binascii",  # Reject malformed wire encoding.
        "csv",  # Existing source-bound table rendering.
        "asyncio",
        "collections",
        "contextlib",
        # ``@dataclass(frozen=True)`` only — the immutable ContextBudgetReport
        # and BudgetedContext value objects in context_budget. In-memory shapes
        # with no I/O, network, persistence, provider, Memory, authority or
        # workflow dependency.
        "dataclasses",
        "datetime",
        "enum",
        "functools",
        "hashlib",  # used by deps factory + executors.
        "io",
        "itertools",
        "json",  # SSE serialisation.
        "logging",
        # ``math.ceil`` only — deterministic conservative token estimation in
        # context_budget.estimate_text_tokens. Pure arithmetic on an in-memory
        # string length: no I/O, network, persistence, provider, Memory,
        # authority or workflow dependency, and no non-determinism.
        "math",
        "os",  # env var reads (OLLAMA_BASE_URL).
        "pathlib",
        "re",
        "sys",
        "tempfile",
        "threading",  # lock around the runtime-availability cache.
        "time",  # monotonic clock for the runtime-availability cache TTL.
        "typing",
        "uuid",  # repository PK generation.
    }
)

# Third-party top-level packages explicitly allowed.
# Comment per entry — required by operator Q1 (c) addendum.
ALLOWED_THIRD_PARTY: dict[str, str] = {
    "jsonschema": "Existing strict tool/structured-output validation, never authority.",
    "referencing": "Offline-only schema reference registry; no remote schema fetch.",
    "reportlab": "Existing local PDF renderer for verified results.",
    "xlsxwriter": "Existing local XLSX renderer with formula/URL execution disabled.",
    "pydantic": "Wire-shape definitions + Field validation (Cap 1+).",
    "fastapi": "Endpoint router + Depends DI (Cap 3 / 7.U.3).",
    "sqlalchemy": "ORM models + repository queries (Cap 1 / 7.U.1+).",
    "httpx": "Async HTTP for the OllamaExecutor (Cap 2 / 7.U.2).",
}

# ``app.*`` substrate paths explicitly allowed.
# Comment per entry — required by operator Q1 (c) addendum.
ALLOWED_APP_SUBSTRATE: dict[str, str] = {
    "app.cognitive.agents.tool_registry": "Existing canonical registered read-source admission and credential separation.",
    "app.cognitive.protocols.tenant_scope": "Immutable authenticated tenant/user/workspace transport contract.",
    "app.agents.tools.handlers.registered_read_transport": "Existing pinned sandboxed HTTPS reader; no second executor.",
    "app.agents.tools.models": "Canonical tool call/outcome/provenance value contracts.",
    "app.agents.tools.registry": "Existing tool composition port, including source-query resolution; no direct file route dependency.",
    "app.brain.journal": "Existing verified result archive and durable trace contracts.",
    "app.cognitive.agents.executor": "The single canonical ToolExecutor, authority/ACL/sandbox enforced.",
    "app.cognitive.agents.models": "Existing tool ACL value contract, not authority supplied by the model.",
    "app.files.export_storage": "Existing source-proof-bound Gateway export storage adapter; no new storage/runtime.",
    "app.office.authorization": "Current Office authority resolver before registered source access.",
    "app.office.errors": "Canonical Office denial taxonomy, no access fallback.",
    "app.security.outbound_url": "Existing exact-origin/private-peer pinning and proxy/redirect denial.",
    "app.engine_registry.provider_credentials": "Canonical scoped provider credential resolver, no Chat-owned secret store.",
    "app.auth.dependencies": "JWT bearer dep — get_current_user dict-shape (Cap 3 + a2e9673 hotfix).",
    # ADR-0038. Chat is a *surface* of Simorgh, so the dependency direction is
    # surface → Brain and never the reverse: nothing under app/brain imports
    # youtab_chat's handler, repositories or schemas beyond the two
    # provider-neutral shapes the executor contract already publishes.
    "app.brain": "Simorgh Brain entry point — get_brain(). The canonical chat path "
    "reaches cognition through here rather than dispatching straight to an "
    "executor, which is what makes the Brain canonical rather than decorative.",
    "app.brain.chat_bridge": "Construction of the Brain's shapes from this handler's inputs. "
    "Lives outside the handler so the linear OWASP-auditable pipeline stays "
    "readable straight down the source.",
    "app.brain.contracts": "FailureKind — the Brain's failure taxonomy, used to close a "
    "refused turn with a classified reason rather than a bare 503.",
    "app.brain.engine_gateway": "translate_executor_error — the single executor→Brain failure "
    "translation table. Chat streams its own frames and so catches "
    "ExecutorRuntimeError itself; a second translation table here would be "
    "one too many.",
    "app.brain.errors": "EngineEmptyResponse — a stream that ended with nothing to say is a "
    "named failure, not a terse answer.",
    "app.brain.runtime": "BrainTurn — the in-flight turn handle threaded into the SSE "
    "generator so the turn is closed on every exit path, including the ones "
    "that never produce a token.",
    "app.cognitive.feature_flags": "is_flag_enabled for youtab_chat_enabled gate (Cap 3 / 7.U.3).",
    "app.cognitive.flags_registry": "KNOWN_FLAG_NAMES for deploy_phase smoke assertions.",
    "app.cognitive.model_router.models": "RoutingContext + ModelIdentity shapes (Cap 2 / 7.U.2).",
    "app.cognitive.model_router.protocols": "DefaultModelSelector — the consumed router (Cap 3 / 7.U.3).",
    "app.cognitive.model_router.errors": "5 cognitive router errors mapped to RFC 7807 (Cap 3 / 7.U.3).",
    "app.cognitive.protocols.errors": "NotImplementedYet — substrate forbidden-shortcut signal.",
    "app.core.brand_lint": "ADR-0020 Layer-1 brand gate on user-facing ERROR text — the SSE "
    "executor-failure frame and the errors.py mapping table both render "
    "to a user surface, so both scrub substrate names there.",
    "app.core.limits_policy": "Shared cognitive-limit resolver + effective-configuration "
    "readback (Owner mandate §7). Lives in app.core because five other limits "
    "modules resolve through the same code; six hand-rolled copies of the same "
    "silent _env_int is what let 31 ceilings claim to be env-tunable while being "
    "declared in no compose file. Pure: stdlib only, no framework, no database.",
    "app.core.problems": "raise_problem helper for RFC 7807 responses.",
    "app.monitoring.metrics": "SCALE-01 low-cardinality telemetry (BN-08). The streamed chat "
    "turn is the production inference collection point for youtab_llm_ttft/tokens; "
    "record_llm_turn is best-effort and label-bounded (provider/model/engine from the "
    "resolved engine identity) and carries no request content across the boundary.",
    "app.memory.workspace_authority": "Server-only private Memory workspace resolver. Chat "
    "uses its exact authenticated membership snapshot and treats failure as named Memory "
    "degradation; request content cannot choose a workspace or grant authority.",
    "app.office.enums": "Pure Workspace Authority capability/kind enums used to request only "
    "the read/write content rights required by canonical Chat Memory.",
    "app.office.scope": "Pure immutable WorkspaceScope contract carried from server authority "
    "resolution into the Brain; it contains no database or runtime service.",
    "app.db.database": "SessionLocal + engine for repository sessions (Cap 4 / 7.U.4).",
    "app.engine_registry.activation": "Governed activation journal — routing must consult the seven "
    "governance states so an un-admitted engine can never be selected. "
    "Read-only from this module; transitions are Owner-only elsewhere.",
    "app.engine_registry": "WP-06 versioned Engine Registry — authoritative Provider/Engine "
    "inventory boundary.",
    "app.engine_registry.connections": "Where a provider's endpoint lives and which env var holds "
    "its bearer token — the NAME only, never the value. The executor "
    "registry has to know this to dispatch, and it used to hold three "
    "vendors as literals, so an engine the Owner added from the console "
    "had nowhere to send a request. Crossing the boundary is the point: "
    "the fact belongs to the engine inventory, not to chat.",
    "app.files.content_extraction": "Layer-2 attachment carriage — turns a stored upload into model-ready "
    "text or a vision data-URL. Lives outside youtab_chat because it imports "
    "heavier deps (Pillow, pypdf, zipfile/xml) the allowlist forbids here.",
    "app.agents.chat_delegation": "Chat -> Agent Runtime delegation adapter (Phase 3). Lives in "
    "app.agents (outside youtab_chat) because it drives engine_delegate + the "
    "consumer projections; chat consumes only ChatAgentDelegationExecutor + "
    "is_chat_delegation_available(). The delegating executor satisfies the chat "
    "ExecutorProtocol, so usage reservation, SSE streaming and persistence are "
    "reused unchanged and a delegated turn cannot bypass usage limits.",
    "app.websearch.augment": "Fresh-web retrieval-augmentation for a chat turn (Brave). Lives "
    "outside youtab_chat because it imports the Brave client (httpx to a fixed "
    "external endpoint) and app.core.settings, which the allowlist forbids here. "
    "Chat consumes only is_web_search_available() + augment_messages_with_web_search(); "
    "the untrusted web results are injected as a data-only, cited fence. The "
    "'should I search?' decision is a pure heuristic in capability_routing "
    "(needs_web_search) so the router — not this substrate — owns the routing call.",
    "app.files.attachment_ocr": "Layer-2 OCR fallback for attachments with no text layer (images, "
    "scanned/image-only PDFs) via the operator's document-understanding service. "
    "Lives outside youtab_chat because it imports mineru_client (httpx to the "
    "internal service) and app.core.settings, which the allowlist forbids here; "
    "chat consumes it through this single entry, exactly as it consumes "
    "content_extraction. Both the resolver (to OCR) and capability_routing (to "
    "decide OCR-backed text routing) read is_ocr_configured() from here so the "
    "two cannot disagree about whether a turn will be OCR'd.",
    "app.i18n.instruction": "The one sentence that tells a model which language to answer in, "
    "shared with the Agents runtime and the Voice engine. Chat wraps it in a "
    "directive rather than phrasing its own, so the same user cannot get a "
    "Persian reply in Chat and an English one from the same agent by phone.",
    "app.i18n.languages": "The language catalog itself — canonical BCP 47 codes, display names "
    "and RTL flags. Chat validates a thread preference against it rather than "
    "storing whatever string a client sent. Pure data plus lookup helpers.",
    "app.i18n.preferences": "Canonicalisation and rendering of a stored language preference, "
    "shared by the profile, thread, agent and voice surfaces so the four "
    "cannot disagree about what 'fa' means. Deliberately free of framework "
    "and database imports so crossing this boundary stays cheap.",
    "app.i18n.resolver": "Single source of the language-precedence rules, consumed by Chat's "
    "language layer and the personality directives so the reply language "
    "cannot drift between them. Safe to cross the boundary: the module is "
    "pure — stdlib plus app.i18n.languages, no framework, no host coupling.",
    "app.commerce.canonical": "PRODUCT_ID — the canonical commerce product id ('youtab') that "
    "entitlement + pricing versions are published under. Chat must reserve "
    "against the SAME id or its reservation lands under a product the "
    "resolver never reads, making enforcement silently a no-op.",
    "app.engine_registry.profiles": "get_profile_catalogue — the reverse lookup from a served "
    "engine_id to its logical profile_id, so a reservation binds the profile "
    "routing actually chose rather than a guessed tier.",
    "app.entitlements.contracts": "ProfileMetering only — EP0 admits a zero-write direct "
    "turn exclusively when the published profile is EXEMPT; metered profiles retain "
    "the durable legacy reservation path.",
    "app.usage.binding": "resolve_authority read-side entitlement projection — EP0 must "
    "prove tenant workload/profile eligibility without copying commerce policy or writing "
    "a reservation.",
    "app.usage.contracts": "ProviderUsage / UsageRefused / UsageSource / Workload — the governance "
    "value types. Chat estimates and records usage in the SAME shape the "
    "ledger prices, so a ceiling is checked against real units.",
    "app.usage.reservation": "reserve/settle — the single enforcement engine. Chat reserves a slot "
    "and a worst-case allowance before streaming and settles the real usage "
    "afterwards, so a per-model/daily/monthly ceiling actually locks the turn.",
    "app.usage.windows": "active_concurrency SELECT only — the EP0 read-only preflight "
    "combines current durable legacy usage with a fail-closed bound for every live "
    "gateway generation; EP0 never calls the mutation helpers in this module.",
}


# ---------------------------------------------------------------------------
# Import resolution.
# ---------------------------------------------------------------------------


def _imports_from_file(py_file: pathlib.Path) -> list[tuple[str, int]]:
    """Yield (resolved_module, level) for every Import/ImportFrom in the file.

    Relative imports are returned with ``level > 0`` and the relative
    module name. The caller treats relative imports as sibling-OK.
    """
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            out.append((node.module or "", node.level))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out.append((alias.name, 0))
    return out


def _is_allowed(module: str, level: int) -> tuple[bool, str]:
    """Return ``(allowed, reason)``.

    Relative imports (level > 0) are always allowed — they're sibling
    references within the youtab_chat tree, which is the whole point
    of a portable module.
    """
    if level > 0:
        return True, "relative sibling import"
    if not module:
        return True, "bare import (no module name to check)"
    top = module.split(".")[0]
    if top in ALLOWED_STDLIB:
        return True, f"stdlib: {top}"
    if top in ALLOWED_THIRD_PARTY:
        return True, f"3rd-party allowlist: {top}"
    # Absolute-path SIBLING imports — ``from app.youtab_chat.x import …``
    # references the same portable module the guard is protecting. The
    # ``from .x import …`` form catches relative ones (level > 0 above);
    # this branch catches the absolute form. Both are siblings — neither
    # crosses the module boundary.
    if module == "app.youtab_chat" or module.startswith("app.youtab_chat."):
        return True, "absolute-path sibling within app.youtab_chat"
    # ``app.*`` substrate dependencies (outside app.youtab_chat).
    if module in ALLOWED_APP_SUBSTRATE:
        return True, f"app.* substrate allowlist: {module}"
    if top == "app":
        return False, (
            f"app.* import {module!r} not in ALLOWED_APP_SUBSTRATE — add "
            "an entry to the allowlist with a rationale comment, or "
            "move the import out of app/youtab_chat/."
        )
    return False, (
        f"top-level package {top!r} not in any allowlist — add to "
        "ALLOWED_STDLIB / ALLOWED_THIRD_PARTY / ALLOWED_APP_SUBSTRATE "
        "with a rationale comment if intentional."
    )


# ---------------------------------------------------------------------------
# Test surface.
# ---------------------------------------------------------------------------


def test_ct_youtab_chat_dir_discovery_is_not_empty() -> None:
    """Sanity check: the file-walk found .py files. If 0, the test would
    be a silent no-op and fail to detect future leaks."""
    assert len(_PY_FILES) > 0, (
        f"no .py files discovered under {_YOUTAB_CHAT_DIR} — has the "
        "module been moved or emptied? Investigate before merging."
    )


@pytest.mark.parametrize("py_file", _PY_FILES, ids=lambda p: str(p.relative_to(_YOUTAB_CHAT_DIR)))
def test_ct_no_host_denylist_import_per_file(py_file: pathlib.Path) -> None:
    """Per-file denylist scan (PHASE_07_U_DESIGN §9.1 verbatim intent).

    Currently a no-op against this repo (we use `app/`, not `apps/`)
    but pinned so the first time a future host adapter accidentally
    reaches into ``apps.web_console`` / ``apps.user_chat``, this test
    goes RED."""
    for module, level in _imports_from_file(py_file):
        if level > 0 or not module:
            continue
        for forbidden in HOST_DENYLIST:
            assert not module.startswith(forbidden), (
                f"{py_file.relative_to(_YOUTAB_CHAT_DIR)}: "
                f"forbidden host-specific import {module!r} matches "
                f"denylist entry {forbidden!r} — boundary violated"
            )


@pytest.mark.parametrize("py_file", _PY_FILES, ids=lambda p: str(p.relative_to(_YOUTAB_CHAT_DIR)))
def test_ct_every_import_is_allowlisted_per_file(py_file: pathlib.Path) -> None:
    """Per-file allowlist scan (real enforcement).

    Every import in every file under ``app/youtab_chat/`` must be in
    ALLOWED_STDLIB / ALLOWED_THIRD_PARTY / ALLOWED_APP_SUBSTRATE or
    be a relative sibling import. Anything else fails the test —
    forcing a code-review PR that adds an allowlist entry with a
    rationale comment."""
    for module, level in _imports_from_file(py_file):
        allowed, reason = _is_allowed(module, level)
        # Message on its own line so the assert stays short — this formats
        # identically under the repo's two ruff versions (0.6.9 and 0.15.x),
        # which wrap a long `assert x, "…"` differently.
        detail = f"{py_file.relative_to(_YOUTAB_CHAT_DIR)}: import {module!r} REJECTED. {reason}"
        assert allowed, detail


def test_ct_allowlist_entries_carry_rationale_comments() -> None:
    """Operator Q1 (c) addendum: every allowlist entry MUST carry a
    rationale comment. We pin this by asserting every value in the
    dict-based allowlists is a non-empty string explaining the entry."""
    for module, rationale in ALLOWED_THIRD_PARTY.items():
        assert rationale.strip(), f"3rd-party allowlist entry {module!r} missing rationale comment"
    for module, rationale in ALLOWED_APP_SUBSTRATE.items():
        assert rationale.strip(), f"app.* substrate allowlist entry {module!r} missing rationale"


def test_ct_denylist_is_non_empty() -> None:
    """Defensive: ensure the design-intent denylist hasn't been silently
    emptied. If a future contributor thinks it's dead code and deletes
    it, this test fails and forces the conversation."""
    assert len(HOST_DENYLIST) >= 3, (
        "HOST_DENYLIST has been shrunk below the PHASE_07_U_DESIGN §9.1 "
        "minimum (apps / apps.web_console / apps.user_chat). Restore or "
        "amend the design doc first."
    )


# ---------------------------------------------------------------------------
# Phase-7.5 forward stub (operator Q6 (b)) — auto-activates when
# adapters/youtab_app/ lands. Until then, the direction-check is a
# no-op skip with an explicit reason rendered in pytest output.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_YOUTAB_CHAT_DIR / "core").is_dir(),
    reason=(
        "adapters/ not yet present — Phase 7.5 will split "
        "app/youtab_chat/ into core/ + adapters/youtab_app/ "
        "(backlog #229). This test will auto-activate then to enforce "
        "the core→adapter direction-check from PHASE_07_U_DESIGN §9.3."
    ),
)
def test_ct_core_does_not_import_adapter_phase_75_stub() -> None:
    """When the core/ + adapters/ split lands, this test enforces:
    no file under app/youtab_chat/core/ imports from anywhere under
    app/youtab_chat/adapters/. Reverse direction is allowed."""
    core_dir = _YOUTAB_CHAT_DIR / "core"
    forbidden_prefix = "app.youtab_chat.adapters"
    for py_file in core_dir.rglob("*.py"):
        for module, _level in _imports_from_file(py_file):
            assert not module.startswith(forbidden_prefix), (
                f"{py_file}: core/ file imports adapter module {module!r} "
                "— direction-check violated (PHASE_07_U_DESIGN §9.3)."
            )


def test_rag_boundary_still_rejects_direct_file_routes_and_knowledge_runtime():
    for module in ("app.files.routes","app.knowledge.authority","app.rag.ingest","apps.user_chat"):
        assert _is_allowed(module,0)[0] is False
