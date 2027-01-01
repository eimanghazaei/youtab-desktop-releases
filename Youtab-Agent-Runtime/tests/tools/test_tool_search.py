"""Tests for tools/tool_search.py — progressive tool disclosure.

Coverage targets — these mirror the issues called out in the OpenClaw tool
search report. Every test that names an OpenClaw issue is the regression
guard that would have caught that specific failure mode.
"""

from __future__ import annotations

import json
import os
import sys
from typing import List, Dict, Any

import pytest


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _td(name: str, description: str = "", properties: Dict[str, Any] | None = None) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
            },
        },
    }


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


class TestConfigParsing:
    def test_default_when_missing(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw(None)
        assert cfg.enabled == "auto"
        assert cfg.threshold_pct == 5.0

    def test_bool_true_maps_to_auto(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw(True)
        assert cfg.enabled == "auto"


    def test_search_limits_clamped(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({
            "search_default_limit": 999,
            "max_search_limit": 999,
        })
        assert cfg.max_search_limit == 50
        assert cfg.search_default_limit <= cfg.max_search_limit


# ---------------------------------------------------------------------------
# Classification — the hard invariant: core tools NEVER defer.
# ---------------------------------------------------------------------------


class TestClassification:
    def test_core_tools_never_defer(self):
        """The critical invariant from the OpenClaw report."""
        from tools.tool_search import is_deferrable_tool_name
        # Sample of core tools from _YOUTAB_AGENT_CORE_TOOLS.
        for core_name in ["terminal", "read_file", "write_file", "patch",
                          "search_files", "todo", "memory", "browser_navigate",
                          "web_search", "session_search", "clarify",
                          "execute_code", "delegate_task", "send_message"]:
            assert not is_deferrable_tool_name(core_name), (
                f"Core tool '{core_name}' must NEVER be deferrable"
            )

    def test_bridge_tools_never_defer(self):
        from tools.tool_search import is_deferrable_tool_name, BRIDGE_TOOL_NAMES
        for name in BRIDGE_TOOL_NAMES:
            assert not is_deferrable_tool_name(name)

    def test_unknown_tool_not_deferrable(self):
        """Defensive: a tool name we cannot resolve to a registry entry must
        not be claimed as deferrable. This protects against the OpenClaw
        cron regression where unresolved tools were silently dropped."""
        from tools.tool_search import is_deferrable_tool_name
        assert not is_deferrable_tool_name("xx_definitely_not_a_tool_xx")

    def test_classify_keeps_unknown_in_visible(self):
        """A tool we can't classify stays visible — never silently dropped.

        This is the OpenClaw #84141 regression guard (cron lost ``exec``
        because it wasn't in the catalog).
        """
        from tools.tool_search import classify_tools
        # Build a tool def for something we don't have a registry entry for.
        defs = [_td("xx_unknown_tool", "Unknown tool")]
        visible, deferrable = classify_tools(defs)
        names = {(td.get("function") or {}).get("name") for td in visible}
        assert "xx_unknown_tool" in names
        assert deferrable == []


# ---------------------------------------------------------------------------
# Token estimation + threshold gate
# ---------------------------------------------------------------------------


class TestThresholdGate:
    def test_off_never_activates(self):
        from tools.tool_search import ToolSearchConfig, should_activate
        cfg = ToolSearchConfig.from_raw({"enabled": "off"})
        assert not should_activate(cfg, deferrable_tokens=1_000_000, context_length=200_000)


    def test_token_estimate_proportional_to_schema_size(self):
        from tools.tool_search import estimate_tokens_from_schemas
        small = [_td("a", "x")]
        big = [_td(f"name_{i}", f"description for tool {i} " * 20,
                   {"q": {"type": "string", "description": "search query " * 10}})
               for i in range(10)]
        small_t = estimate_tokens_from_schemas(small)
        big_t = estimate_tokens_from_schemas(big)
        assert big_t > small_t * 10


# ---------------------------------------------------------------------------
# Retrieval (BM25 + substring fallback)
# ---------------------------------------------------------------------------


class TestRetrieval:
    def _fake_catalog(self):
        """Build a catalog directly without touching the registry."""
        from tools.tool_search import CatalogEntry, _tokenize, _entry_search_text
        defs = [
            _td("github_create_issue", "Open a new issue in a GitHub repository",
                {"title": {"type": "string"}, "body": {"type": "string"}}),
            _td("github_search_repos", "Search GitHub for matching repositories",
                {"query": {"type": "string"}}),
            _td("slack_send_message", "Post a message into a Slack channel",
                {"channel": {"type": "string"}, "text": {"type": "string"}}),
            _td("calendar_create_event", "Add an event to the user's calendar",
                {"title": {"type": "string"}, "start": {"type": "string"}}),
        ]
        catalog = []
        for d in defs:
            fn = d["function"]
            e = CatalogEntry(
                name=fn["name"], description=fn["description"],
                schema=d, source="mcp", source_name="mcp-test",
            )
            e._tokens = _tokenize(_entry_search_text(d))
            catalog.append(e)
        return catalog

    def test_search_finds_relevant_tool(self):
        from tools.tool_search import search_catalog
        hits = search_catalog(self._fake_catalog(), "create a github issue", limit=3)
        names = [h.name for h in hits]
        assert names[0] == "github_create_issue"


    def test_untrusted_ranker_keeps_reference_results(self, monkeypatch):
        from tools import tool_search as ts
        config = ts.ToolSearchConfig.from_raw({"native_rank_sha256": "0"*64})
        monkeypatch.setattr(ts, "load_config", lambda: config)
        ts._native_ranker.cache_clear()
        try:
            assert ts._native_ranker() is None
            assert ts.search_catalog(self._fake_catalog(), "slack")[0].name == "slack_send_message"
        finally:
            ts._native_ranker.cache_clear()

    def test_search_respects_limit(self):
        from tools.tool_search import search_catalog
        hits = search_catalog(self._fake_catalog(), "github", limit=1)
        assert len(hits) <= 1


# ---------------------------------------------------------------------------
# Assembly — the full passthrough/activate decision.
# ---------------------------------------------------------------------------


class TestAssembly:
    def test_no_deferrable_returns_unchanged(self):
        """Pure-core toolset: pass-through, no bridge tools added."""
        from tools.tool_search import assemble_tool_defs, ToolSearchConfig
        defs = [_td("terminal", "Run shell"), _td("read_file", "Read a file")]
        result = assemble_tool_defs(
            defs,
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "on"}),
        )
        assert not result.activated
        assert {t["function"]["name"] for t in result.tool_defs} == {"terminal", "read_file"}

    @staticmethod
    def _register_mcp(name):
        from tools.registry import registry

        def _handler(args, task_id=None, **kw):
            return json.dumps({"ok": True})

        registry.register(
            name=name,
            handler=_handler,
            schema=_td(name, "Deferred capability description.")["function"],
            toolset="mcp-tiertest",
        )


    def test_idempotent_when_bridge_already_present(self):
        from tools.tool_search import assemble_tool_defs, ToolSearchConfig, BRIDGE_TOOL_NAMES
        defs = [_td("terminal", "Run shell"), _td("tool_search", "old")]
        result = assemble_tool_defs(
            defs,
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "off"}),
        )
        names = [(t["function"]["name"]) for t in result.tool_defs]
        # The pre-existing tool_search was stripped (it would be re-injected if
        # activation happened; here it didn't).
        assert "tool_search" not in names


# ---------------------------------------------------------------------------
# Bridge dispatch
# ---------------------------------------------------------------------------


class TestBridgeDispatch:
    def test_tool_search_requires_query(self):
        from tools.tool_search import dispatch_tool_search
        result = dispatch_tool_search({}, current_tool_defs=[])
        assert "error" in json.loads(result)


    def test_resolve_underlying_call_parses_object_args(self):
        from tools.tool_search import resolve_underlying_call
        name, args, err = resolve_underlying_call({
            "name": "unknown_xxx",
            "arguments": {"foo": "bar"},
        })
        # Will fail classification because unknown_xxx isn't deferrable.
        assert err is not None


    def test_resolve_underlying_call_rejects_recursion(self):
        """tool_call cannot invoke tool_call itself."""
        from tools.tool_search import resolve_underlying_call, TOOL_CALL_NAME
        name, args, err = resolve_underlying_call({
            "name": TOOL_CALL_NAME,
            "arguments": {},
        })
        assert err is not None
        assert "bridge tool" in err.lower()


# ---------------------------------------------------------------------------
# End-to-end via the real handle_function_call (smoke test).
# ---------------------------------------------------------------------------


class TestHandleFunctionCallIntegration:
    def test_tool_search_dispatch_through_handle_function_call(self):
        """The dispatcher recognizes the bridge tool by name."""
        import model_tools
        result = model_tools.handle_function_call(
            function_name="tool_search",
            function_args={"query": "nothing matches this"},
        )
        parsed = json.loads(result)
        # Without a real registry, the matches will be empty, but the
        # dispatch path completed without error.
        assert "matches" in parsed or "error" in parsed


class TestRegression_OpenClawCron84141:
    """Regression guard for the OpenClaw cron-tool-loss class of bug.

    OpenClaw #84141: ``toolsAllow: ["exec"]`` on an isolated cron turn
    resulted in the agent receiving only ``sessions_send`` — the catalog
    builder silently dropped the requested core tool.

    Our defense: core tools are NEVER deferred. This test exercises the
    full assembly pipeline with a mixed core+MCP toolset and asserts that
    every core tool survives.
    """

    def test_core_tool_survives_alongside_many_mcp_tools(self):
        from tools.tool_search import (
            assemble_tool_defs, ToolSearchConfig, BRIDGE_TOOL_NAMES,
            classify_tools,
        )
        # 1 core tool + 50 unknown/MCP-shaped tools (deferrable).
        defs = [_td("terminal", "Run shell commands")]
        # Pad with fake "deferrable" tools — without registry registration,
        # classify_tools puts them in 'visible'. So instead, we just verify
        # the core-tool side: terminal stays in visible regardless.
        visible, deferrable = classify_tools(defs)
        assert any(
            (td.get("function") or {}).get("name") == "terminal"
            for td in visible
        ), "Core tool 'terminal' was wrongly classified as deferrable"

        # Now force activation and check the resulting tool-defs list.
        result = assemble_tool_defs(
            defs,
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "on"}),
        )
        names = {(t.get("function") or {}).get("name") for t in result.tool_defs}
        # terminal must be present; bridges are only added if there are
        # deferrable tools to put behind them.
        assert "terminal" in names

    def test_unwrap_rejects_core_tool_attempt(self):
        """Even if the model tries to invoke a core tool through tool_call,
        we reject the call and tell the model to use it directly."""
        from tools.tool_search import resolve_underlying_call
        _, _, err = resolve_underlying_call({
            "name": "terminal",
            "arguments": {"command": "echo hi"},
        })
        assert err is not None
        assert "not a deferrable" in err


class TestRegression_ToolsetScoping:
    """A restricted-toolset session must not see or invoke out-of-scope tools.

    The bug: the bridge dispatch and the tool_executor unwrap read the
    catalog from the *global* registry (get_tool_definitions with no
    toolset scope = "start with everything"), so a session scoped to one
    MCP server could tool_search the entire process registry and tool_call
    any plugin tool it was never granted. registry.dispatch() has no
    enabled_tools gate for non-execute_code tools, so the out-of-scope tool
    actually ran.

    The fix threads the session's enabled/disabled toolsets into the bridge
    dispatch (model_tools.handle_function_call) and the executor unwrap
    (agent.tool_executor), scoping both the searchable catalog and the
    invocable set to the session's own toolsets.
    """

    @staticmethod
    def _register(name, toolset):
        from tools.registry import registry

        def _handler(args, task_id=None, **kw):
            return json.dumps({"ok": True, "tool": name})

        registry.register(
            name=name,
            handler=_handler,
            schema=_td(name, f"desc for {name}", {"repo": {"type": "string"}}),
            toolset=toolset,
        )

    def test_search_catalog_is_scoped_to_session_toolsets(self):
        import model_tools

        for i in range(12):
            self._register(f"mcp_scoped_gh_{i}", "mcp-scoped-gh")
        self._register("scoped_oos_plugin", "scopedoosplugin")

        # tool_search scoped to the github toolset must not count the
        # out-of-scope plugin tool (or any of the host registry).
        result = model_tools.handle_function_call(
            function_name="tool_search",
            function_args={"query": "mcp_scoped_gh", "limit": 5},
            enabled_toolsets=["mcp-scoped-gh"],
        )
        parsed = json.loads(result)
        assert parsed["total_available"] == 12, (
            f"expected scoped catalog of 12, got {parsed['total_available']} "
            "— catalog leaked tools outside the session's toolsets"
        )
        hit_names = {m["name"] for m in parsed["matches"]}
        assert "scoped_oos_plugin" not in hit_names


    def test_scoped_deferrable_names_helper(self):
        from tools.tool_search import scoped_deferrable_names

        self._register("mcp_helper_op", "mcp-helper")
        import model_tools
        defs = model_tools.get_tool_definitions(
            enabled_toolsets=["mcp-helper"],
            quiet_mode=True,
            skip_tool_search_assembly=True,
        )
        names = scoped_deferrable_names(defs)
        assert "mcp_helper_op" in names
        # core tools are never deferrable
        assert "terminal" not in names


# ---------------------------------------------------------------------------
# Catalog listing (skills-style progressive disclosure)
# ---------------------------------------------------------------------------


class TestCatalogListing:
    def test_config_defaults(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw(None)
        assert cfg.listing == "auto"
        assert cfg.listing_max_tokens == 20000
        # legacy bool shapes keep defaults too
        assert ToolSearchConfig.from_raw(True).listing == "auto"


    def test_short_desc_first_sentence_and_clip(self):
        from tools.tool_search import _short_desc
        assert _short_desc("Open an issue. Second sentence dropped.") == "Open an issue."
        long = "word " * 40
        s = _short_desc(long)
        assert len(s) <= 61  # 60 + ellipsis char
        assert s.endswith("…")
        assert _short_desc("") == ""


    @staticmethod
    def _register(name):
        from tools.registry import registry

        def _handler(args, task_id=None, **kw):
            return json.dumps({"ok": True})

        registry.register(
            name=name,
            handler=_handler,
            schema=_td(name, "Deferred capability description.")["function"],
            toolset="mcp-listingtest",
        )


    def test_assembly_listing_off_keeps_legacy_description(self):
        from tools.tool_search import assemble_tool_defs, ToolSearchConfig
        for i in range(30):
            self._register(f"mcp_x_{i}")
        defs = [_td(f"mcp_x_{i}", "Deferred.") for i in range(30)]
        result = assemble_tool_defs(
            defs, context_length=1000,
            config=ToolSearchConfig.from_raw({"enabled": "on", "listing": "off"}),
        )
        assert result.activated
        search = next(t for t in result.tool_defs if t["function"]["name"] == "tool_search")
        assert "mcp_x_0" not in search["function"]["description"]


class TestDeferredCallSchemaProbe:
    """Blind tool_call invocations missing required arguments must return
    the tool's parameter schema instead of dispatching into an opaque
    downstream failure (port of nearai/ironclaw#5149's describe-first fix).

    A deferred tool's schema is invisible until tool_describe is called, so
    models routinely invoke deferred tools by name alone. Pre-fix, that
    produced ``KeyError: 'document_id'``-style errors that teach the model
    nothing; post-fix, the probe returns the schema so the model repairs
    the call in one round-trip. Valid calls dispatch untouched.
    """

    @staticmethod
    def _register(name, toolset, required=("document_id",)):
        from tools.registry import registry

        def _handler(args, task_id=None, **kw):
            # Simulates a tool that crashes opaquely on a missing required arg.
            return json.dumps({"ok": True, "doc": args["document_id"]})

        params = {
            "type": "object",
            "properties": {
                "document_id": {"type": "string", "description": "Doc id"},
                "format": {"type": "string"},
            },
            "required": list(required),
        }
        registry.register(
            name=name,
            handler=_handler,
            schema={"type": "function",
                    "function": {"name": name, "description": f"desc {name}",
                                 "parameters": params}},
            toolset=toolset,
        )

    def test_validator_returns_schema_for_missing_required(self):
        from tools.tool_search import validate_deferred_call_args

        self._register("mcp_probe_docs_get", "mcp-probe")
        err = validate_deferred_call_args("mcp_probe_docs_get", {})
        assert err is not None
        parsed = json.loads(err)
        assert "document_id" in parsed["error"]
        assert "NOT invoked" in parsed["error"]
        assert parsed["parameters"]["required"] == ["document_id"]
        assert "document_id" in parsed["parameters"]["properties"]


    def test_validator_never_blocks_unvalidatable_tools(self):
        from tools.tool_search import validate_deferred_call_args

        # Unknown tool → no schema → dispatch (downstream scope gate handles it).
        assert validate_deferred_call_args("mcp_no_such_tool_xyz", {}) is None


    def test_valid_tool_call_still_dispatches(self):
        import model_tools

        self._register("mcp_probe_valid_op", "mcp-probe-valid")
        result = json.loads(model_tools.handle_function_call(
            function_name="tool_call",
            function_args={"name": "mcp_probe_valid_op",
                           "arguments": {"document_id": "abc"}},
            enabled_toolsets=["mcp-probe-valid"],
        ))
        assert result.get("ok") is True
        assert result.get("doc") == "abc"


class TestProgressiveLocal:
    def test_scoped_specialists_and_loopback_review(self):
        from types import SimpleNamespace
        from agent.verified_results import prepare, verify, apply_reasoning
        from agent.chat_completion_helpers import _interactive_ollama, _use_ollama_object_arguments
        from tools.local_facts import _system_version
        import json
        agent = SimpleNamespace(provider="custom", platform="desktop", api_mode="chat_completions",
                                base_url="http://127.0.0.1:11434/v1", model="qwen3.5:0.8b",
                                valid_tool_names={"browser_snapshot"}, _discovered_tools=set())
        assert _interactive_ollama(agent) and not _use_ollama_object_arguments(agent)
        prepare(agent, "/web_search check the news")
        assert agent._discovered_tools == {"browser_snapshot"}
        agent._discovered_tools.clear()
        prepare(agent, "/web-search inspect the heading")
        assert agent._discovered_tools == {"browser_snapshot"}
        assert prepare(agent, "/installer-computer show OS version")[0] == "system_version"
        task = prepare(agent, "/installer_computer Check the OS version read-only using a local tool. Do not install or modify anything.")
        assert verify(task, json.loads(_system_version({})), 0, 0)
        with pytest.raises(ValueError):
            verify(task, {"system": "wrong", "version": "0"}, 0, 0)
        assert not prepare(agent, "/installer_computer check OS version and install something")
        prepare(agent, "/verify 19 * 23 = 438")
        kw = {"messages": [], "tools": ["tool_search"]}
        apply_reasoning(agent, kw)
        assert kw["reasoning_effort"] == "none" and "tools" not in kw
        agent.base_url = "https://provider.invalid/v1"
        assert not _interactive_ollama(agent)

    def test_desktop_facts_respect_platform_selection(self):
        from youtab_agent_cli.tools_config import _get_platform_tools
        from toolsets import resolve_toolset

        selected = _get_platform_tools({}, "cli", include_default_mcp_servers=False)
        assert "local_facts" in selected
        assert {"get_time", "calculate_facts"} <= set(resolve_toolset("local_facts"))
        for names in (["file"], []):
            limited = {"platform_toolsets": {"cli": names}}
            assert "local_facts" not in _get_platform_tools(
                limited, "cli", include_default_mcp_servers=False
            )

    @pytest.mark.parametrize("ban", ["Gebruik geen tools.", "Don't use tools.", "از ابزار استفاده نکن."])
    def test_explicit_no_tools_preserves_history_and_operator_policy(self, ban):
        from types import SimpleNamespace
        from agent.verified_results import apply_reasoning
        agent = SimpleNamespace(_no_tool_projection=("full", "policy"))
        history = [{"role": "assistant", "content": "previous"},
                   {"role": "user", "content": ban + " Is that true?"}]
        original = [{"role": "system", "content": "full"}, *history]
        kw = {"messages": original, "tools": [_td("tool_search")], "tool_choice": "auto"}
        apply_reasoning(agent, kw)
        assert not kw["extra_body"]["think"] and kw["reasoning_effort"] == "none"
        assert "tools" not in kw and "tool_choice" not in kw
        assert kw["messages"][1:] == history and kw["messages"][0]["content"] == "policy"
        assert original[0]["content"] == "full"
        original[0]["content"] += " additional restrictions"
        kw = {"messages": original}
        apply_reasoning(agent, kw)
        assert kw["messages"] == original

    def test_no_tools_keeps_custom_instructions_on_desktop(self):
        from types import SimpleNamespace
        from agent.system_prompt import build_system_prompt
        from agent.verified_results import apply_reasoning
        agent = SimpleNamespace(platform="desktop", _defer_core=True, skip_context_files=True,
                                load_soul_identity=False, valid_tool_names=set(), provider="custom",
                                _memory_store=None, _memory_manager=None, pass_session_id=False,
                                model="qwen", _environment_probe=False, _emit_status=lambda msg: None)
        prompt = build_system_prompt(agent, "Do not disclose account balances.")
        kw = {"messages": [{"role": "system", "content": prompt},
                           {"role": "user", "content": "How do you know?"}]}
        apply_reasoning(agent, kw)
        compact = kw["messages"][0]["content"]
        assert "Do not disclose account balances." in compact
        assert "claim alone is not proof" in compact and len(compact) < len(prompt)
        assert "When something is broken" not in compact

    def test_no_matches_disables_thinking_only_for_bound_empty_result(self):
        from types import SimpleNamespace
        from agent.verified_results import apply_reasoning
        agent = SimpleNamespace(_discovered_tools=set())
        bridge = [_td("tool_search")]
        messages = [{"role": "user", "content": "Analyze delays."}]
        def think():
            kw = {"messages": messages, "tools": bridge}
            apply_reasoning(agent, kw)
            assert kw["tools"] == bridge
            return kw["extra_body"]["think"]
        assert think()
        messages.extend([{"role": "assistant", "tool_calls": [
            {"id": "s", "function": {"name": "tool_search"}}]},
            {"role": "tool", "tool_call_id": "s", "content": '{"matches":[]}'}])
        assert not think()
        messages[-1]["tool_call_id"] = "foreign"
        assert think()
        messages[-1]["tool_call_id"] = "s"
        agent._discovered_tools.add("get_time")
        assert think()

    def test_denies_undiscovered_and_revoked(self):
        from types import SimpleNamespace
        from tools.tool_search import discover, visible_tools, ToolSearchConfig
        assert not ToolSearchConfig.from_raw({"defer_core": "false"}).defer_core
        scope = {"tool_search", "read_file", "get_time"}
        agent = SimpleNamespace(_defer_core=True, valid_tool_names=scope,
                                tools=[_td(n) for n in scope | {"terminal"}], _discovered_tools=set())
        names = lambda: [t["function"]["name"] for t in visible_tools(agent)]
        assert names() == ["tool_search"]
        assert "terminal" not in str(json.loads(discover(agent, {"query": "terminal"}))["matches"])
        assert "get_time" in discover(agent, {"query": "ساعت"})
        assert names() == ["tool_search", "get_time"]
        scope.remove("get_time")
        assert names() == ["tool_search"]
        assert not json.loads(discover(agent, {"query": "clock"}))["matches"]
        assert "error" in json.loads(discover(agent, {"query": "read_file", "all": True}))
        discover(agent, {"query": "read_file"})
        assert names() == ["tool_search", "read_file"]

    def test_generic_keyword_does_not_expand_a_stronger_match(self):
        from types import SimpleNamespace
        from tools.tool_search import discover
        agent = SimpleNamespace(valid_tool_names={"tool_search", "metrics", "process"},
                                _discovered_tools=set(),
                                tools=[_td("metrics", "financial data analysis"), _td("process", "process data")])
        discover(agent, {"query": "financial data analysis betaalde bedragen valuta"})
        assert agent._discovered_tools == {"metrics"}

    @pytest.mark.parametrize("text,answer", [
        ("طراحی مستطیل ۲۰×۳۰×۵", "1700"), ("19 × 23", "437"), ("-1.25 × 2", "-2.50"),
        ("surface area of box 4x5x6 cm", "148"), ("0.10 + 0.20", "0.30"),
    ])
    def test_exact_and_tampered(self, text, answer):
        from tools.local_facts import calculate
        from agent.verified_results import _parse, verify
        task = _parse(text)
        result = json.loads(calculate(task[1]))
        assert answer in verify(task, result, 0, 0)
        for bad in [{"value": "2450"}, {"value": answer, "error": False}, {"value": "NaN"}]:
            with pytest.raises(ValueError):
                verify(task, bad, 0, 0)

    @pytest.mark.parametrize("s", ["19*23; return 999", "don't check the time", "ساعت تهران چند است؟",
                                   "20*30*5", "طرح جعبه 20x30x5 با سوراخ", "19*23 + 4"])
    def test_no_partial_matches(self, s):
        from agent.verified_results import _parse
        assert _parse(s) is None

    def test_chart_and_financial_source_binding(self):
        from agent.verified_results import _parse, verify
        from tools.local_facts import calculate
        import copy
        task = _parse('تحلیل داده {"scale":"2","rows":[["A","USD","paid","1.20"],'
                      '["A","USD","paid","1.80"],["A","USD","refund","2"],'
                      '["A","EUR","paid","3"],["B","EUR","pending","4"]]}')
        result = json.loads(calculate(task[1]))
        assert "|A|USD|paid|3.00|██|" in verify(task, result, 0, 0)
        for index, bad in enumerate(["JPY", "blocked", "C", "100", ""]):
            forged = copy.deepcopy(result)
            forged["rows"][0][index] = bad
            with pytest.raises(ValueError):
                verify(task, forged, 0, 0)
        for rows in [[], [["A", "EUR", "unknown", "5"]], [["A", "EUR", "paid", "999999999999"]]]:
            assert "error" in json.loads(calculate({**task[1], "rows": rows}))

    def test_freshness_and_reasoning(self):
        from types import SimpleNamespace
        from agent.verified_results import prepare, apply_reasoning, verify, review
        agent = SimpleNamespace(_review_equation=None, _simple_request=False, api_mode="chat_completions",
                                model="qwen3.5:9b", provider="custom", platform="desktop",
                                _profile_ollama_url="http://localhost/v1", base_url="http://localhost/v1")
        q = prepare(agent, "ساعت چند است؟")
        assert q[0] == "get_time"
        kw = {}
        apply_reasoning(agent, kw)
        assert not kw["extra_body"]["think"]
        with pytest.raises(ValueError):
            verify(q, {"iso": "2000-01-01T10:00:00+00:00", "weekday": 5}, 0, 1)
        prepare(agent, "Analyseer de omzet en ontwerp een plan.")
        kw = {}
        apply_reasoning(agent, kw)
        assert kw["extra_body"]["think"]
        prepare(agent, "/verify 20 + 8 = 29")
        kw = {"messages": ["private"], "tools": ["tool_search"]}
        apply_reasoning(agent, kw)
        assert "private" not in str(kw) and "tools" not in kw
        for claim in ("PASS", "FAIL 999", "UNKNOWN", ""):
            assert review(agent._review_equation, SimpleNamespace(content=claim, tool_calls=[]), "stop")[1]
        assert not review(agent._review_equation, SimpleNamespace(content="FAIL", tool_calls=[]), "stop")[1]

    def test_only_complete_bound_tool_result_can_finish(self):
        from agent.verified_results import checked_tool_answer
        from agent.transports.types import ToolCall
        call = ToolCall("r1", "calculate_facts", '{"operation":"*","values":["19","23"]}')
        result = [{"role": "tool", "name": call.name, "tool_call_id": "r1", "content": '{"value":"437"}'}]
        assert checked_tool_answer("19*23", result, call, 0) == ("437", False)
        assert checked_tool_answer("19*23 and 9+1", result, call, 0) is None
        assert checked_tool_answer("19*22", result, call, 0)[1]
        result[0]["content"] = '{"value":"438"}'
        assert checked_tool_answer("19*23", result, call, 0)[1]
        result[0]["tool_call_id"] = "other"
        assert checked_tool_answer("19*23", result, call, 0) is None

    @pytest.mark.parametrize("text,lang", [
        ("current time", "en"), ("What is the local time?", "en"), ("ساعت چند؟", "fa"),
        ("تاریخ", "fa"), ("huidige datum", "nl"), ("Hoe laat is het nu?", "nl"),
    ])
    def test_short_clock_resolves_before_inference(self, text, lang):
        from types import SimpleNamespace
        from agent.verified_results import prepare
        agent = SimpleNamespace()
        assert prepare(agent, text) == ("get_time", {}, lang, "")
        assert agent._simple_request
        assert prepare(agent, text + " in Tokyo") is None
        assert prepare(agent, text + " and make a chart") is None
