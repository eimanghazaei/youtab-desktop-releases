"""One-shot layout or local question translation. Never accepts attachment bytes."""
import contextlib
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit


def inventory(selected=None):
    from dotenv import dotenv_values
    from youtab_agent_cli import network_policy as policy
    from youtab_agent_cli.config import is_provider_enabled
    from youtab_agent_cli.inventory import build_models_payload, load_picker_context

    values = dotenv_values(Path(os.environ["YOUTAB_AGENT_HOME"]) / ".env", interpolate=False)
    for name, value in values.items():
        if value and re.fullmatch(r"[A-Z][A-Z0-9_]*_(API_KEY|AUTH_TOKEN|ACCESS_TOKEN)", name):
            os.environ[name] = value
    ctx = load_picker_context()
    excluded = set(ctx.excluded_providers or ()) | {"main", "auto", "youtab", "moa", "ollama"}
    models = {}
    for slug, cfg in ctx.user_providers.items():
        if slug in excluded or not isinstance(cfg, dict):
            continue
        if not is_provider_enabled(cfg) and not (slug.startswith("work-") and cfg.get("work_explanation") is True):
            continue
        url = str(cfg.get("base_url") or "").rstrip("/")
        try:
            u = urlsplit(url)
            if not u.hostname or u.scheme not in ("http", "https") or u.username is not None or u.query or u.fragment:
                continue
            policy.check_provider(url)
        except (ValueError, PermissionError):
            continue
        ref = cfg.get("key_env") or cfg.get("api_key_env")
        key = values.get(ref) if ref else cfg.get("api_key")
        if (ref and not key) or (key and u.scheme != "https"):
            continue
        for model in [cfg.get("model"), *(cfg.get("models") or ())]:
            if isinstance(model, str) and re.fullmatch(r"[\w.:-][\w./:-]{0,180}", model) and not re.search(r"embed|:cloud|-cloud", model, re.I):
                models[slug + "/" + model] = (url, key)
    if policy.MODE == "Online" and selected not in models:
        rows = build_models_payload(ctx, explicit_only=True, picker_hints=True, probe_custom_providers=False)["providers"]
        for row in rows:
            slug = row["slug"]
            if slug in excluded or row.get("is_user_defined") or not row.get("authenticated"):
                continue
            if not is_provider_enabled(ctx.user_providers.get(slug)):
                continue
            for model in row.get("models") or ():
                if isinstance(model, str) and model not in (row.get("unavailable_models") or ()) and not re.search(r"embed|image-gen|whisper|tts-", model, re.I):
                    if slug == "deepseek" and values.get("DEEPSEEK_API_KEY"):
                        models.setdefault(slug + "/" + model, ("https://api.deepseek.com", values["DEEPSEEK_API_KEY"]))
                    else:
                        models.setdefault(slug + "/" + model, None)
    return models


def translate_question(question, policy, *, warm=False):
    import httpx
    import ipaddress
    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from app.files.work_intent import PersonalIntent, split_reference

    if not isinstance(question, str) or not 0 < len(question) <= 500:
        raise ValueError
    from app.files.work_analytics import resolve
    try:
        plan = resolve(question)
    except ValueError as exc:
        # Clarification and denial belong to Brain. Let it re-evaluate the exact
        # input even when no executable candidate can be offered to the translator.
        if not str(exc).startswith("work_clarify_"):
            raise
        plan = None
    text, _ = split_reference(question)
    if plan and plan[0].operation == "chart":
        text = text.lstrip("/")
    if re.search(r'["\x00-\x1f:/@\\]', text):
        return []
    path = Path(os.environ["YOUTAB_AGENT_HOME"]) / "config.yaml"
    config = (yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}) if path.exists() else {}
    candidates = set()
    for slug, cfg in (config.get("providers") or {}).items():
        if not (isinstance(cfg, dict) and slug.startswith("work-") and cfg.get("work_explanation") is True):
            continue
        url = urlsplit(str(cfg.get("base_url", "")))
        model = cfg.get("model")
        if (url.scheme not in ("http", "https") or url.port != 11434 or url.path.rstrip("/") not in ("", "/v1")
                or url.username is not None or url.query or url.fragment or not isinstance(model, str)
                or not re.fullmatch(r"qwen[\w.:-]{1,80}", model, re.I) or re.search("cloud|embed", model, re.I)):
            continue
        try:
            ip = ipaddress.IPv4Address(url.hostname or "")
            if not any(ip in ipaddress.ip_network(net) for net in
                       ("127.0.0.0/8", "100.64.0.0/10", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")):
                continue
            origin = f"{url.scheme}://{ip}:11434"
            policy.check_provider(origin)
        except (ValueError, PermissionError):
            continue
        candidates.add((origin, model))
    if len(candidates) > 1:
        return []
    origin, model = next(iter(candidates), ("http://127.0.0.1:11434", None))
    if warm and origin != "http://127.0.0.1:11434":
        return []
    policy.check_provider(origin)
    with httpx.Client(timeout=httpx.Timeout(115, connect=4), trust_env=False, follow_redirects=False) as client:
        installed = [m.get("name") for m in client.get(origin+"/api/tags").raise_for_status().json()["models"]
                     if not m.get("remote_host") and not m.get("remote_model")]
        if model is None:
            model = next((m for m in sorted(installed, key=lambda value: value!="qwen3.5:9b") if isinstance(m, str) and re.fullmatch(r"qwen[\w.:-]+",m,re.I)
                          and not re.search("cloud|embed",m,re.I)), None)
        if not model or model not in installed:
            return []
        options = dict(temperature=0, num_predict=48, num_ctx=2048)
        if warm:
            # Load only the configured on-device model, without a prompt or file.
            default = config.get("model") or {}
            if (origin != "http://127.0.0.1:11434" or default.get("model", default.get("default")) != model
                    or default.get("base_url", "").rstrip("/") not in (origin, origin + "/v1")):
                return []
            client.post(origin+"/api/chat", json=dict(model=model, stream=False, messages=[],
                        keep_alive="15m", options=options)).raise_for_status()
            return []
        system = ("Translate only the user's question into a read DSL. Never answer, calculate, use tools or select columns. "
                  "Totals and how many hours booked mean sum/hours. Comparing detail to summary or checking "
                  "for discrepancies in booked hours means reconcile/hours. Revenue minus expenses means net/profit. "
                  "Predicting profit and loss means forecast/profit. For ambiguous, negated or filtered queries "
                  "use clarify/unknown. Count records means count_rows/rows. Return only operation and measure.")
        schema = PersonalIntent.model_json_schema()
        if plan:
            # Allow refusal, never arbitrary tool names, time windows or amounts.
            for field, value in plan[0].model_dump().items():
                schema["properties"][field]["enum"] = [value, "clarify" if field=="operation" else "unknown"]
            system = ("Translate to the supported operation and measure. Use clarify/unknown only "
                      "if ambiguous. Return JSON only. Candidate: "+str(plan[0].model_dump()))
            if plan[0].operation == "shipment_gap":
                system += " Orders still awaiting shipment or nog niet verzonden = shipment_gap/rows."
            if plan[0].operation == "forecast":
                if not re.search(r"[\u0600-\u06ff]", text):
                    system += " Expected earnings, winst and wat houden we over mean forecast/profit."

                system += (" سود و زیان = profit and loss (profit). پیش بینی کن = forecast. "
                           "ماه آینده = next month. Data coverage dates are not forecast horizons.")
        payload = dict(model=model, stream=False, think=False, format=schema,
                       messages=[dict(role="system", content=system), dict(role="user", content=text)],
                       options=options, keep_alive="15m")
        body = client.post(origin+"/api/chat", json=payload).raise_for_status().json()
        if (body.get("model") != model or body.get("done_reason") != "stop" or not body.get("done")
                or body["message"].get("tool_calls") or body.get("remote_host")):
            raise ValueError
        dsl = body["message"]["content"]
        if not isinstance(dsl, str) or len(dsl) > 256:
            raise ValueError
        # Send only bounded timing counters to the local diagnostics log.
        times = [body.get(k, -1) // 1_000_000 for k in ("load_duration", "prompt_eval_duration", "eval_duration")]
        return [json.dumps(dict(model=model, dsl=dsl, tokens=body["prompt_eval_count"])), json.dumps(times)]


def execute(request):
    from youtab_agent_cli import network_policy
    network_policy.install()
    if request == {"warm": True}:
        return translate_question("warm", network_policy, warm=True)
    if set(request) == {"question"}:
        return translate_question(request["question"], network_policy)
    models = inventory(request.get("id"))
    if request == {}:
        return list(models)
    if set(request) != {"id", "multi"} or type(request["multi"]) is not bool:
        raise ValueError
    endpoint = models[request["id"]]
    slug, model = request["id"].split("/", 1)
    hint = "multiple steps" if request["multi"] else "a single step"
    messages = [{"role": "user", "content": (
        f"Select a layout for a calculation with {hint}. Prefer words for a single step and symbols for multiple steps. "
        'Return only a JSON object, either {"layout":"words"} or {"layout":"symbols"}.'
    )}]
    if endpoint:
        import httpx
        url, key = endpoint
        headers = {"Authorization": "Bearer " + key} if key else {}
        native = urlsplit(url).port == 11434 and url.endswith("/v1") and not key
        dest = url[:-3] + "/api/chat" if native else url + "/chat/completions"
        network_policy.check_provider(dest)
        schema = {"type": "object", "properties": {"layout": {"type": "string", "enum": ["words", "symbols"]}},
                  "required": ["layout"], "additionalProperties": False}
        options = {"think": False, "format": schema, "options": {"num_predict": 64, "temperature": 0}} if native else {"max_tokens": 64}
        if slug == "deepseek":
            options["thinking"] = {"type": "disabled"}
            options["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=45, trust_env=False, follow_redirects=False) as client:
            response = client.post(dest, headers=headers, json=dict(model=model, messages=messages, stream=False, **options))
            body = response.raise_for_status().json()
        if native:
            if not body.get("done") or body.get("done_reason") == "length":
                raise ValueError
            choice = body["message"]["content"]
        else:
            if body["choices"][0]["finish_reason"] != "stop":
                raise ValueError
            choice = body["choices"][0]["message"]["content"]
    else:
        from agent.auxiliary_client import resolve_provider_client
        client, resolved = resolve_provider_client(provider=slug, model=model)
        if not client or not resolved:
            raise ValueError
        response = client.chat.completions.create(model=resolved, messages=messages, timeout=40)
        if response.choices[0].finish_reason != "stop":
            raise ValueError
        choice = response.choices[0].message.content
    # Keep duplicate keys visible and reject nested objects, numbers and extra fields.
    if not isinstance(choice, str) or len(choice) > 160 or not re.fullmatch(
            r'\s*\{\s*"layout"\s*:\s*"(words|symbols)"\s*\}\s*', choice):
        raise ValueError
    return [json.loads(choice)["layout"]]


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        # Electron writes UTF-8 bytes. Isolated Windows Python ignores PYTHONUTF8
        # and otherwise decodes the pipe as the local ANSI code page.
        result = execute(json.loads(sys.stdin.buffer.read().decode("utf-8", errors="strict")))
    print(json.dumps(result))
