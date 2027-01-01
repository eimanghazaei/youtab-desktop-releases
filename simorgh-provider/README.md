# Simorgh Provider 0.2.0 - local canonical transport candidate

Installable MCP capability provider and REST/chat-SSE adapter for the **existing** canonical Youtab Chat backend. It owns no Brain, planner, execution loop, handler catalog, memory, credentials store or run ledger. The benchmark environment remains in the existing AIOS checkout. Product sources were not changed.

This is not a production release. Version 0.2.0 adds `/v1/models` and `/v1/chat/completions` as transparent transports for the new canonical Brain profile. They require that profile to be enabled and accepted on the configured backend; the old Engine proxy is not relabeled. The catalog exposes only `simorgh`, and other requested model IDs are rejected. Native JSON/options and upstream SSE remain intact; transport never certifies task success. Remote MCP HTTP/OAuth and multi-device tests remain open in the authoritative internal roadmap.

For an isolated named Runtime installation, use the existing custom-provider catalog with `name: simorgh`, `model: simorgh`, `api_mode: chat_completions`, the running Provider's `/v1` base URL, and `key_env: SIMORGH_INFERENCE_TOKEN`. The variable holds a dedicated canonical inference-resource credential in RAM, not a physical model gateway master key. Task REST/MCP uses its existing account credential instead; these token types are not interchangeable. Do not change an operator home or production tenant flag from a test. The backend flag `simorgh_inference_enabled` defaults off and has an explicit schema migration/rollback gate.

## Install

Python 3.11–3.13. Use a separate virtual environment:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install .
.venv/Scripts/simorgh-provider.exe --help
```

Linux/macOS use `.venv/bin/python` and `.venv/bin/simorgh-provider`. `requirements-environment.lock` records the tested environment, including test dependencies; it is not a cross-platform production lock. Direct runtime dependencies are pinned in `pyproject.toml`.

Set `SIMORGH_GATEWAY_URL` to the trusted canonical Gateway base URL, with no credential/query in the URL. MCP requires `SIMORGH_GATEWAY_TOKEN` supplied by the operator's secure process environment. Use a canonical user JWT with the intended ownership; never a model-provider API key or a shared master key. No `.env` is loaded or written. Do not place secrets in sample configuration, command arguments, logs, repository files or reports.

## MCP first

Run `simorgh-provider mcp`. The existing Runtime MCP loader can start it with the sample in `examples/runtime-mcp.yaml`; merge that sample manually into the existing operator configuration after supplying an installed executable path. The sample is not automatically installed. Environment variables are references, not persisted credentials.

Tools:

- `simorgh_create_conversation(title: optional string)` forwards canonical thread creation.
- `simorgh_chat(thread_id: string, message: object)` forwards the entire canonical user-message object and returns raw SSE plus upstream transport status.

The process has one configured user's authority. It is not a multi-tenant hosted service identity. Credentials, tenant IDs, backend URLs and arbitrary execution permissions are not tool arguments. Canonical Gateway validates JWT, revocation and ownership. Runtime's existing resource/prompt helpers are retained; no core loop change is required. Managed Runtime effects still require the existing signed/scoped admission contract.

## REST and chat SSE

Run `simorgh-provider http --port 8020`. This candidate binds only to `127.0.0.1`; public exposure, TLS, admission/rate limits and deployment are separate gates.

| Endpoint | Contract |
| --- | --- |
| `GET /health/live` | Process liveness; explicitly `production_ready: false` |
| `POST /v1/threads` | Canonical bearer JWT; body `{"title":"Example"}` |
| `POST /v1/threads/{id}/messages` | Canonical bearer JWT; body `{"message":{"content":"Example","reasoning_effort":"high"}}`; raw SSE by default |
| Same endpoint with `?stream=false` | Collected canonical SSE, up to 4 MiB; transport metadata only |

Canonical message fields such as files/tier/reasoning are preserved; the backend enforces its schema. Thread identifiers cannot escape the fixed canonical path. No backend redirect is followed. Every HTTP caller retains its own bearer identity. Streaming forwards upstream errors and preserves events; an adapter transport fault emits `transport_error` with `task_verified: false`. EOF is never a business-success assertion.

The shared wall deadline is 900 seconds including header wait and streaming; HTTP read inactivity is bounded at 60 seconds and connection establishment at 10 seconds. Received traffic permits further progress within the finite wall budget. The adapter does not reinterpret heartbeats as task progress or implement a repair loop; semantic progress and bounded Qwen repairs belong in the existing Brain. Disconnect/cancellation closes the local upstream connection; remote cancellation acknowledgement is not proven. No dispatched effect is retried automatically.

## Evidence and acceptance

```powershell
$env:SIMORGH_TEST_RUNTIME_SOURCE = '<absolute path to existing Youtab-Agent-Runtime checkout>'
.venv/Scripts/python.exe -m pytest tests -q
```

36 local conformance tests passed in the reviewed snapshot. One test exercises the actual Runtime loader, actual MCP stdio subprocess and real HTTP against a controlled canonical-shaped backend. This proves protocol integration, not live Brain behavior, model quality, real JWT isolation, load performance or production readiness. The first Runtime test had an incorrect two-tool expectation; Runtime correctly adds four helper tools. That failed attempt is preserved. Starlette warns about its deprecated httpx test-client adapter; the Runtime-compatible MCP/httpx pins were preserved.

Architecture and separate work-package reports are under the existing roadmap's `reports/P03.16*`. The visible target diagram is `docs/provider-architecture.svg`. Dotted/planned capabilities are not implemented claims. Current canonical Chat also has an EP0 pre-Brain seam: supersession/convergence remains gated.

## Local rollback

Stop only the provider process you started and remove its optional entry from the operator MCP configuration. The work created no production configuration, database state, service, remote repository or deployment. Preserve existing benchmark files, evidence and user checkouts. No merge or deployment is authorized by these instructions.
