"""Official MCP stdio surface, installed by the existing Runtime MCP loader."""
import os
from mcp.server.fastmcp import FastMCP
from .backend import Backend, response_body


def build_server(backend: Backend):
    server = FastMCP("Simorgh", instructions="Canonical Brain capability provider. Results retain upstream evidence; transport completion is not task verification.")

    def account_bearer(error_code: str = "invalid_first_party_account_bearer") -> str | None:
        meta = server.get_context().request_context.meta
        account = meta.model_extra.get("youtab/account_bearer") if meta is not None else None
        if account is not None and (not isinstance(account, str) or not account
                                    or any(char.isspace() for char in account)
                                    or account == os.environ.get("SIMORGH_GATEWAY_TOKEN", "")):
            raise ValueError(error_code)
        return account

    @server.tool()
    async def simorgh_create_conversation(title: str | None = None) -> dict:
        """Create under the active host account when supplied; otherwise use the configured Gateway JWT."""
        response = await backend.create_thread(account_bearer() or os.environ.get("SIMORGH_GATEWAY_TOKEN", ""), title)
        return {"upstream_status": response.status_code, "body": response_body(response)}

    @server.tool()
    async def simorgh_chat(thread_id: str, message: dict) -> dict:
        """Send canonical chat; business reads require first-party request metadata and account auth."""
        if "business_read" in message:
            meta = server.get_context().request_context.meta
            trusted = meta.model_extra if meta is not None else {}
            original = trusted.get("youtab/original_user_task")
            account = account_bearer("business_read_requires_bound_original_request")
            if (not isinstance(original, str) or not original
                    or account is None):
                raise ValueError("business_read_requires_bound_original_request")
            # The model may propose a read, but only the host turn becomes the request.
            return await backend.collect(account, thread_id, {**message, "content": original})
        return await backend.collect(os.environ.get("SIMORGH_GATEWAY_TOKEN", ""), thread_id, message)

    async def analysis(file_id, operation):
        response = await backend.project_analysis(os.environ.get("SIMORGH_GATEWAY_TOKEN", ""), file_id, operation)
        return {"upstream_status": response.status_code, "body": response_body(response)}

    @server.tool()
    async def scan_project(file_id: str) -> dict:
        """Inspect an owned uploaded project ZIP by file_id: relative paths, extensions, sizes and issues. No host path, customer code execution or model call. Requires configured canonical analysis backend; upstream errors are not success."""
        return await analysis(file_id, "scan_project")

    @server.tool()
    async def detect_languages(file_id: str) -> dict:
        """Count languages by file extension in an owned uploaded ZIP. Frequency is not semantic language proof. No model selection or credentials accepted; Gateway ownership and sandbox limits apply."""
        return await analysis(file_id, "detect_languages")

    @server.tool()
    async def analyze_deps(file_id: str) -> dict:
        """Analyze Python static imports in an owned uploaded ZIP. Return local/unresolved edges, coverage and orphan candidates; candidates do not prove unused code. Unsupported-language/dynamic-import issues remain explicit. Static analysis does not verify task completion."""
        return await analysis(file_id, "analyze_deps")

    @server.tool()
    async def understand_project(file_id: str) -> dict:
        """Combine bounded file/language/Python import/duplicate facts for an owned uploaded ZIP. Architecture and data-flow remain not_assessed. No automatic model summarization or truth promotion; incomplete evidence stays partial."""
        return await analysis(file_id, "understand_project")

    return server
