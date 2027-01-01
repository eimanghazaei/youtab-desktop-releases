"""One fixed canonical backend; no retries, routing, credentials or state store."""
import asyncio
import re
from urllib.parse import urlsplit

import httpx
import anyio

CHAT = "/v1/youtab_chat/threads"


def response_body(response):
    """Fail closed on invalid upstream JSON without exposing raw error pages."""
    try:
        return response.json()
    except ValueError:
        return {"detail": "canonical_non_json_response", "upstream_status": response.status_code}


def thread_path(thread_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", thread_id):
        raise ValueError("invalid_thread_id")
    return f"{CHAT}/{thread_id}/messages"


def authorization(token: str) -> dict:
    if not token or any(c.isspace() for c in token):
        raise ValueError("credential_required")
    return {"Authorization": f"Bearer {token}"}


class Backend:
    def __init__(self, base_url: str, *, transport=None, wall_seconds=900):
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("invalid_trusted_gateway_url")
        self.wall_seconds = wall_seconds
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), transport=transport,
            timeout=httpx.Timeout(60, connect=10), follow_redirects=False,
        )

    async def close(self):
        await self.client.aclose()

    async def create_thread(self, token: str, title: str | None):
        # Authentication/tenant/user/revocation are checked by the canonical API.
        async with asyncio.timeout(self.wall_seconds):
            return await self.client.post(CHAT, headers=authorization(token), json={"title": title})

    async def open_chat(self, token: str, thread_id: str, message: dict):
        request = self.client.build_request(
            "POST", thread_path(thread_id), headers=authorization(token), json=message,
        )
        return await self.client.send(request, stream=True)

    async def models(self, token: str):
        async with asyncio.timeout(self.wall_seconds):
            return await self.client.get("/v1/models", headers=authorization(token))

    async def project_analysis(self, token: str, file_id: str, operation: str):
        async with asyncio.timeout(self.wall_seconds):
            return await self.client.post("/v1/project-analysis", headers=authorization(token),
                                          json={"file_id": file_id, "operation": operation})

    async def open_completion(self, token: str, body: dict):
        request = self.client.build_request(
            "POST", "/v1/chat/completions", headers=authorization(token), json=body,
        )
        return await self.client.send(request, stream=True)

    async def chunks(self, response, *, deadline=None):
        try:
            deadline = deadline if deadline is not None else asyncio.get_running_loop().time() + self.wall_seconds
            async with asyncio.timeout_at(deadline):
                async for chunk in response.aiter_bytes():
                    yield chunk
        finally:
            with anyio.CancelScope(shield=True):
                await response.aclose()

    async def collect(self, token: str, thread_id: str, message: dict):
        # This result describes transport, never self-certified business success.
        async with asyncio.timeout(self.wall_seconds):
            response = await self.open_chat(token, thread_id, message)
            try:
                if response.status_code != 200:
                    await response.aread()
                    return {"upstream_status": response.status_code, "transport_complete": False,
                            "body": response_body(response)}
                if "text/event-stream" not in response.headers.get("content-type", ""):
                    raise ValueError("canonical_sse_required")
                parts = []; size = 0
                async for chunk in self.chunks(response):
                    size += len(chunk)
                    if size > 4 * 1024 * 1024:
                        raise ValueError("mcp_response_limit")
                    parts.append(chunk)
                return {"upstream_status": 200, "sse": b"".join(parts).decode("utf-8"),
                        "transport_complete": True,
                        "verification_scope": "Canonical SSE retained; EOF does not prove task success."}
            finally:
                with anyio.CancelScope(shield=True):
                    await response.aclose()
