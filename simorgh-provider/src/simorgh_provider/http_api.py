"""REST and raw SSE use the same backend; no new identity or outcome authority."""
import asyncio
from typing import Literal
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
import httpx
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .backend import Backend, authorization, response_body


class ThreadInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str | None = Field(default=None, max_length=255)


class MessageInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    message: dict


class ProjectInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    file_id: str = Field(min_length=1, max_length=128)
    operation: Literal["scan_project", "detect_languages", "analyze_deps", "understand_project"]


def bearer(value):
    if not value or not value.startswith("Bearer "):
        raise HTTPException(401, "credential_required")
    token = value[7:]
    try:
        authorization(token)
    except ValueError:
        raise HTTPException(401, "credential_required") from None
    return token


def create_app(backend: Backend):
    @asynccontextmanager
    async def lifespan(app):
        yield
        await backend.close()

    app = FastAPI(title="Simorgh Provider - canonical Brain transport", version="0.2.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.exception_handler(httpx.RequestError)
    async def unavailable(request, exc):
        return JSONResponse({"detail": "canonical_backend_unavailable"}, status_code=503)

    @app.exception_handler(TimeoutError)
    async def deadline(request, exc):
        return JSONResponse({"detail": "canonical_deadline_exceeded"}, status_code=504)

    @app.get("/health/live")
    async def live():
        return {"service": "simorgh-provider", "transport": "live", "production_ready": False}

    @app.get("/v1/models")
    async def models(authorization: str | None = Header(default=None)):
        response = await backend.models(bearer(authorization))
        payload = response_body(response)
        if response.status_code == 200:
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise HTTPException(502, "canonical_catalog_required")
            payload = {"object": "list", "data": [m for m in payload["data"]
                if isinstance(m, dict) and m.get("id") == "simorgh"]}
        return JSONResponse(payload, status_code=response.status_code)

    @app.post("/v1/chat/completions")
    async def inference(body: dict, authorization: str | None = Header(default=None)):
        token = bearer(authorization)
        if body.get("model") != "simorgh":
            raise HTTPException(404, "simorgh_model_required")
        if "stream" in body and not isinstance(body["stream"], bool):
            raise HTTPException(422, "boolean_stream_required")
        deadline = asyncio.get_running_loop().time() + backend.wall_seconds
        async with asyncio.timeout_at(deadline):
            response = await backend.open_completion(token, body)
            if response.status_code != 200 or body.get("stream") is not True:
                try:
                    await response.aread()
                    payload = response_body(response)
                    status = 502 if isinstance(payload, dict) and payload.get("detail") == "canonical_non_json_response" else response.status_code
                    return JSONResponse(payload, status_code=status)
                finally:
                    await response.aclose()
        if "text/event-stream" not in response.headers.get("content-type", ""):
            await response.aclose()
            raise HTTPException(502, "canonical_sse_required")

        async def events():
            try:
                async for chunk in backend.chunks(response, deadline=deadline):
                    yield chunk
            except (TimeoutError, httpx.RequestError):
                # OpenAI clients recognize this as failure, never a [DONE].
                yield b'data: {"error":{"type":"api_error","code":"canonical_incomplete","message":"The canonical stream did not complete."}}\n\n'
        return StreamingResponse(events(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/threads")
    async def create_thread(body: ThreadInput, authorization: str | None = Header(default=None)):
        response = await backend.create_thread(bearer(authorization), body.title)
        body = response_body(response)
        status = 502 if isinstance(body, dict) and body.get("detail") == "canonical_non_json_response" else response.status_code
        return JSONResponse(body, status_code=status)

    @app.post("/v1/threads/{thread_id}/messages")
    async def chat(thread_id: str, body: MessageInput, stream: bool = True, authorization: str | None = Header(default=None)):
        token = bearer(authorization)
        deadline = asyncio.get_running_loop().time() + backend.wall_seconds
        try:
            async with asyncio.timeout_at(deadline):
                if not stream:
                    result = await backend.collect(token, thread_id, body.message)
                    return JSONResponse(result, status_code=result["upstream_status"])
                response = await backend.open_chat(token, thread_id, body.message)
        except ValueError:
            raise HTTPException(422, "invalid_thread_or_payload") from None
        if response.status_code != 200:
            try:
                async with asyncio.timeout_at(deadline):
                    await response.aread()
                return JSONResponse(response_body(response), status_code=response.status_code)
            finally:
                await response.aclose()
        if "text/event-stream" not in response.headers.get("content-type", ""):
            await response.aclose()
            raise HTTPException(502, "canonical_sse_required")
        async def events():
            try:
                async for chunk in backend.chunks(response, deadline=deadline):
                    yield chunk
            except TimeoutError:
                yield b'event: transport_error\ndata: {"detail":"canonical_deadline_exceeded","task_verified":false}\n\n'
            except httpx.RequestError:
                yield b'event: transport_error\ndata: {"detail":"canonical_backend_unavailable","task_verified":false}\n\n'
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/project-analysis")
    async def project_analysis(body: ProjectInput, authorization: str | None = Header(default=None)):
        response = await backend.project_analysis(bearer(authorization), body.file_id, body.operation)
        return JSONResponse(response_body(response), status_code=response.status_code)

    return app
