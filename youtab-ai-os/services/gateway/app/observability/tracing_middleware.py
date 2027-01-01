from starlette.middleware.base import BaseHTTPMiddleware

from app.observability.request_context import (
    generate_request_id
)

class RequestTracingMiddleware(BaseHTTPMiddleware):

    async def dispatch(self, request, call_next):

        request_id = generate_request_id()

        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id

        return response
