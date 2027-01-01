import logging
import time

from app.monitoring.metrics import UNMATCHED_ROUTE, record_http_request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)


class MetricsMiddleware(BaseHTTPMiddleware):
    """Record per-request HTTP metrics with a BOUNDED route-template label.

    ``MetricsMiddleware`` is registered first in ``main.py`` and is therefore the
    innermost middleware, wrapping the router directly. FastAPI's ``APIRoute``
    sets ``scope["route"]`` while routing runs *inside* ``call_next``, so the
    matched route template is available on the shared ``request.scope`` only AFTER
    ``call_next`` returns. Using ``request.url.path`` (raw) instead would
    reintroduce the BN-08 unbounded cardinality on id-bearing routes.

    Instrumentation is best-effort: an unmatched request has no ``scope["route"]``
    and collapses to a single ``__unmatched__`` bucket, and the whole measurement
    is wrapped so a telemetry error can never turn a real response (e.g. a clean
    404) into a 500.
    """

    async def dispatch(self, request, call_next):
        method = request.method
        start = time.perf_counter()

        response = await call_next(request)

        try:
            duration = time.perf_counter() - start
            route = request.scope.get("route")
            route_template = getattr(route, "path", None) or UNMATCHED_ROUTE
            record_http_request(method, route_template, response.status_code, duration)
        except Exception:
            # Telemetry must never convert a real response into a 500.
            logger.debug("http metric recording failed", exc_info=True)

        return response
