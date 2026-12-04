"""HTTP middlewares for Private Network Access (PNA) and per-request correlation IDs."""

from __future__ import annotations

from uuid import uuid4

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response


class PrivateNetworkAccessMiddleware(BaseHTTPMiddleware):
    """Ensure `Access-Control-Allow-Private-Network: true` is sent only to allowlisted origins."""

    def __init__(self, app: object, allowed_origins: list[str]) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origins = set(allowed_origins)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        origin = request.headers.get("origin")
        if (
            origin
            and origin in self._allowed_origins
            and request.headers.get("access-control-request-private-network") == "true"
        ):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        elif "access-control-allow-private-network" in response.headers:
            del response.headers["access-control-allow-private-network"]
        return response


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Bind a correlation request_id into structlog contextvars and response headers."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        req_id = request.headers.get("x-request-id") or str(uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            structlog.contextvars.clear_contextvars()
