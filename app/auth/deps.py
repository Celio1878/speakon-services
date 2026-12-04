"""FastAPI dependencies and LAN paired-device middleware."""

from __future__ import annotations

import hmac
from collections.abc import Iterator

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session, select
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

from app.core.security import hash_token, is_loopback_host
from app.db.models import AuthSession, PairedDevice, User, utc_now

_bearer_scheme = HTTPBearer(auto_error=False)
_LAN_EXEMPT_PATHS = frozenset({"/health", "/api/pairing/claim"})


def get_db(request: Request) -> Iterator[Session]:
    """Yield a SQLModel session bound to the app's engine."""
    engine = request.app.state.engine
    with Session(engine) as session:
        yield session


def verify_device_header(db: Session, header_value: str | None) -> PairedDevice | None:
    """Validate `X-SpeakOn-Device: <device_id>.<secret>` against non-revoked PairedDevice."""
    if not header_value or "." not in header_value:
        return None
    device_id, raw_secret = header_value.split(".", 1)
    if not device_id or not raw_secret:
        return None
    device = db.get(PairedDevice, device_id)
    if device is None or device.revoked_at is not None:
        return None
    if not hmac.compare_digest(hash_token(raw_secret), device.secret_hash):
        return None
    device.last_seen_at = utc_now()
    db.add(device)
    db.commit()
    return device


class LANDeviceAuthMiddleware(BaseHTTPMiddleware):
    """Require paired-device secret (`X-SpeakOn-Device`) on all non-loopback HTTP requests."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method == "OPTIONS" or request.url.path in _LAN_EXEMPT_PATHS:
            return await call_next(request)

        client_host = request.client.host if request.client else None
        if not is_loopback_host(client_host):
            engine = request.app.state.engine
            with Session(engine) as db:
                device = verify_device_header(db, request.headers.get("x-speakon-device"))
                device_id = device.id if device is not None else None
            if device_id is None:
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Paired device header X-SpeakOn-Device required for LAN access"},
                )
            request.state.paired_device_id = device_id

        return await call_next(request)


def require_loopback(request: Request) -> None:
    """Reject non-loopback requests to sensitive local-only endpoints with 403."""
    client_host = request.client.host if request.client else None
    if not is_loopback_host(client_host):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This endpoint is restricted to loopback (127.0.0.1) access",
        )


def authenticate_access_token(db: Session, token: str) -> User | None:
    """Validate opaque access token and return owning User or None."""
    session_row = db.exec(select(AuthSession).where(AuthSession.access_token_hash == hash_token(token))).first()
    if session_row is None or session_row.revoked_at is not None:
        return None
    if session_row.access_expires_at < utc_now():
        return None
    return db.get(User, session_row.user_id)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """FastAPI dependency returning the authenticated User from Bearer token."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    user = authenticate_access_token(db, credentials.credentials)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session")
    return user
