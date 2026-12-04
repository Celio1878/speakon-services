"""FastAPI application factory for SpeakOn Services."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.middleware import PrivateNetworkAccessMiddleware


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str
    service: str
    version: str


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the SpeakOn FastAPI application."""
    cfg = settings or get_settings()
    application = FastAPI(
        title=cfg.app_name,
        version=cfg.version,
        description="Local-first FastAPI orchestrator for SpeakOn.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_private_network=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-SpeakOn-Device"],
    )
    application.add_middleware(PrivateNetworkAccessMiddleware, allowed_origins=cfg.cors_origins)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        """Return service liveness status."""
        return HealthResponse(status="ok", service="speakon-services", version=cfg.version)

    return application


app = create_app()
