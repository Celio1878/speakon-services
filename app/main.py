"""FastAPI application factory for SpeakOn Services."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.middleware import PrivateNetworkAccessMiddleware
from app.llm.base import LLMProvider, ModelInfo
from app.llm.ollama import OllamaLLMProvider


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str
    service: str
    version: str


class ModelsResponse(BaseModel):
    """Response payload for locally available Ollama models."""

    models: list[ModelInfo]


def get_llm_provider(settings: Settings = Depends(get_settings)) -> LLMProvider:
    """FastAPI dependency returning an OllamaLLMProvider."""
    return OllamaLLMProvider(settings=settings)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the SpeakOn FastAPI application."""
    cfg = settings or get_settings()
    llm_singleton = OllamaLLMProvider(settings=cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await llm_singleton.aclose()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.version,
        description="Local-first FastAPI orchestrator for SpeakOn.",
        lifespan=lifespan,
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

    def _default_llm() -> LLMProvider:
        return llm_singleton

    application.dependency_overrides[get_llm_provider] = _default_llm

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        """Return service liveness status."""
        return HealthResponse(status="ok", service="speakon-services", version=cfg.version)

    @application.get("/api/models", response_model=ModelsResponse, tags=["llm"])
    async def list_models(llm: LLMProvider = Depends(get_llm_provider)) -> ModelsResponse:
        """List locally available Ollama models without triggering pulls."""
        models = await llm.list_models()
        return ModelsResponse(models=models)

    return application


app = create_app()
