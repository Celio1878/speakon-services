"""FastAPI application factory for SpeakOn Services."""

from __future__ import annotations

import importlib.util
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlmodel import Session

from app.analytics.drills_router import router as drills_router
from app.analytics.router import router as analytics_router
from app.auth.deps import LANDeviceAuthMiddleware
from app.auth.mailer import Mailer, SMTPResendMailer
from app.auth.oauth import OAuthVerifier, OAuthVerifierProtocol
from app.auth.router import router as auth_router
from app.core.config import Settings, get_settings
from app.core.db import check_db_integrity, create_db_engine, ensure_secure_data_dir, init_db
from app.core.logging import configure_logging
from app.core.middleware import PrivateNetworkAccessMiddleware, RequestIDMiddleware
from app.core.rate_limit import SlidingWindowLimiter, limiter
from app.core.resilience import ProviderError
from app.llm.base import LLMProvider, ModelInfo
from app.llm.ollama import OllamaLLMProvider
from app.mandarin.router import router as mandarin_router
from app.mandarin.seeder import seed_mandarin_curriculum
from app.pairing.router import router as pairing_router
from app.pipeline.audio_store import LocalAudioStore
from app.pipeline.orchestrator import VoiceTurnOrchestrator
from app.sessions.debrief_router import router as debrief_router
from app.sessions.router import router as sessions_router
from app.sessions.seeds import seed_roleplays
from app.sessions.voices_router import router as voices_router
from app.storage.router import router as storage_router
from app.storage.service import run_startup_hygiene
from app.stt.base import STTProvider
from app.stt.faster_whisper import FasterWhisperSTTProvider
from app.tts.base import TTSProvider
from app.tts.kokoro_provider import KokoroTTSProvider
from app.tts.piper_provider import PiperTTSProvider
from app.tts.router import MultilingualTTSRouter
from app.vad.silero import SileroVADProvider


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str
    service: str
    version: str


class ReadyResponse(BaseModel):
    """Comprehensive readiness diagnostics response."""

    status: str
    sqlite: dict[str, Any]
    ollama: dict[str, Any]
    gpu: dict[str, Any]
    stt: dict[str, Any]
    tts: dict[str, Any]
    disk_free_gb: float


class ModelsResponse(BaseModel):
    """Response payload for locally available Ollama models."""

    models: list[ModelInfo]


def get_llm_provider(request: Request) -> LLMProvider:
    """FastAPI dependency returning active LLMProvider."""
    provider: LLMProvider = request.app.state.llm_provider
    return provider


def _probe_gpu() -> dict[str, Any]:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "available": True,
                "name": name.decode() if isinstance(name, bytes) else str(name),
                "used_gb": round(float(mem.used) / (1024**3), 3),
                "total_gb": round(float(mem.total) / (1024**3), 3),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "detail": str(exc)}


def create_app(
    settings: Settings | None = None,
    *,
    stt_provider: STTProvider | None = None,
    llm_provider: LLMProvider | None = None,
    tts_provider: TTSProvider | None = None,
    vad_factory: Any = None,
    mailer: Mailer | None = None,
    oauth_verifier: OAuthVerifierProtocol | None = None,
    auto_init_db: bool = True,
) -> FastAPI:
    """Create and configure the SpeakOn FastAPI application."""
    cfg = settings or get_settings()
    configure_logging()
    ensure_secure_data_dir(cfg.data_dir)

    engine = create_db_engine(cfg)
    if auto_init_db:
        init_db(engine)
        with Session(engine) as db:
            seed_roleplays(db)
            seed_mandarin_curriculum(db)

    active_stt: STTProvider = stt_provider or FasterWhisperSTTProvider(cfg)
    active_llm: LLMProvider = llm_provider or OllamaLLMProvider(cfg)
    active_tts: TTSProvider = tts_provider or MultilingualTTSRouter(
        cfg,
        kokoro=KokoroTTSProvider(cfg),
        piper=PiperTTSProvider(cfg),
    )
    active_vad_factory = vad_factory or (lambda: SileroVADProvider())
    active_mailer: Mailer = mailer or SMTPResendMailer(cfg)
    active_oauth: OAuthVerifierProtocol = oauth_verifier or OAuthVerifier(cfg)
    audio_store = LocalAudioStore(cfg.data_dir)
    orchestrator = VoiceTurnOrchestrator(
        settings=cfg,
        stt=active_stt,
        llm=active_llm,
        tts=active_tts,
        audio_store=audio_store,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            run_startup_hygiene(engine, cfg.data_dir)
        except Exception as exc:  # noqa: BLE001
            import structlog

            structlog.get_logger(__name__).warning("startup_storage_hygiene_failed", error=str(exc))
        yield
        if hasattr(active_llm, "aclose"):
            await active_llm.aclose()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.version,
        description="Local-first FastAPI orchestrator for SpeakOn.",
        lifespan=lifespan,
    )

    application.state.settings = cfg
    application.dependency_overrides[get_settings] = lambda: cfg
    application.state.engine = engine
    application.state.llm_provider = active_llm
    application.state.stt_provider = active_stt
    application.state.tts_provider = active_tts
    application.state.vad_factory = active_vad_factory
    application.state.mailer = active_mailer
    application.state.oauth_verifier = active_oauth
    application.state.orchestrator = orchestrator
    application.state.rate_limiter = SlidingWindowLimiter()
    application.state.limiter = limiter
    application.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

    @application.exception_handler(ProviderError)
    @application.exception_handler(httpx.HTTPError)
    @application.exception_handler(TimeoutError)
    async def _provider_unavailable_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "error_code": "provider_unavailable"},
        )

    # Starlette executes add_middleware in reverse registration order:
    # RequestIDMiddleware -> PrivateNetworkAccessMiddleware -> CORSMiddleware -> LANDeviceAuthMiddleware -> route.
    application.add_middleware(LANDeviceAuthMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_private_network=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-SpeakOn-Device"],
        expose_headers=[
            "X-SpeakOn-Voice",
            "X-SpeakOn-Provider",
            "X-SpeakOn-Fallback",
            "X-SpeakOn-Cache",
        ],
    )
    application.add_middleware(PrivateNetworkAccessMiddleware, allowed_origins=cfg.cors_origins)
    application.add_middleware(RequestIDMiddleware)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        """Return service liveness status."""
        return HealthResponse(status="ok", service="speakon-services", version=cfg.version)

    @application.get("/health/ready", response_model=ReadyResponse, tags=["system"])
    async def health_ready(request: Request) -> JSONResponse:
        """Report readiness for SQLite WAL, Ollama models, GPU VRAM, STT/TTS, and disk space."""
        db_ok, db_detail = check_db_integrity(request.app.state.engine)
        ollama_status: dict[str, Any] = {"available": False, "models": []}
        try:
            models = await request.app.state.llm_provider.list_models()
            ollama_status = {
                "available": any(m.available for m in models),
                "models": [m.model_dump() for m in models],
            }
        except Exception as exc:  # noqa: BLE001
            ollama_status = {"available": False, "detail": str(exc), "models": []}

        gpu_info = _probe_gpu()
        disk_usage = shutil.disk_usage(cfg.data_dir)
        disk_free_gb = round(disk_usage.free / (1024**3), 2)

        piper_ready = (cfg.data_dir / "bin" / "piper" / "piper").is_file()
        kokoro_ready = importlib.util.find_spec("kokoro") is not None and importlib.util.find_spec("torch") is not None
        pyav_ready = importlib.util.find_spec("av") is not None
        faster_whisper_ready = importlib.util.find_spec("faster_whisper") is not None
        payload = ReadyResponse(
            status="ready" if (db_ok and ollama_status["available"]) else ("degraded" if db_ok else "error"),
            sqlite={"ok": db_ok, "detail": db_detail},
            ollama=ollama_status,
            gpu=gpu_info,
            stt={
                "provider": type(request.app.state.stt_provider).__name__,
                "faster_whisper_ready": faster_whisper_ready,
            },
            tts={
                "provider": type(request.app.state.tts_provider).__name__,
                "piper_binary_ready": piper_ready,
                "kokoro_ready": kokoro_ready,
                "pyav_ready": pyav_ready,
                "ai_extra_installed": kokoro_ready and pyav_ready,
            },
            disk_free_gb=disk_free_gb,
        )
        status_code = 200 if db_ok else 503
        return JSONResponse(status_code=status_code, content=payload.model_dump())

    @application.get("/api/models", response_model=ModelsResponse, tags=["llm"])
    async def list_models(llm: LLMProvider = Depends(get_llm_provider)) -> ModelsResponse:
        """List locally available Ollama models without triggering pulls."""
        models = await llm.list_models()
        return ModelsResponse(models=models)

    application.include_router(auth_router)
    application.include_router(sessions_router)
    application.include_router(debrief_router)
    application.include_router(voices_router)
    application.include_router(analytics_router)
    application.include_router(drills_router)
    application.include_router(pairing_router)
    application.include_router(mandarin_router)
    application.include_router(storage_router)

    return application


app = create_app()
