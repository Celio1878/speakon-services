"""Application settings loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for SpeakOn Services."""

    model_config = SettingsConfigDict(
        env_prefix="SPEAKON_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SpeakOn Services"
    version: str = "0.1.0"
    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = Path("./data")
    database_url: str | None = None
    secret_key: str = ""

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "https://aldeon.app",
            "https://speakon.aldeon.app",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    ollama_url: str = "http://127.0.0.1:11434"
    llm_fast_model: str = "llama3.1:latest"
    llm_deep_model: str = "qwen3.5:9b"
    llm_alt_model: str = "qwen3.5-fast:9b"
    llm_timeout_sec: float = 120.0
    hf_home: Path = Path("./hf_cache")

    smtp_host: str = "127.0.0.1"
    smtp_port: int = 1025
    mail_from: str = "noreply@example.invalid"

    apple_client_id: str | None = None
    google_client_ids: list[str] = Field(default_factory=list)
    resend_api_key: str | None = None
    max_audio_bytes: int = 10 * 1024 * 1024
    max_audio_seconds: float = 60.0
    max_text_chars: int = 2000
    rate_limit_enabled: bool = True

    @property
    def effective_database_url(self) -> str:
        """Return configured DATABASE_URL or default local SQLite path inside data_dir."""
        if self.database_url:
            return self.database_url
        db_path = (self.data_dir / "speakon.db").resolve()
        return f"sqlite:///{db_path}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
