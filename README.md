# SpeakOn Services

100% free, open-source, local-first FastAPI orchestrator for **SpeakOn** — Voice AI Language Tutor (`STT -> LLM -> TTS`) and Mandarin Studio.

## Reference Open-Source Models
- **Speech-to-Text:** `faster-whisper` (`Systran/faster-whisper-small`, `Systran/faster-whisper-medium`, MIT)
- **Voice Activity Detection:** `Silero VAD` (MIT)
- **Local LLMs:** Host `Ollama` (`qwen3.5-fast:9b`, `qwen3.5:9b`, `llama3.1:latest`)
- **Text-to-Speech:** `hexgrad/Kokoro-82M` (Apache-2.0) + archived MIT `piper` standalone binary (`2023.11.14-2`) + `rhasspy/piper-voices` (MIT)

## Quickstart ($0 Replicable Local Setup)

```bash
cp .env.example .env
# Generate a local secret key in .env (SPEAKON_SECRET_KEY)

# 1. Install base + dev toolchain and run environment diagnostics
uv sync --extra dev
uv run speakon doctor

# 2. (Optional) Start Mailpit + API container with GPU passthrough
docker compose up -d mailpit

# 3. Run API locally (loopback 127.0.0.1:8000)
uv run speakon serve
```

## Development & Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy app
uv run pytest -m "not gpu"
uv run python scripts/export_openapi.py --check
```

See [SECURITY.md](SECURITY.md) for security controls and [CONTRIBUTING.md](CONTRIBUTING.md) for commit/branch conventions.
