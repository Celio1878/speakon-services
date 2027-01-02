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

# 1. Install AI + dev toolchain and run environment diagnostics
# (Always pass --no-sync to uv run so [ai] is not stripped from .venv)
uv sync --extra ai --extra dev
uv run --no-sync speakon doctor

# 2. (Optional) Start Mailpit + API container with GPU passthrough
docker compose up -d mailpit

# 3. Run API locally (loopback 127.0.0.1:8000)
uv run --no-sync speakon serve
```

## Key Endpoints (`60` paths / `63` ops, Alembic `0001`–`0006_audio_retention_days`)
- **Voice Catalog & Preview:** `GET /api/voices`, `POST /api/voices/preview` (0 extra VRAM multi-voice Kokoro switching, `v2|{provider}` cache keys, Piper fallback anti-poisoning, `X-SpeakOn-{Voice,Provider,Fallback,Cache}` diagnostic headers)
- **Adaptive Reply & Story Mode:** `reply_length` (`short`=450 / `natural`=800 / `detailed`=1150 / `story`=1400 output tokens, 8192-token `num_ctx` window, 14-turn memory, multilingual story/detailed intent detection, Jaccard `>= 0.72` repetition guard)
- **Storage Hygiene Manager:** `GET /api/storage/summary`, `POST /api/storage/{clear-tts-cache,prune-audio,sweep-orphans,delete-old-sessions}` (`150 MB` LRU / `30d` TTL `v2-` TTS cache, `audio_retention_days`, startup sweep, `speakon storage` CLI)
- **Coaching Assists:** `POST /api/sessions/{session_id}/assist` (`hint` | `simplify`, non-persisting)
- **Coaching Insights:** `GET /api/analytics/insights` (5-axis skill rubric, deltas, 12-week heatmap, session leaderboard, grammar weaknesses, flagged words, GPU latency telemetry)
- **Drill Bank & Mastery:** `GET /api/analytics/drills`, `PUT /api/analytics/drills/status` (`focus` | `practicing` | `mastered` persisted in SQLite `drill_items`)
- **Post-Session Debrief:** `GET /api/sessions/{session_id}/debrief` (instant SQLite scorecard vs baseline), `POST /api/sessions/{session_id}/debrief/coach` (optional AI Coach 3 takeaways)
- **Voice Turns:** `POST /api/sessions/{session_id}/turn` & `WS /ws/sessions/{session_id}/voice` (echo-safe playback gate, adaptive VAD patience `quick`/`natural`/`patient`, `config`/`playback`/`vad.state`/`echo.ignored` events)

## Development & Verification

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy app
uv run --no-sync pytest -m "not gpu"
uv run --no-sync python scripts/export_openapi.py --check
```

See [SECURITY.md](SECURITY.md) for security controls and [CONTRIBUTING.md](CONTRIBUTING.md) for commit/branch conventions.
