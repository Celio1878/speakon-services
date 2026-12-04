"""RTX 3070 8 GB VRAM (delta < 6.5 GB) and < 3s end-to-end STT -> LLM -> TTS turn benchmark."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import pynvml

from app.core.config import Settings, get_settings
from app.llm.ollama import OllamaLLMProvider
from app.llm.prompts import build_tutor_messages
from app.stt.faster_whisper import FasterWhisperSTTProvider
from app.tts.cache import TTSDiskCache
from app.tts.kokoro_provider import KokoroTTSProvider
from app.tts.piper_provider import PiperTTSProvider
from app.tts.router import MultilingualTTSRouter
from app.vad.silero import SileroVADProvider

VRAM_DELTA_BUDGET_GB = 6.5
TURN_LATENCY_BUDGET_MS = 3000.0


@dataclass(slots=True)
class BenchmarkReport:
    """Measured stage timings and NVML VRAM delta."""

    model: str
    stt_ms: float
    llm_ms: float
    tts_first_chunk_ms: float
    tts_total_ms: float
    total_ms: float
    baseline_vram_gb: float
    peak_vram_gb: float
    vram_delta_gb: float
    vram_pass: bool
    latency_pass: bool
    transcript: str
    reply: str


def _sample_vram_loop(handle: object, stop_event: threading.Event, samples_gb: list[float]) -> None:
    while not stop_event.is_set():
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        samples_gb.append(float(info.used) / (1024**3))
        time.sleep(0.1)


async def _unload_speakon_models(cfg: Settings) -> None:
    """Unload any currently resident Ollama models (via /api/ps) so baseline VRAM is clean."""
    async with httpx.AsyncClient(base_url=cfg.ollama_url.rstrip("/"), timeout=15.0, trust_env=False) as client:
        try:
            ps_resp = await client.get("/api/ps")
            ps_resp.raise_for_status()
            loaded = [m.get("name") for m in ps_resp.json().get("models", []) if isinstance(m, dict)]
        except httpx.HTTPError:
            loaded = []
        for tag in loaded:
            if not isinstance(tag, str) or not tag:
                continue
            try:
                await client.post("/api/generate", json={"model": tag, "keep_alive": 0})
            except httpx.HTTPError:
                continue
    if loaded:
        await asyncio.sleep(1.5)


async def run_benchmark(settings: Settings | None = None) -> BenchmarkReport:
    """Warm up local models and measure warm end-to-end turn latency & SpeakOn VRAM delta."""
    cfg = settings or get_settings()
    await _unload_speakon_models(cfg)

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    baseline_gb = float(pynvml.nvmlDeviceGetMemoryInfo(handle).used) / (1024**3)

    vram_samples: list[float] = [baseline_gb]
    stop_event = threading.Event()
    sampler = threading.Thread(target=_sample_vram_loop, args=(handle, stop_event, vram_samples), daemon=True)
    sampler.start()

    stt = FasterWhisperSTTProvider(cfg)
    llm = OllamaLLMProvider(cfg)
    kokoro = KokoroTTSProvider(cfg)
    piper = PiperTTSProvider(cfg)
    tmp_cache_dir = tempfile.TemporaryDirectory(prefix="speakon-bench-")
    tts = MultilingualTTSRouter(cfg, kokoro=kokoro, piper=piper, cache=TTSDiskCache(Path(tmp_cache_dir.name)))
    vad = SileroVADProvider()

    try:
        # Warm up STT kernels, Kokoro, Silero VAD, and LLM residency (120s cold HDD load).
        await asyncio.to_thread(stt.preload, "small")
        await asyncio.to_thread(kokoro.preload, "en")
        await asyncio.to_thread(vad.preload)

        prompt_chunk = await kokoro.synthesize(
            "Hi! Could you help me order a coffee in English?",
            language="en",
            voice="af_heart",
        )
        await stt.transcribe(prompt_chunk.wav_bytes, language_hint="en", model_size="small")
        warm_msgs = build_tutor_messages("Hello", target_language="en", native_language="en", cefr_level="A2")
        await llm.chat(warm_msgs, model=cfg.llm_fast_model, target_language="en", think=False)

        # Measure live end-to-end turn with unique timestamp text so TTS disk cache is bypassed.
        t0 = time.perf_counter()
        transcript = await stt.transcribe(prompt_chunk.wav_bytes, language_hint="en", model_size="small")
        t_stt = time.perf_counter()

        msgs = build_tutor_messages(
            transcript.text,
            target_language="en",
            native_language="pt-BR",
            cefr_level="A2",
            topic="coffee shop",
        )
        reply = await llm.chat(msgs, model=cfg.llm_fast_model, target_language="en", think=False)
        t_llm = time.perf_counter()

        first_chunk_ms: float | None = None
        async for _chunk in tts.synthesize_stream(reply.reply, language="en"):
            if first_chunk_ms is None:
                first_chunk_ms = (time.perf_counter() - t_llm) * 1000.0
        t_end = time.perf_counter()

        stt_ms = (t_stt - t0) * 1000.0
        llm_ms = (t_llm - t_stt) * 1000.0
        tts_total_ms = (t_end - t_llm) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        peak_gb = max(vram_samples)
        delta_gb = max(0.0, peak_gb - baseline_gb)

        return BenchmarkReport(
            model=cfg.llm_fast_model,
            stt_ms=round(stt_ms, 1),
            llm_ms=round(llm_ms, 1),
            tts_first_chunk_ms=round(first_chunk_ms or tts_total_ms, 1),
            tts_total_ms=round(tts_total_ms, 1),
            total_ms=round(total_ms, 1),
            baseline_vram_gb=round(baseline_gb, 3),
            peak_vram_gb=round(peak_gb, 3),
            vram_delta_gb=round(delta_gb, 3),
            vram_pass=delta_gb < VRAM_DELTA_BUDGET_GB,
            latency_pass=total_ms < TURN_LATENCY_BUDGET_MS,
            transcript=transcript.text,
            reply=reply.reply,
        )
    finally:
        stop_event.set()
        sampler.join(timeout=1.0)
        tmp_cache_dir.cleanup()
        await llm.aclose()
        pynvml.nvmlShutdown()


def main() -> int:
    """Run benchmark and exit 0 only when both VRAM delta and latency budgets pass."""
    report = asyncio.run(run_benchmark())
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    return 0 if (report.vram_pass and report.latency_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
