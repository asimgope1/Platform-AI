"""Isolated OpenRouter Cloud Speech-to-Text (STT) Adapter for Vachan IVR.

Endpoint: POST https://openrouter.ai/api/v1/audio/transcriptions
Feature-flagged OFF by default (`OPENROUTER_STT_ENABLED=false`).
Preserves existing local IndicConformer ONNX (hi/or) and Whisper (en) adapters.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx

DEFAULT_STT_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
DEFAULT_STT_MODEL = "openai/whisper-large-v3-turbo"
DOMAIN_PROMPT = (
    "Jana Seva Odisha helpline: Subhadra Yojana, PAN card, Aadhaar card, "
    "bonafide certificate, caste certificate, income certificate, residence certificate, "
    "Voter ID EPIC, eDistrict Odisha."
)


def is_openrouter_stt_enabled() -> bool:
    return os.getenv("OPENROUTER_STT_ENABLED", "false").lower() in ("1", "true", "yes")


@dataclass
class STTResult:
    text: str
    language: Optional[str]
    model: str
    latency_ms: float
    provider: str = "openrouter_stt"
    request_id: Optional[str] = None
    error: Optional[str] = None


class OpenRouterSTTAdapter:
    """Async pooled client for OpenRouter /audio/transcriptions."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key_env: str = "OPENROUTER_API_KEY",
        endpoint: str = DEFAULT_STT_URL,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        self.model = model or os.getenv("OPENROUTER_STT_MODEL", DEFAULT_STT_MODEL)
        self.api_key_env = api_key_env
        self.endpoint = endpoint
        self.timeout = float(timeout_seconds or os.getenv("OPENROUTER_STT_TIMEOUT", "15.0"))
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(max_connections=50, max_keepalive_connections=25, keepalive_expiry=60.0)
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=min(3.0, self.timeout)),
                limits=limits,
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        key = os.getenv(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(f"Missing required environment variable: {self.api_key_env}")
        return {"Authorization": f"Bearer {key}"}

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "call_audio.wav",
        language: Optional[str] = None,
        prompt: Optional[str] = DOMAIN_PROMPT,
    ) -> STTResult:
        """Transcribe WAV audio bytes via OpenRouter without logging audio or API keys."""
        if not audio_bytes:
            return STTResult(text="", language=language, model=self.model, latency_ms=0.0)

        data: dict[str, Any] = {"model": self.model}
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt

        files = {"file": (filename, audio_bytes, "audio/wav")}
        t0 = time.perf_counter()
        try:
            client = self._get_client()
            resp = await client.post(self.endpoint, headers=self._headers(), data=data, files=files)
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            req_id = resp.headers.get("x-request-id") or resp.headers.get("openrouter-request-id")
            if resp.status_code >= 400:
                return STTResult(
                    text="",
                    language=language,
                    model=self.model,
                    latency_ms=lat,
                    request_id=req_id,
                    error=f"HTTP {resp.status_code}: {resp.text[:160]}",
                )
            body = resp.json()
            return STTResult(
                text=str(body.get("text") or "").strip(),
                language=body.get("language") or language,
                model=self.model,
                latency_ms=lat,
                request_id=req_id,
            )
        except Exception as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            return STTResult(
                text="",
                language=language,
                model=self.model,
                latency_ms=lat,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
