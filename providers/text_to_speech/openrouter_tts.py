"""Isolated OpenRouter Cloud Text-to-Speech (TTS) Adapter for Vachan IVR.

Endpoint: POST https://openrouter.ai/api/v1/audio/speech
Feature-flagged OFF by default (`OPENROUTER_TTS_ENABLED=false`).
Preserves existing Edge-TTS (hi-IN-SwaraNeural / en-IN-NeerjaNeural) and native Odia TTS.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import httpx

DEFAULT_TTS_URL = "https://openrouter.ai/api/v1/audio/speech"


def is_openrouter_tts_enabled() -> bool:
    return os.getenv("OPENROUTER_TTS_ENABLED", "false").lower() in ("1", "true", "yes")


@dataclass
class TTSResult:
    audio_bytes: bytes
    content_type: str
    model: str
    voice: str
    latency_ms: float
    request_id: Optional[str] = None
    error: Optional[str] = None


class OpenRouterTTSAdapter:
    """Async pooled client for OpenRouter /audio/speech."""

    def __init__(
        self,
        model: Optional[str] = None,
        voice: Optional[str] = None,
        api_key_env: str = "OPENROUTER_API_KEY",
        endpoint: str = DEFAULT_TTS_URL,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.model = model or os.getenv("OPENROUTER_TTS_MODEL", "")
        self.voice = voice or os.getenv("OPENROUTER_TTS_VOICE", "")
        self.api_key_env = api_key_env
        self.endpoint = endpoint
        self.timeout = float(timeout_seconds)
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
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    async def synthesize(
        self,
        text: str,
        response_format: str = "pcm",
        voice: Optional[str] = None,
    ) -> TTSResult:
        if not (text or "").strip():
            return TTSResult(audio_bytes=b"", content_type="", model=self.model, voice=voice or self.voice, latency_ms=0.0)
        v = voice or self.voice
        payload = {"model": self.model, "input": text.strip(), "response_format": response_format}
        if v:
            payload["voice"] = v
        t0 = time.perf_counter()
        try:
            client = self._get_client()
            resp = await client.post(self.endpoint, headers=self._headers(), json=payload)
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            req_id = resp.headers.get("x-request-id") or resp.headers.get("openrouter-request-id")
            if resp.status_code >= 400:
                return TTSResult(
                    audio_bytes=b"",
                    content_type="",
                    model=self.model,
                    voice=v,
                    latency_ms=lat,
                    request_id=req_id,
                    error=f"HTTP {resp.status_code}: {resp.text[:160]}",
                )
            return TTSResult(
                audio_bytes=resp.content,
                content_type=resp.headers.get("content-type", ""),
                model=self.model,
                voice=v,
                latency_ms=lat,
                request_id=req_id,
            )
        except Exception as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            return TTSResult(
                audio_bytes=b"",
                content_type="",
                model=self.model,
                voice=v,
                latency_ms=lat,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
