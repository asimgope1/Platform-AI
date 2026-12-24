"""Sarvam AI Bulbul v3 TTS adapter (isolated, feature-flagged).

Disabled by default (`SARVAM_TTS_ENABLED=false`).
Outputs native 8 kHz mono PCM WAV — zero resampling required for Asterisk AudioSocket.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import time
import wave
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)

_LANG_MAP = {
    "en": "en-IN",
    "en-in": "en-IN",
    "hi": "hi-IN",
    "hi-in": "hi-IN",
    "or": "od-IN",
    "od": "od-IN",
    "od-in": "od-IN",
    "or-in": "od-IN",
}


def is_sarvam_tts_enabled() -> bool:
    return os.getenv("SARVAM_TTS_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def _map_lang(language: Optional[str]) -> str:
    if not language:
        return "hi-IN"
    return _LANG_MAP.get(language.strip().lower(), "hi-IN")


def wav_bytes_to_pcm16(wav_bytes: bytes) -> bytes:
    """Extract raw signed PCM16 frames from a WAV buffer."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        return w.readframes(w.getnframes())


class SarvamTTSAdapter:
    """Pooled async client for Sarvam `POST /text-to-speech` (`bulbul:v3`, 8 kHz)."""

    ENDPOINT = "https://api.sarvam.ai/text-to-speech"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "bulbul:v3",
        speaker: Optional[str] = None,
        sample_rate: int = 8000,
        timeout_s: float = 15.0,
    ) -> None:
        self.api_key = api_key or os.getenv("SARVAM_API_KEY", "")
        self.model = model
        self.speaker = speaker or os.getenv("SARVAM_TTS_SPEAKER", "priya")
        self.sample_rate = sample_rate
        self.timeout_s = timeout_s
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.timeout_s,
                limits=httpx.Limits(max_connections=50, max_keepalive_connections=25),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "hi",
        speaker: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synthesize text into native 8 kHz mono WAV & raw PCM16 bytes."""
        if not self.api_key:
            raise RuntimeError("SARVAM_API_KEY is not configured")
        lang_code = _map_lang(language)
        payload: Dict[str, Any] = {
            "text": text,
            "target_language_code": lang_code,
            "model": self.model,
            "speech_sample_rate": self.sample_rate,
        }
        chosen_speaker = speaker or self.speaker
        if chosen_speaker:
            payload["speaker"] = chosen_speaker

        client = self._get_client()
        t0 = time.perf_counter()
        resp = await client.post(
            self.ENDPOINT,
            headers={
                "api-subscription-key": self.api_key,
                "Content-Type": "application/json",
            },
            json=payload,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp.raise_for_status()
        audios = resp.json().get("audios") or []
        if not audios:
            raise RuntimeError("Sarvam TTS returned empty audios list")
        wav_bytes = base64.b64decode(audios[0])
        pcm16 = wav_bytes_to_pcm16(wav_bytes)
        return {
            "wav_bytes": wav_bytes,
            "pcm16": pcm16,
            "sample_rate": self.sample_rate,
            "channels": 1,
            "language": lang_code,
            "model": self.model,
            "provider": "sarvam_tts",
            "latency_ms": latency_ms,
        }
