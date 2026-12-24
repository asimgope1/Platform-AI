"""Sarvam AI Saaras v3 STT adapter (isolated, feature-flagged).

Disabled by default (`SARVAM_STT_ENABLED=false`).
Supports English (`en-IN`), Hindi (`hi-IN`), and Odia (`od-IN`).
"""
from __future__ import annotations

import logging
import os
import time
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


def is_sarvam_stt_enabled() -> bool:
    return os.getenv("SARVAM_STT_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def _map_lang(language: Optional[str]) -> str:
    if not language:
        return "hi-IN"
    return _LANG_MAP.get(language.strip().lower(), "hi-IN")


class SarvamSTTAdapter:
    """Pooled async client for Sarvam `POST /speech-to-text` (`saaras:v3`)."""

    ENDPOINT = "https://api.sarvam.ai/speech-to-text"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "saaras:v3",
        timeout_s: float = 10.0,
    ) -> None:
        self.api_key = api_key or os.getenv("SARVAM_API_KEY", "")
        self.model = model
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

    async def transcribe_wav_bytes(
        self,
        wav_bytes: bytes,
        *,
        language: str = "hi",
        filename: str = "audio.wav",
    ) -> Dict[str, Any]:
        """Transcribe WAV audio bytes using Sarvam Saaras v3."""
        if not self.api_key:
            raise RuntimeError("SARVAM_API_KEY is not configured")
        lang_code = _map_lang(language)
        client = self._get_client()
        t0 = time.perf_counter()
        resp = await client.post(
            self.ENDPOINT,
            headers={"api-subscription-key": self.api_key},
            data={"language_code": lang_code, "model": self.model},
            files={"file": (filename, wav_bytes, "audio/wav")},
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp.raise_for_status()
        data = resp.json()
        short_lang = "or" if lang_code.startswith("od") else lang_code.split("-")[0].lower()
        return {
            "text": (data.get("transcript") or "").strip(),
            "language": short_lang,
            "language_code": lang_code,
            "model": self.model,
            "provider": "sarvam_stt",
            "latency_ms": latency_ms,
        }
