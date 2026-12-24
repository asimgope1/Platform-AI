"""Isolated OpenRouter Realtime (Alpha) WebSocket Provider for Vachan IVR.

Feature-flagged OFF by default (`ENABLE_OPENROUTER_REALTIME=false`).
Does NOT modify or replace the existing Asterisk -> STT -> ParallelVoiceOrchestrator -> OpenRouter SSE -> TTS path.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

try:
    import audioop
except ImportError:
    audioop = None  # type: ignore

DEFAULT_REALTIME_URL = "wss://openrouter.ai/api/alpha/realtime"
DEFAULT_REALTIME_MODEL = "google/gemini-live-duplex-1"

ASTERISK_RATE = 8000
REALTIME_OUT_RATE = 24000


def is_realtime_enabled() -> bool:
    return os.getenv("ENABLE_OPENROUTER_REALTIME", "false").lower() in ("1", "true", "yes")


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Properly resample 16-bit signed mono PCM between sample rates (Python 3.13+ safe)."""
    if not pcm or src_rate == dst_rate:
        return pcm
    if audioop is not None:
        converted, _ = audioop.ratecv(pcm, 2, 1, src_rate, dst_rate, None)
        return converted
    import array
    src = array.array("h")
    src.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if not src:
        return b""
    out_len = max(1, int(round(len(src) * dst_rate / src_rate)))
    dst = array.array("h", [0] * out_len)
    ratio = (len(src) - 1) / max(1, out_len - 1)
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        s0 = src[idx]
        s1 = src[idx + 1] if idx + 1 < len(src) else s0
        val = int(round(s0 + (s1 - s0) * frac))
        dst[i] = max(-32768, min(32767, val))
    return dst.tobytes()


@dataclass
class RealtimeEvent:
    event_type: str
    pcm_8k: Optional[bytes] = None
    transcript: Optional[str] = None
    status: Optional[str] = None
    error: Optional[str] = None
    raw: Optional[dict[str, Any]] = None


class OpenRouterRealtimeProvider:
    """Server-side WebSocket client for OpenRouter Realtime (Alpha)."""

    def __init__(
        self,
        model: str = DEFAULT_REALTIME_MODEL,
        api_key_env: str = "OPENROUTER_API_KEY",
        ws_url: str = DEFAULT_REALTIME_URL,
        input_rate: int = ASTERISK_RATE,
        output_rate: int = REALTIME_OUT_RATE,
    ) -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.ws_url = ws_url
        self.input_rate = input_rate
        self.output_rate = output_rate
        self._ws: Any = None
        self._closed = False
        # Gemini Live Duplex manages turn-taking & interrupts automatically
        self.supports_manual_cancel = model not in (
            "google/gemini-live-duplex-1",
            "google/gemini-live-1",
            "google/gemini-3.8-live",
        )

    def _endpoint(self) -> str:
        return f"{self.ws_url}?model={self.model}"

    def _headers(self) -> dict[str, str]:
        key = os.getenv(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(f"Missing required environment variable: {self.api_key_env}")
        return {"Authorization": f"Bearer {key}"}

    async def connect(
        self,
        instructions: str,
        tools: Optional[list[dict[str, Any]]] = None,
        voice: Optional[str] = None,
    ) -> None:
        import websockets

        self._ws = await websockets.connect(
            self._endpoint(),
            additional_headers=self._headers(),
            open_timeout=15,
            close_timeout=5,
        )
        session_cfg: dict[str, Any] = {
            "type": "realtime",
            "instructions": instructions,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self.input_rate},
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": self.output_rate},
                },
            },
        }
        if voice:
            session_cfg["audio"]["output"]["voice"] = voice
        if tools:
            session_cfg["tools"] = tools
            session_cfg["tool_choice"] = "auto"

        await self._ws.send(json.dumps({"type": "session.update", "session": session_cfg}))

    async def send_audio_8k(self, pcm_8k: bytes) -> None:
        if self._ws is None or self._closed or not pcm_8k:
            return
        payload_pcm = resample_pcm16(pcm_8k, ASTERISK_RATE, self.input_rate)
        b64 = base64.b64encode(payload_pcm).decode("ascii")
        await self._ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": b64}))

    async def cancel_response(self) -> None:
        if self._ws is None or self._closed or not self.supports_manual_cancel:
            return
        await self._ws.send(json.dumps({"type": "response.cancel"}))

    async def events(self) -> AsyncIterator[RealtimeEvent]:
        if self._ws is None:
            return
        async for raw_msg in self._ws:
            if self._closed:
                break
            try:
                ev = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue
            etype = str(ev.get("type") or "")
            if etype == "openrouter.keepalive":
                continue
            if etype == "response.output_audio.delta" and ev.get("delta"):
                pcm_out = base64.b64decode(ev["delta"])
                pcm_8k = resample_pcm16(pcm_out, self.output_rate, ASTERISK_RATE)
                yield RealtimeEvent(event_type=etype, pcm_8k=pcm_8k, raw=ev)
            elif etype in (
                "conversation.item.input_audio_transcription.completed",
                "response.output_audio_transcript.done",
            ):
                yield RealtimeEvent(event_type=etype, transcript=ev.get("transcript"), raw=ev)
            elif etype == "response.done":
                status = ((ev.get("response") or {}).get("status"))
                yield RealtimeEvent(event_type=etype, status=status, raw=ev)
            elif etype == "error":
                yield RealtimeEvent(event_type=etype, error=str(ev.get("error")), raw=ev)
            else:
                yield RealtimeEvent(event_type=etype, raw=ev)

    async def close(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
