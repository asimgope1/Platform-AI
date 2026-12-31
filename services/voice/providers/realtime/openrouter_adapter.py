"""OpenRouter Realtime (Alpha) WebSocket adapter using the GA event schema.

Connects to `wss://openrouter.ai/api/alpha/realtime?model=<model>` using the
existing server-side `OPENROUTER_API_KEY`. No `OPENAI_API_KEY` required.
Supports injecting a mock WebSocket connector for credential-free tests.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Set

from services.voice.realtime.base import RealtimeEvent, RealtimeVoiceProvider

logger = logging.getLogger(__name__)

WsConnector = Callable[[str, Dict[str, str]], Awaitable[Any]]


class OpenRouterRealtimeAdapter(RealtimeVoiceProvider):
    """Protocol-only adapter for OpenRouter Realtime GA (`openai/gpt-realtime-2.1`, etc.)."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        ws_connector: Optional[WsConnector] = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")).strip()
        self._model = (model or os.getenv("OPENROUTER_REALTIME_MODEL", "google/gemini-live-1")).strip()
        self._ws_connector = ws_connector
        self._ws: Any = None
        self._seen_event_ids: Set[str] = set()
        self._closed = False
        self.session_id: Optional[str] = None
        self.cost_dollars: float = 0.0

    async def connect(self, config: Dict[str, Any]) -> None:
        if not self._api_key and self._ws_connector is None:
            raise RuntimeError("OPENROUTER_API_KEY is required for OpenRouterRealtimeAdapter")

        url = config.get("url") or f"wss://openrouter.ai/api/alpha/realtime?model={self._model}"
        headers = {"Authorization": f"Bearer {self._api_key}"}

        if self._ws_connector is not None:
            self._ws = await self._ws_connector(url, headers)
        else:
            import websockets

            self._ws = await websockets.connect(
                url,
                additional_headers=headers,
                compression=None,
                ping_interval=15,
                ping_timeout=30,
                open_timeout=20,
            )

        self._closed = False
        input_rate = int(config.get("input_rate", 24000))
        output_rate = int(config.get("output_rate", 24000))
        audio_output: Dict[str, Any] = {
            "format": {"type": "audio/pcm", "rate": output_rate},
        }
        voice = config.get("voice") or ("marin" if self._model.startswith("openai/") else None)
        if voice:
            audio_output["voice"] = voice

        session_payload: Dict[str, Any] = {
            "type": "realtime",
            "instructions": config.get("instructions", "Be concise."),
            "output_modalities": config.get("output_modalities", ["audio"]),
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": input_rate},
                    "turn_detection": config.get("turn_detection", {"type": "server_vad"}),
                },
                "output": audio_output,
            },
        }
        tools = config.get("tools")
        if tools:
            session_payload["tools"] = tools
            session_payload["tool_choice"] = config.get("tool_choice", "auto")

        await self._send_json({"type": "session.update", "session": session_payload})

    async def _send_json(self, payload: Dict[str, Any]) -> None:
        if self._ws is None or self._closed:
            raise RuntimeError("OpenRouter Realtime WebSocket is not connected")
        await self._ws.send(json.dumps(payload))

    async def send_audio(self, audio: bytes) -> None:
        if not audio:
            return
        await self._send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio).decode("ascii"),
            }
        )

    async def commit_audio(self) -> None:
        await self._send_json({"type": "input_audio_buffer.commit"})

    async def cancel_response(self, response_id: Optional[int] = None) -> None:
        if self._model.startswith("google/gemini-live"):
            # Gemini Live handles interruptions automatically and rejects response.cancel
            return
        await self._send_json({"type": "response.cancel"})

    async def send_context(self, context: Dict[str, Any]) -> None:
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "system",
                    "content": [{"type": "input_text", "text": json.dumps(context, ensure_ascii=False)}],
                },
            }
        )

    async def send_tool_result(self, call_id: str, result: Dict[str, Any]) -> None:
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(result, ensure_ascii=False),
                },
            }
        )
        # Gemini Live / Duplex continue automatically; GPT-Realtime expects response.create.
        if not self._model.startswith("google/gemini-live"):
            await self._send_json({"type": "response.create"})

    def _normalize_event(self, raw: Dict[str, Any]) -> Optional[RealtimeEvent]:
        event_id = raw.get("event_id")
        if event_id:
            if event_id in self._seen_event_ids:
                return None
            self._seen_event_ids.add(event_id)

        etype = raw.get("type", "")
        if etype == "openrouter.session.started":
            self.session_id = raw.get("session_id")
            return RealtimeEvent(event_type="session_started", payload=raw)
        if etype == "openrouter.session.cost":
            self.cost_dollars = float(raw.get("cost_dollars", self.cost_dollars))
            return RealtimeEvent(event_type="session_cost", payload=raw)
        if etype == "openrouter.keepalive":
            return None
        if etype == "input_audio_buffer.speech_started":
            return RealtimeEvent(event_type="speech_started", payload=raw)
        if etype in ("response.output_audio.delta", "response.audio.delta"):
            delta_b64 = raw.get("delta", "")
            audio_bytes = base64.b64decode(delta_b64) if delta_b64 else b""
            return RealtimeEvent(event_type="audio_delta", payload={"audio": audio_bytes, "raw": raw})
        if etype == "conversation.item.input_audio_transcription.completed":
            text = str(raw.get("transcript", "") or "").strip()
            if text:
                logger.info("[RealtimeTranscript] CALLER: %s", text)
            return RealtimeEvent(event_type="transcript", payload={"text": text, "raw": raw})
        if etype in ("response.output_audio_transcript.done", "response.audio_transcript.done"):
            text = str(raw.get("transcript", "") or "").strip()
            if text:
                logger.info("[RealtimeTranscript] AI: %s", text)
            return RealtimeEvent(event_type="ai_transcript", payload={"text": text, "raw": raw})
        if etype == "response.function_call_arguments.done":
            name = raw.get("name", "")
            arguments = raw.get("arguments", "{}")
            logger.info("[RealtimeTranscript] TOOL %s args=%s", name, arguments)
            return RealtimeEvent(
                event_type="tool_call",
                payload={
                    "call_id": raw.get("call_id", ""),
                    "name": name,
                    "arguments": arguments,
                },
            )
        if etype == "response.done":
            return RealtimeEvent(event_type="response_done", payload=raw)
        if etype == "error":
            return RealtimeEvent(event_type="error", payload=raw)
        return RealtimeEvent(event_type=etype or "unknown", payload=raw)

    async def receive_events(self) -> AsyncIterator[RealtimeEvent]:
        if self._ws is None:
            return
        async for message in self._ws:
            if self._closed:
                break
            try:
                raw = json.loads(message)
            except Exception as exc:
                logger.warning("[OpenRouterRealtime] malformed JSON frame: %s", exc)
                continue
            event = self._normalize_event(raw)
            if event is not None:
                yield event

    async def close(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
