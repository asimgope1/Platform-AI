"""OpenAI Realtime WebSocket adapter implementing RealtimeVoiceProvider.

Protocol-only adapter: contains NO tenant/domain retrieval logic.
Supports injecting a mock WebSocket connector for credential-free unit testing.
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


class OpenAIRealtimeAdapter(RealtimeVoiceProvider):
    """Persistent async WebSocket adapter for the OpenAI Realtime API."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        ws_connector: Optional[WsConnector] = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
        self._model = (model or os.getenv("OPENAI_REALTIME_MODEL", "gpt-4o-realtime-preview")).strip()
        self._ws_connector = ws_connector
        self._ws: Any = None
        self._seen_event_ids: Set[str] = set()
        self._closed = False

    async def connect(self, config: Dict[str, Any]) -> None:
        if not self._api_key and self._ws_connector is None:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIRealtimeAdapter")

        url = config.get("url") or f"wss://api.openai.com/v1/realtime?model={self._model}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "OpenAI-Beta": "realtime=v1",
        }
        if self._ws_connector is not None:
            self._ws = await self._ws_connector(url, headers)
        else:
            import websockets

            self._ws = await websockets.connect(url, additional_headers=headers)

        self._closed = False
        session_update = {
            "type": "session.update",
            "session": {
                "modalities": config.get("modalities", ["text", "audio"]),
                "instructions": config.get("instructions", ""),
                "voice": config.get("voice", "alloy"),
                "input_audio_format": config.get("input_audio_format", "pcm16"),
                "output_audio_format": config.get("output_audio_format", "pcm16"),
                "turn_detection": config.get("turn_detection", {"type": "server_vad"}),
                "tools": config.get("tools", []),
            },
        }
        await self._send_json(session_update)

    async def _send_json(self, payload: Dict[str, Any]) -> None:
        if self._ws is None or self._closed:
            raise RuntimeError("Realtime WebSocket is not connected")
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
        await self._send_json({"type": "response.create"})

    def _normalize_event(self, raw: Dict[str, Any]) -> Optional[RealtimeEvent]:
        event_id = raw.get("event_id")
        if event_id:
            if event_id in self._seen_event_ids:
                return None
            self._seen_event_ids.add(event_id)

        etype = raw.get("type", "")
        if etype == "input_audio_buffer.speech_started":
            return RealtimeEvent(event_type="speech_started", payload=raw)
        if etype == "response.audio.delta":
            delta_b64 = raw.get("delta", "")
            audio_bytes = base64.b64decode(delta_b64) if delta_b64 else b""
            return RealtimeEvent(event_type="audio_delta", payload={"audio": audio_bytes, "raw": raw})
        if etype == "conversation.item.input_audio_transcription.completed":
            return RealtimeEvent(event_type="transcript", payload={"text": raw.get("transcript", ""), "raw": raw})
        if etype == "response.function_call_arguments.done":
            return RealtimeEvent(
                event_type="tool_call",
                payload={
                    "call_id": raw.get("call_id", ""),
                    "name": raw.get("name", ""),
                    "arguments": raw.get("arguments", "{}"),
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
                logger.warning("[OpenAIRealtime] malformed JSON frame: %s", exc)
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
