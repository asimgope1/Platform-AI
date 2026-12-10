"""
PBXWebSocketAdapter
===================
A thin shim that makes a `websockets` client connection look like a FastAPI
WebSocket to IVRCallSession — exposing the same `send_text` / `send_bytes`
interface without requiring any FastAPI dependency in the connector layer.
"""
from __future__ import annotations

import asyncio
import logging
import uuid as uuid_lib

logger = logging.getLogger(__name__)


class PBXWebSocketAdapter:
    """
    Wraps a `websockets.WebSocketClientProtocol` (client socket to Asterisk)
    so that IVRCallSession can call `ws.send_text(...)` and `ws.send_bytes(...)`
    on it identically to a FastAPI WebSocket.
    """

    def __init__(self, ws):
        self._ws = ws
        self._send_lock = asyncio.Lock()
        self._uuid_bytes: bytes | None = None

    def set_call_uuid(self, call_uuid: str | None) -> None:
        if not call_uuid:
            self._uuid_bytes = None
            return
        try:
            self._uuid_bytes = uuid_lib.UUID(str(call_uuid)).bytes
        except Exception:
            self._uuid_bytes = None

    async def send_text(self, data: str) -> None:
        async with self._send_lock:
            await self._ws.send(data)

    async def send_bytes(self, data: bytes) -> None:
        payload = data
        if self._uuid_bytes is not None and not data.startswith(b"PBX\x01"):
            payload = b"PBX\x01" + self._uuid_bytes + data
        async with self._send_lock:
            await self._ws.send(payload)

    async def close(self) -> None:
        try:
            await self._ws.close()
        except Exception:
            pass

