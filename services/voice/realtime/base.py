"""Provider-independent contract for Hybrid Realtime voice adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Optional


@dataclass
class RealtimeEvent:
    """Normalized event emitted by a realtime voice provider."""

    event_type: str  # e.g. speech_started, transcript, audio_delta, tool_call, response_done, error
    response_id: Optional[int] = None
    payload: Dict[str, Any] = field(default_factory=dict)


class RealtimeVoiceProvider(ABC):
    """Abstract contract for OpenAI / Gemini / future realtime voice adapters."""

    @abstractmethod
    async def connect(self, config: Dict[str, Any]) -> None: ...

    @abstractmethod
    async def send_audio(self, audio: bytes) -> None: ...

    @abstractmethod
    async def commit_audio(self) -> None: ...

    @abstractmethod
    async def cancel_response(self, response_id: Optional[int] = None) -> None: ...

    @abstractmethod
    async def send_context(self, context: Dict[str, Any]) -> None: ...

    @abstractmethod
    async def send_tool_result(self, call_id: str, result: Dict[str, Any]) -> None: ...

    @abstractmethod
    def receive_events(self) -> AsyncIterator[RealtimeEvent]: ...

    @abstractmethod
    async def close(self) -> None: ...
