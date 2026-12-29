"""Feature-flagged AudioSocket/WebSocket handler for the dedicated realtime test extension.

Existing Jana Seva production extensions are NEVER routed through this module.
All flags default to false via `services.voice.orchestration.engine_router`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from services.voice.orchestration.engine_router import select_voice_engine
from services.voice.orchestration.knowledge_gateway import KnowledgeGateway
from services.voice.providers.realtime.openrouter_adapter import OpenRouterRealtimeAdapter
from services.voice.realtime.realtime_session import RealtimeVoiceSession
from services.voice.session.session_context import VoiceSessionContext

logger = logging.getLogger(__name__)


def should_use_realtime_test_extension(
    extension: Optional[str],
    *,
    domain_realtime_enabled: bool = True,
) -> bool:
    """Return True only when every realtime flag is on and extension matches REALTIME_TEST_EXTENSION."""
    return (
        select_voice_engine(
            domain_realtime_enabled=domain_realtime_enabled,
            extension=extension,
        )
        == "realtime"
    )


async def run_realtime_audiosocket_session(
    ws: Any,
    context: VoiceSessionContext,
    *,
    instructions: str = (
        "You are Vachan AI, a warm Odisha Jana Seva voice assistant. "
        "Speak in a natural Indian accent matching the caller's language (English, Hindi, or Odia). "
        "Call search_domain_knowledge before answering factual questions. Keep replies concise."
    ),
    knowledge_gateway: Optional[KnowledgeGateway] = None,
    provider: Optional[OpenRouterRealtimeAdapter] = None,
) -> RealtimeVoiceSession:
    """Bridge an 8 kHz mono PCM16 WebSocket/AudioSocket stream to Gemini Live."""
    loop = asyncio.get_running_loop()

    def _send_outbound(pcm_8k: bytes) -> None:
        if not pcm_8k:
            return
        loop.create_task(ws.send_bytes(pcm_8k))

    adapter = provider or OpenRouterRealtimeAdapter()
    gw = knowledge_gateway or KnowledgeGateway()
    session = RealtimeVoiceSession(
        context=context,
        provider=adapter,
        knowledge_gateway=gw,
        on_outbound_audio=_send_outbound,
        telephony_rate=8000,
        provider_rate=24000,
        max_queue_frames=20,
    )

    await session.start(instructions=instructions)
    event_task = asyncio.create_task(session.run_event_loop())
    try:
        while True:
            msg = await ws.receive()
            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data:
                await session.push_telephony_audio(data)
    except Exception as exc:
        logger.info("[RealtimeTestExt] stream ended session=%s: %s", context.session_id, exc)
    finally:
        await session.close()
        event_task.cancel()
        try:
            await event_task
        except asyncio.CancelledError:
            pass
    return session
