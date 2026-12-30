"""Isolated RealtimeVoiceSession orchestrating audio, tools, and interruptions.

Does NOT touch the production Jana Seva pipeline. Used only by the dedicated
test extension when all realtime feature flags are explicitly enabled.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional

from services.voice.orchestration.knowledge_gateway import KnowledgeGateway
from services.voice.orchestration.tool_gateway import ToolDefinition, ToolGateway
from services.voice.realtime.audio_codec import PCM16Resampler
from services.voice.realtime.base import RealtimeEvent, RealtimeVoiceProvider
from services.voice.realtime.interruption_manager import InterruptionManager
from services.voice.session.session_context import SessionState, VoiceSessionContext

logger = logging.getLogger(__name__)


_OFF_TOPIC_CUES = (
    "swiggy", "zomato", "biryani", "train", "railway", "flight", "airport",
    "weather", "cricket", "movie", "joke", "petrol", "diesel", "python script",
    "स्विगी", "जोमैटो", "ट्रेन", "रेलवे", "फ्लाइट", "एयरपोर्ट", "मौसम", "जोक", "क्रिकेट",
    "ଟ୍ରେନ୍", "ରେଳ", "ପାଗ", "ବିମାନ", "ଜୋକ୍",
)


class ResponseState(str, Enum):
    """Authoritative turn-level playback gate state."""

    IDLE = "idle"
    VALIDATING = "validating"
    APPROVED = "approved"
    REFUSED = "refused"
    CANCELLED = "cancelled"


@dataclass
class RealtimeSessionMetrics:
    session_id: str
    inbound_frames: int = 0
    outbound_frames: int = 0
    dropped_outbound_frames: int = 0
    interruptions: int = 0
    tool_calls: int = 0
    tool_latency_ms: list[float] = field(default_factory=list)
    first_audio_ms: Optional[float] = None
    _started_at: float = field(default_factory=time.perf_counter)


class RealtimeVoiceSession:
    """Single-call hybrid realtime session with bounded queues and controlled RAG."""

    def __init__(
        self,
        *,
        context: VoiceSessionContext,
        provider: RealtimeVoiceProvider,
        knowledge_gateway: KnowledgeGateway,
        on_outbound_audio: Optional[Callable[[bytes], Any]] = None,
        on_interrupt: Optional[Callable[[], Any]] = None,
        require_response_gate: bool = False,
        telephony_rate: int = 8000,
        provider_rate: int = 24000,
        max_queue_frames: int = 20,  # ~400 ms at 20 ms/frame
    ) -> None:
        self.context = context
        self.provider = provider
        self.knowledge_gateway = knowledge_gateway
        self.on_outbound_audio = on_outbound_audio
        self.on_interrupt = on_interrupt
        self.require_response_gate = require_response_gate
        self.response_state: ResponseState = ResponseState.IDLE if require_response_gate else ResponseState.APPROVED
        self.interruption = InterruptionManager()
        self.in_resampler = PCM16Resampler(telephony_rate, provider_rate)
        self.out_resampler = PCM16Resampler(provider_rate, telephony_rate)
        self.outbound_queue: asyncio.Queue[tuple[int, bytes]] = asyncio.Queue(maxsize=max_queue_frames)
        self.metrics = RealtimeSessionMetrics(session_id=context.session_id)
        self._closed = False
        self._seen_call_ids: set[str] = set()
        self._rag_cache: Dict[str, Dict[str, Any]] = {}
        self._tool_calls_this_turn: int = 0
        self._max_tool_calls_per_turn: int = 2
        self._tool_gateway = ToolGateway()
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        async def _search_kb(sess: VoiceSessionContext, args: Dict[str, Any]) -> Dict[str, Any]:
            raw_q = str(args.get("query", "")).strip()
            cache_key = raw_q.lower()
            if cache_key and cache_key in self._rag_cache:
                return self._rag_cache[cache_key]
            t0 = time.perf_counter()
            res = await self.knowledge_gateway.search_domain_knowledge(
                sess,
                raw_q,
                language=args.get("language"),
            )
            self.metrics.tool_latency_ms.append((time.perf_counter() - t0) * 1000.0)
            if cache_key and res.get("status") == "grounded":
                self._rag_cache[cache_key] = res
            return res

        # Exactly ONE model-accessible tool. tenant_id / domain_id are NEVER exposed.
        self._tool_gateway.register(
            ToolDefinition(
                name="search_domain_knowledge",
                description="Search authorized domain knowledge for a caller question.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "language": {"type": "string"},
                    },
                    "required": ["query"],
                },
                permission="knowledge:read",
                handler=_search_kb,
                timeout_seconds=3.0,
            )
        )

    async def start(self, instructions: str = "") -> None:
        self.context.transition(SessionState.CONNECTING)
        await self.provider.connect(
            {
                "instructions": instructions,
                "tools": self._tool_gateway.list_schemas(self.context),
            }
        )
        self.context.transition(SessionState.READY)
        self.interruption.start_response()

    async def push_telephony_audio(self, pcm_8k: bytes) -> None:
        if self._closed or not pcm_8k:
            return
        self.metrics.inbound_frames += 1
        resampled = self.in_resampler.resample(pcm_8k)
        await self.provider.send_audio(resampled)

    def _enqueue_outbound(self, response_id: int, pcm_8k: bytes) -> None:
        if not self.interruption.should_play(response_id):
            return
        if self.outbound_queue.full():
            try:
                self.outbound_queue.get_nowait()
                self.metrics.dropped_outbound_frames += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self.outbound_queue.put_nowait((response_id, pcm_8k))
        except asyncio.QueueFull:
            self.metrics.dropped_outbound_frames += 1

    def _flush_outbound(self) -> None:
        while not self.outbound_queue.empty():
            try:
                self.outbound_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def handle_event(self, event: RealtimeEvent) -> None:
        if self._closed:
            return
        etype = event.event_type
        if etype == "speech_started":
            self.metrics.interruptions += 1
            self._tool_calls_this_turn = 0
            self.response_state = ResponseState.CANCELLED if self.require_response_gate else ResponseState.APPROVED
            cancelled_id = self.interruption.cancel_active()
            self._flush_outbound()
            if self.on_interrupt is not None:
                try:
                    self.on_interrupt()
                except Exception:
                    pass
            self.context.transition(SessionState.INTERRUPTED)
            try:
                await self.provider.cancel_response(cancelled_id)
            except Exception as exc:
                logger.warning("[RealtimeSession] cancel_response error: %s", exc)
            self.interruption.start_response()
            self.context.transition(SessionState.LISTENING)
            return

        if etype == "audio_delta":
            if self.require_response_gate and self.response_state != ResponseState.APPROVED:
                return
            resp_id = event.response_id if event.response_id is not None else self.interruption.active_response_id
            if not self.interruption.should_play(resp_id):
                return
            audio_provider = event.payload.get("audio") or b""
            if not audio_provider:
                return
            if self.metrics.first_audio_ms is None:
                self.metrics.first_audio_ms = (time.perf_counter() - self.metrics._started_at) * 1000.0
            pcm_8k = self.out_resampler.resample(audio_provider)
            self.metrics.outbound_frames += 1
            self._enqueue_outbound(resp_id, pcm_8k)
            if self.on_outbound_audio is not None:
                self.on_outbound_audio(pcm_8k)
            return

        if etype == "transcript":
            text = str(event.payload.get("text", "")).strip().lower()
            if text and any(cue in text for cue in _OFF_TOPIC_CUES):
                logger.info("[RealtimeSession] 🛑 Off-topic transcript intercepted: %r", text[:80])
                self.response_state = ResponseState.REFUSED if self.require_response_gate else ResponseState.APPROVED
                self.interruption.cancel_active()
                self._flush_outbound()
                if self.on_interrupt is not None:
                    try:
                        self.on_interrupt()
                    except Exception:
                        pass
                self.interruption.start_response()
                # Speak a crisp deterministic refusal instead of leaving the caller in silence
                try:
                    if hasattr(self.provider, "_send_json"):
                        await self.provider._send_json({
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": "user",
                                "content": [{
                                    "type": "input_text",
                                    "text": (
                                        "Politely refuse in 1 short sentence in the caller's language: "
                                        "say you can only help with Odisha Jana Seva services like Subhadra Yojana, "
                                        "certificates, Voter ID, PAN, and Aadhaar."
                                    ),
                                }],
                            },
                        })
                        await self.provider._send_json({"type": "response.create"})
                except Exception as exc:
                    logger.debug("[RealtimeSession] refusal prompt skipped: %s", exc)
                return
            if self.require_response_gate and any(
                kw in text for kw in ("hindi", "english", "odia", "oriya", "हिंदी", "हिन्दी", "अंग्रेजी", "अंग्रेज़ी", "उड़िया", "ଓଡ଼ିଆ")
            ):
                self.response_state = ResponseState.APPROVED
            return

        if etype == "tool_call":
            call_id = str(event.payload.get("call_id", ""))
            if call_id and call_id in self._seen_call_ids:
                logger.info("[RealtimeSession] ignoring duplicate call_id=%s", call_id)
                return
            if self._tool_calls_this_turn >= self._max_tool_calls_per_turn:
                logger.warning("[RealtimeSession] tool retry cap (%d) reached; returning fallback", self._max_tool_calls_per_turn)
                await self.provider.send_tool_result(
                    call_id,
                    {"status": "limit_reached", "answer_context": [], "sources": []},
                )
                return
            if call_id:
                self._seen_call_ids.add(call_id)
            self._tool_calls_this_turn += 1
            self.metrics.tool_calls += 1
            self.context.transition(SessionState.THINKING)
            if self.require_response_gate:
                self.response_state = ResponseState.VALIDATING
            name = str(event.payload.get("name", ""))
            raw_args = event.payload.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                args = {}
            result = await self._tool_gateway.execute(self.context, name, args)
            if result.get("status") == "grounded":
                self.response_state = ResponseState.APPROVED
            elif result.get("status") in ("not_found", "error", "timeout", "forbidden", "limit_reached"):
                # Fail closed: cut off any speculative off-topic speech started before authorization
                self.response_state = ResponseState.REFUSED if self.require_response_gate else ResponseState.APPROVED
                self.interruption.cancel_active()
                self._flush_outbound()
                if self.on_interrupt is not None:
                    try:
                        self.on_interrupt()
                    except Exception:
                        pass
                self.interruption.start_response()
            await self.provider.send_tool_result(call_id, result)
            return

        if etype == "response_done":
            self._tool_calls_this_turn = 0
            if self.require_response_gate:
                self.response_state = ResponseState.IDLE
            self.context.transition(SessionState.LISTENING)

    async def run_event_loop(self) -> None:
        try:
            async for event in self.provider.receive_events():
                if self._closed:
                    break
                await self.handle_event(event)
        finally:
            await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.context.transition(SessionState.CLOSING)
        self._flush_outbound()
        await self.provider.close()
        self.context.transition(SessionState.CLOSED)
