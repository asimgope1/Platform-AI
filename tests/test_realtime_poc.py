"""Automated tests for the isolated Hybrid Realtime telephony PoC."""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from services.voice.orchestration.knowledge_gateway import KnowledgeGateway
from services.voice.providers.realtime.openai_adapter import OpenAIRealtimeAdapter
from services.voice.realtime.audio_codec import PCM16Resampler
from services.voice.realtime.realtime_session import RealtimeVoiceSession
from services.voice.session.session_context import SessionState, VoiceSessionContext


def test_pcm16_resampler_8k_to_24k_and_back():
    up = PCM16Resampler(8000, 24000)
    down = PCM16Resampler(24000, 8000)
    frame_8k = (b"\x00\x10" * 160)  # 20 ms at 8 kHz = 160 samples = 320 bytes
    frame_24k = up.resample(frame_8k)
    assert len(frame_24k) == len(frame_8k) * 3
    back_8k = down.resample(frame_24k)
    assert len(back_8k) == len(frame_8k)

    # Frame-boundary continuity: streaming two halves produces same length
    up2 = PCM16Resampler(8000, 24000)
    half1 = up2.resample(frame_8k[:160])
    half2 = up2.resample(frame_8k[160:])
    assert len(half1) + len(half2) == len(frame_24k)


class _MockWS:
    def __init__(self, incoming):
        self.sent = []
        self._incoming = list(incoming)
        self.closed = False

    async def send(self, data: str):
        self.sent.append(json.loads(data))

    async def close(self):
        self.closed = True

    def __aiter__(self):
        self._i = 0
        return self

    async def __anext__(self):
        if self._i >= len(self._incoming):
            raise StopAsyncIteration
        item = self._incoming[self._i]
        self._i += 1
        return item


@pytest.mark.asyncio
async def test_realtime_session_end_to_end_mocked():
    audio_24k = b"\x01\x00" * 480  # 20 ms at 24 kHz
    audio_b64 = base64.b64encode(audio_24k).decode("ascii")
    ws = _MockWS([
        json.dumps({"event_id": "e1", "type": "response.audio.delta", "delta": audio_b64}),
        json.dumps({"event_id": "e2", "type": "input_audio_buffer.speech_started"}),
        json.dumps({
            "event_id": "e3",
            "type": "response.function_call_arguments.done",
            "call_id": "call-1",
            "name": "search_domain_knowledge",
            "arguments": '{"query":"subhadra eligibility","language":"hi"}',
        }),
        json.dumps({"event_id": "e4", "type": "response.done"}),
    ])

    async def _conn(_u, _h):
        return ws

    provider = OpenAIRealtimeAdapter(api_key="test-key", ws_connector=_conn)
    fake_retrieval = SimpleNamespace(
        search=AsyncMock(
            return_value=SimpleNamespace(
                chunk_texts=["Subhadra eligibility: women aged 21-60"],
                chunks=[SimpleNamespace(id="c1", document_id="d1")],
            )
        )
    )
    gw = KnowledgeGateway(retrieval_service=fake_retrieval)
    ctx = VoiceSessionContext(tenant_id="tenant-a", domain_id="dom-a1", language="hi")
    received_8k = []

    sess = RealtimeVoiceSession(
        context=ctx,
        provider=provider,
        knowledge_gateway=gw,
        on_outbound_audio=received_8k.append,
        max_queue_frames=2,
    )
    await sess.start(instructions="Be concise.")
    await sess.push_telephony_audio(b"\x00\x05" * 160)
    await sess.run_event_loop()

    assert ctx.state == SessionState.CLOSED
    assert ws.closed is True
    assert sess.metrics.inbound_frames == 1
    assert sess.metrics.outbound_frames == 1
    assert sess.metrics.interruptions == 1
    assert sess.metrics.tool_calls == 1
    assert len(received_8k) == 1
    assert len(received_8k[0]) == 320  # 20 ms at 8 kHz
    fake_retrieval.search.assert_awaited_once_with(
        query="subhadra eligibility",
        tenant_id="tenant-a",
        domain_id="dom-a1",
        top_k=2,
    )
    # Tool schema never exposes tenant_id/domain_id
    sent_tools = ws.sent[0]["session"]["tools"]
    assert len(sent_tools) == 1
    props = sent_tools[0]["parameters"]["properties"]
    assert "tenant_id" not in props and "domain_id" not in props


@pytest.mark.asyncio
async def test_openrouter_realtime_adapter_ga_schema():
    from services.voice.providers.realtime.openrouter_adapter import OpenRouterRealtimeAdapter

    audio_b64 = base64.b64encode(b"\x02\x00" * 480).decode("ascii")
    ws = _MockWS([
        json.dumps({"type": "openrouter.session.started", "session_id": "or-sess-1"}),
        json.dumps({"type": "openrouter.keepalive"}),
        json.dumps({"event_id": "e1", "type": "response.output_audio.delta", "delta": audio_b64}),
        json.dumps({"event_id": "e2", "type": "openrouter.session.cost", "cost_dollars": 0.012}),
        json.dumps({"event_id": "e3", "type": "response.done", "response": {"status": "completed"}}),
    ])

    async def _conn(url, headers):
        assert "wss://openrouter.ai/api/alpha/realtime" in url
        assert headers["Authorization"] == "Bearer test-or-key"
        return ws

    adapter = OpenRouterRealtimeAdapter(api_key="test-or-key", model="openai/gpt-realtime-2.1", ws_connector=_conn)
    await adapter.connect({"instructions": "Be brief."})
    events = [ev async for ev in adapter.receive_events()]
    await adapter.close()

    assert ws.sent[0]["session"]["type"] == "realtime"
    assert ws.sent[0]["session"]["output_modalities"] == ["audio"]
    assert ws.sent[0]["session"]["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert adapter.session_id == "or-sess-1"
    assert adapter.cost_dollars == 0.012
    assert [e.event_type for e in events] == ["session_started", "audio_delta", "session_cost", "response_done"]


@pytest.mark.asyncio
async def test_response_state_playback_gate_blocks_unapproved_audio():
    from services.voice.realtime.base import RealtimeEvent
    from services.voice.realtime.realtime_session import ResponseState

    audio_24k = b"\x01\x00" * 480
    ws = _MockWS([])

    async def _conn(_u, _h):
        return ws

    provider = OpenAIRealtimeAdapter(api_key="test-key", ws_connector=_conn)
    fake_retrieval = SimpleNamespace(
        search=AsyncMock(
            return_value=SimpleNamespace(chunk_texts=[], chunks=[], scored_chunks=[])
        )
    )
    gw = KnowledgeGateway(retrieval_service=fake_retrieval)
    ctx = VoiceSessionContext(tenant_id="tenant-a", language="en")
    played = []
    sess = RealtimeVoiceSession(
        context=ctx,
        provider=provider,
        knowledge_gateway=gw,
        on_outbound_audio=played.append,
        require_response_gate=True,
    )
    await sess.start()
    assert sess.response_state == ResponseState.IDLE

    # Audio arriving BEFORE authorization must be blocked
    await sess.handle_event(RealtimeEvent(event_type="audio_delta", payload={"audio": audio_24k}))
    assert played == []

    # Tool returns not_found -> REFUSED, audio stays blocked
    await sess.handle_event(RealtimeEvent(
        event_type="tool_call",
        payload={"call_id": "c-off", "name": "search_domain_knowledge", "arguments": '{"query":"weather today"}'},
    ))
    assert sess.response_state == ResponseState.REFUSED
    await sess.handle_event(RealtimeEvent(event_type="audio_delta", payload={"audio": audio_24k}))
    assert played == []

    await sess.close()


