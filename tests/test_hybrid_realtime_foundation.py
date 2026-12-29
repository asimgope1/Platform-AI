"""Unit tests for the Hybrid Realtime voice architecture foundation & OpenAI adapter."""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from services.voice.orchestration.engine_router import select_voice_engine
from services.voice.orchestration.knowledge_gateway import KnowledgeGateway
from services.voice.orchestration.tool_gateway import ToolDefinition, ToolGateway
from services.voice.providers.realtime.openai_adapter import OpenAIRealtimeAdapter
from services.voice.realtime.interruption_manager import InterruptionManager
from services.voice.session.session_context import SessionState, VoiceSessionContext


def test_interruption_manager_duplicate_and_late_packets():
    mgr = InterruptionManager()
    r1 = mgr.start_response()
    assert mgr.should_play(r1) is True
    assert mgr.cancel_response(r1) is True
    assert mgr.cancel_response(r1) is False  # duplicate cancel is idempotent
    assert mgr.should_play(r1) is False
    r2 = mgr.start_response()
    assert mgr.should_play(r1) is False  # late packet from r1 dropped
    assert mgr.should_play(r2) is True


def test_engine_router_defaults_to_pipeline(monkeypatch):
    monkeypatch.delenv("VACHAN_REALTIME_ENABLED", raising=False)
    monkeypatch.delenv("REALTIME_PROVIDER_ENABLED", raising=False)
    assert select_voice_engine(domain_realtime_enabled=True) == "pipeline"

    monkeypatch.setenv("VACHAN_REALTIME_ENABLED", "true")
    monkeypatch.setenv("REALTIME_PROVIDER_ENABLED", "true")
    monkeypatch.setenv("REALTIME_TEST_EXTENSION_ENABLED", "true")
    monkeypatch.setenv("REALTIME_TEST_EXTENSION", "9999")
    assert select_voice_engine(domain_realtime_enabled=True, extension="1001") == "pipeline"
    assert select_voice_engine(domain_realtime_enabled=True, extension="9999") == "realtime"


@pytest.mark.asyncio
async def test_knowledge_gateway_concurrent_tenant_sessions():
    async def _fake_search(**kwargs):
        return SimpleNamespace(
            chunk_texts=[f"doc-for-{kwargs['tenant_id']}-{kwargs['domain_id']}"],
            chunks=[SimpleNamespace(id="c1", document_id="d1")],
        )

    fake_retrieval = SimpleNamespace(search=AsyncMock(side_effect=_fake_search))
    gw = KnowledgeGateway(retrieval_service=fake_retrieval)
    sess_a = VoiceSessionContext(tenant_id="tenant-a", domain_id="dom-a1", language="hi")
    sess_b = VoiceSessionContext(tenant_id="tenant-b", domain_id="dom-b1", language="en")
    sess_a.transition(SessionState.READY)
    sess_b.transition(SessionState.READY)

    out_a, out_b = await asyncio.gather(
        gw.search_domain_knowledge(sess_a, "eligibility"),
        gw.search_domain_knowledge(sess_b, "hours"),
    )
    assert out_a["answer_context"] == ["doc-for-tenant-a-dom-a1"]
    assert out_b["answer_context"] == ["doc-for-tenant-b-dom-b1"]

    no_perm = VoiceSessionContext(tenant_id="tenant-a", domain_id="dom-a1", permissions=[])
    assert (await gw.search_domain_knowledge(no_perm, "subhadra"))["status"] == "forbidden"


@pytest.mark.asyncio
async def test_tool_gateway_permission_and_timeout():
    gw = ToolGateway()

    async def _ok(_sess, args):
        return {"status": "ok", "echo": args.get("q")}

    async def _slow(_sess, _args):
        await asyncio.sleep(0.2)
        return {"status": "ok"}

    gw.register(ToolDefinition("search_kb", "Search KB", {"type": "object"}, "knowledge:read", _ok))
    gw.register(ToolDefinition("slow_tool", "Slow", {"type": "object"}, "knowledge:read", _slow, timeout_seconds=0.02))

    allowed = VoiceSessionContext(tenant_id="t1", permissions=["knowledge:read"])
    denied = VoiceSessionContext(tenant_id="t1", permissions=[])
    assert (await gw.execute(allowed, "search_kb", {"q": "hi"}))["status"] == "ok"
    assert (await gw.execute(denied, "search_kb", {"q": "hi"}))["status"] == "forbidden"
    assert (await gw.execute(allowed, "missing_tool"))["status"] == "error"
    assert (await gw.execute(allowed, "slow_tool"))["status"] == "timeout"


class _FakeWebSocket:
    def __init__(self, incoming):
        self.sent = []
        self._incoming = list(incoming)
        self.closed = False

    async def send(self, data: str):
        self.sent.append(json.loads(data))

    async def close(self):
        self.closed = True

    def __aiter__(self):
        self._idx = 0
        return self

    async def __anext__(self):
        if self._idx >= len(self._incoming):
            raise StopAsyncIteration
        item = self._incoming[self._idx]
        self._idx += 1
        return item


@pytest.mark.asyncio
async def test_openai_realtime_adapter_mock_ws():
    audio_in = base64.b64encode(b"\x01\x02\x03\x04").decode("ascii")
    fake_ws = _FakeWebSocket([
        json.dumps({"event_id": "e1", "type": "input_audio_buffer.speech_started"}),
        json.dumps({"event_id": "e1", "type": "input_audio_buffer.speech_started"}),  # duplicate
        json.dumps({"event_id": "e2", "type": "response.audio.delta", "delta": audio_in}),
        json.dumps({"event_id": "e3", "type": "response.function_call_arguments.done", "call_id": "c1", "name": "search_kb", "arguments": '{"query":"subhadra"}'}),
        json.dumps({"event_id": "e4", "type": "response.done"}),
    ])

    async def _connector(_url, _headers):
        return fake_ws

    adapter = OpenAIRealtimeAdapter(api_key="test-key", ws_connector=_connector)
    await adapter.connect({"instructions": "Be concise."})
    await adapter.send_audio(b"\x10\x20")
    await adapter.cancel_response()
    await adapter.send_tool_result("c1", {"status": "grounded"})

    events = [ev async for ev in adapter.receive_events()]
    await adapter.close()

    assert [e.event_type for e in events] == ["speech_started", "audio_delta", "tool_call", "response_done"]
    assert events[1].payload["audio"] == b"\x01\x02\x03\x04"
    assert events[2].payload["name"] == "search_kb"
    assert fake_ws.sent[0]["type"] == "session.update"
    assert fake_ws.sent[1]["type"] == "input_audio_buffer.append"
    assert fake_ws.sent[2]["type"] == "response.cancel"
    assert fake_ws.sent[3]["type"] == "conversation.item.create"
    assert fake_ws.sent[4]["type"] == "response.create"
    assert fake_ws.closed is True
