"""Regression (call d6224695):
1. A stored voice-episode's 'Assistant: ...' citizen-capabilities line must
   never be re-spoken as a fresh answer on a farming tenant.
2. A caller asking for a human/agent must get the handoff, never a fabricated
   'you're all set' answer."""
import asyncio
from unittest.mock import MagicMock

from providers.chat.ivr_mini_model import ivr_mini_brain
from services.conversation.response_generator import _is_handoff_request

EPISODE_CTX = (
    "Call Conversation Episode [Session abc]:\n"
    "Service Category: crop_soil\n"
    "Dialogue Consultation Flow:\n"
    "Caller: What can you do?\n"
    "Assistant: I can assist you with Subhadra Scheme, Caste, Income, and Residence certificate, Aadhaar, PAN card, voter ID card, and citizen grievance registration.\n"
)


def test_episode_assistant_lines_are_never_re_spoken():
    out = ivr_mini_brain._synthesize_from_rag_chunks(EPISODE_CTX, "what can you do", "en")
    assert out is None or "Subhadra" not in out, out
    assert out is None or "I can assist you with" not in out, out


def test_handoff_phrases_detected():
    for q in (
        "I don't need your further help, you can hand them.",
        "Okay, transfer the call to an agent.",
        "Can you hand me to a human please?",
        "Please connect me to an agent.",
        "I want to talk to a human.",
        "Please hand off",
        "handoff to agent",
        "Speak to a person",
        # STT mangling of "hand off the call"
        "ok you can head of the call",
        "please head off",
        "head of the call",
    ):
        assert _is_handoff_request(q), q
    # Ordinary guide questions must not trigger handoff.
    assert not _is_handoff_request("What is the season for Kharif?")
    assert not _is_handoff_request("How do I control pests in my paddy field?")


def test_generate_response_short_circuits_to_handoff():
    async def run():
        from providers.registry import provider_registry

        provider_registry.initialize_from_file("config/providers.yaml")
        from orchestration.chat_orchestrator import ChatOrchestrator
        from services.conversation.response_generator import RAGFirstResponseGenerator

        gen = RAGFirstResponseGenerator()
        orch = ChatOrchestrator()
        res = await gen.generate_response(
            "I don't need your further help, you can hand them.",
            [], "879e9bda-8049-4824-9aa0-fc5e9f0012d9", "en", orch, call_uuid="test-handoff",
        )
        assert res.source == "human_agent", res.source
        assert "Connecting you with" in res.text, res.text
        assert "PM-KISAN payment" not in res.text

    asyncio.run(run())
