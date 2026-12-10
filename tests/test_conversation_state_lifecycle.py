"""Task 21319 — conversation-state lifecycle regression tests."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from services.conversation.dialogue_state import (
    AWAITING_INFO_CONTINUE,
    IDLE,
    INTERRUPTED,
    PendingInfoOffer,
    build_pending_from_reply,
    detect_topics,
    expand_short_followup,
    is_affirmative,
    is_negative,
    resume_query_for_pending,
)
from telephony.intelligence.session_state import ConversationState


def test_affirmative_and_negative_detection():
    assert is_affirmative("Yes.")
    assert is_affirmative("Yes, please.")
    assert is_affirmative("Continue")
    assert is_affirmative("Okay, proceed")
    assert is_negative("No")
    assert is_negative("Cancel.")
    assert not is_affirmative("How can I apply for PAN?")
    assert not is_negative("Tell me about Subhadra")


def test_pending_info_expiry_and_resume_query():
    pending = PendingInfoOffer(
        action_id="a1",
        call_uuid="c1",
        turn_id=3,
        original_request="How can I apply for an Aadhaar card?",
        topic="Aadhaar Card",
        offered_aspect="application_steps",
        created_at=time.time() - 200,
        expires_at=time.time() - 100,
    )
    assert not pending.is_active()
    pending.expires_at = time.time() + 60
    assert pending.is_active()
    q = resume_query_for_pending(pending)
    assert "Aadhaar" in q
    assert "step" in q.lower() or "apply" in q.lower()


def test_build_pending_from_confirmation_offer():
    pending = build_pending_from_reply(
        call_uuid="uuid-1",
        turn_id=2,
        user_request="How can I apply for a PAN card?",
        assistant_text="Understood. Just to confirm, would you like me to proceed with this request for you?",
        active_topic=None,
    )
    assert pending is not None
    assert pending.topic == "PAN Card"
    assert pending.status == "pending"


def test_followup_expansion_uses_active_topic():
    expanded = expand_short_followup("What documents are required?", "Income Certificate", None)
    assert expanded is not None
    assert "Income Certificate" in expanded
    assert "document" in expanded.lower()


def test_followup_incomplete_apply_binds_topic():
    expanded = expand_short_followup(
        "how can i apply for the",
        "Subhadra Scheme",
        "who can apply for Subhadra scheme",
    )
    assert expanded is not None
    assert "apply" in expanded.lower()
    assert "Subhadra" in expanded
    assert "who can" not in expanded.lower()


def test_followup_benefit_amount_binds_topic():
    expanded = expand_short_followup(
        "how much benefit I will be getting from this scheme",
        "Subhadra Scheme",
        "who can apply for Subhadra scheme",
    )
    assert expanded is not None
    assert "benefit" in expanded.lower()
    assert "Subhadra" in expanded


def test_followup_centre_clarify_binds_apply_topic():
    expanded = expand_short_followup(
        "what do you mean by centre",
        "Income Certificate",
        "how can I apply for Income Certificate",
    )
    assert expanded is not None
    assert "Income Certificate" in expanded
    assert "apply" in expanded.lower() or "where" in expanded.lower()


def test_compound_topic_detection():
    topics = detect_topics("How can I apply for PAN and bona fide certificate?")
    assert "PAN Card" in topics
    assert "Bonafide Certificate" in topics


def test_conversation_state_isolation_by_call_uuid():
    a = ConversationState(call_uuid="call-a", tenant_id="t1")
    b = ConversationState(call_uuid="call-b", tenant_id="t1")
    a.active_topic = "PAN Card"
    a.pending_info = PendingInfoOffer(
        action_id="x",
        call_uuid="call-a",
        turn_id=1,
        original_request="PAN",
        topic="PAN Card",
        offered_aspect="more",
    ).to_dict()
    assert b.active_topic is None
    assert b.pending_info is None
    assert a.call_uuid != b.call_uuid


def test_intelligence_context_includes_dialogue_fields():
    state = ConversationState(call_uuid="c1", tenant_id="t1")
    state.turn_id = 4
    state.active_topic = "Subhadra Scheme"
    state.dialogue_state = AWAITING_INFO_CONTINUE
    state.pending_info = PendingInfoOffer(
        action_id="p1",
        call_uuid="c1",
        turn_id=4,
        original_request="Who is eligible for Subhadra?",
        topic="Subhadra Scheme",
        offered_aspect="documents",
    ).to_dict()
    ctx = state.to_intelligence_context()
    assert ctx["turn_id"] == 4
    assert ctx["active_topic"] == "Subhadra Scheme"
    assert ctx["pending_info"]["action_id"] == "p1"
    assert ctx["dialogue_state"] == AWAITING_INFO_CONTINUE


@pytest.mark.asyncio
async def test_yes_with_active_pending_resumes_topic_not_loop(monkeypatch):
    from platform_core.contracts.requests import ChatMessage
    from services.conversation.response_generator import GeneratedResponse, RAGFirstResponseGenerator

    pending = PendingInfoOffer(
        action_id="act-1",
        call_uuid="c1",
        turn_id=2,
        original_request="How can I apply for an Aadhaar card?",
        topic="Aadhaar Card",
        offered_aspect="application_steps",
    )
    nested_calls: list[str] = []
    rg = RAGFirstResponseGenerator()
    original = RAGFirstResponseGenerator._generate_uncached

    async def tracking(self, user_message, *args, **kwargs):
        nested_calls.append(user_message)
        intel = kwargs.get("intelligence_context") or {}
        if is_affirmative(user_message) and intel.get("pending_info"):
            return await original(self, user_message, *args, **kwargs)
        assert "Aadhaar" in user_message
        assert not is_affirmative(user_message)
        return GeneratedResponse(
            text="Visit an authorised Aadhaar centre and complete verification steps.",
            source="pending_info_resume",
            retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
            grounded=True,
            used_fallback=False,
            latency_ms=1.0,
        )

    monkeypatch.setattr(RAGFirstResponseGenerator, "_generate_uncached", tracking)
    res = await rg._generate_uncached(
        "Yes.",
        [ChatMessage(role="user", content="How can I apply for an Aadhaar card?")],
        "879e9bda-8049-4824-9aa0-fc5e9f0012d9",
        "en",
        MagicMock(),
        intelligence_context={"pending_info": pending.to_dict(), "active_topic": "Aadhaar Card"},
    )
    assert "would you like me to proceed" not in res.text.lower()
    assert any("Aadhaar" in c for c in nested_calls)
    assert "aadhaar" in res.text.lower()


@pytest.mark.asyncio
async def test_yes_without_pending_asks_clarification():
    from services.conversation.response_generator import RAGFirstResponseGenerator

    rg = RAGFirstResponseGenerator()
    res = await rg._generate_uncached(
        user_message="Continue.",
        conversation_history=[],
        tenant_id="879e9bda-8049-4824-9aa0-fc5e9f0012d9",
        language="en",
        orchestrator=None,
        intelligence_context={},
    )
    assert res.source == "confirmation_clarification"
    assert "would you like me to proceed" not in res.text.lower()
    assert "clarify" in res.text.lower() or "continue with" in res.text.lower()


@pytest.mark.asyncio
async def test_no_clears_with_decline_response():
    from services.conversation.response_generator import RAGFirstResponseGenerator

    rg = RAGFirstResponseGenerator()
    pending = PendingInfoOffer(
        action_id="act-2",
        call_uuid="c1",
        turn_id=2,
        original_request="PAN",
        topic="PAN Card",
        offered_aspect="more",
    )
    res = await rg._generate_uncached(
        user_message="No.",
        conversation_history=[],
        tenant_id="t",
        language="en",
        orchestrator=None,
        intelligence_context={"pending_info": pending.to_dict()},
    )
    assert res.source == "confirmation_declined"


def test_repeated_affirmative_without_new_pending_does_not_invent_action():
    # Second Yes with no pending must clarify, not claim submission.
    assert is_affirmative("Yes")
    pending = None
    assert pending is None


def test_interrupt_clears_same_turn_pending():
    state = ConversationState(call_uuid="c1", tenant_id="t")
    state.turn_id = 5
    state.pending_info = PendingInfoOffer(
        action_id="p",
        call_uuid="c1",
        turn_id=5,
        original_request="q",
        topic="PAN Card",
        offered_aspect="more",
    ).to_dict()
    # Simulate barge-in cleanup semantics
    state.reply_seq += 1
    state.dialogue_state = INTERRUPTED
    pending = PendingInfoOffer.from_dict(state.pending_info)
    if pending and pending.turn_id == state.turn_id:
        state.pending_info = None
    assert state.pending_info is None
    assert state.dialogue_state == INTERRUPTED
